// The closed-shell (spin-adapted) coupled-cluster path against the spin-orbital one it replaces for restricted
// references (issue #12). Both solve the same equations, so they must agree to the convergence of the iterations.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

#include <omp.h>

#include "doctest.h"

#include "common.hpp"
#include "core/timer.hpp"
#include "dusk/cc.hpp"
#include "post/cc_internal.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

// tolerances, fixed before any number was seen
constexpr double kEnergyTol = 1e-10;   // CCSD correlation energy and (T), closed-shell minus spin-orbital
constexpr double kDensityTol = 1e-9;   // largest element of the density difference

struct Diff {
  double ccsd, t, density;
};

Diff compare_paths(const Molecule& mol, const char* basis_name, int nfc) {
  const auto basis = load_basis(mol, basis_name);
  Options o = tight(false);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  SCF scf(mol, basis, o);
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const CCResult a = cc(scf, hf, {.frozen_core = nfc, .conv_energy = 1e-13, .conv_residual = 1e-12, .spin_adapted = true});
  const CCResult b = cc(scf, hf, {.frozen_core = nfc, .conv_energy = 1e-13, .conv_residual = 1e-12, .spin_adapted = false});
  Diff d{a.e_ccsd_corr - b.e_ccsd_corr, a.e_triples - b.e_triples, 0.0};
  for (int s = 0; s < 2; ++s) {
    REQUIRE(a.D[s].size() == b.D[s].size());
    for (std::size_t i = 0; i < a.D[s].size(); ++i) d.density = std::max(d.density, std::abs(a.D[s].a[i] - b.D[s].a[i]));
  }
  std::printf("cc PRINT closed-shell vs spin-orbital, %s, %d frozen: E_CCSD,c %.12f (diff %.2e), E_(T) %.12f (diff %.2e), "
              "density max diff %.2e; iterations %d/%d (spin-orbital %d/%d)\n",
              basis_name, nfc, a.e_ccsd_corr, d.ccsd, a.e_triples, d.t, d.density, a.iterations, a.iterations_lambda, b.iterations,
              b.iterations_lambda);
  CHECK(a.e_ccsd_corr < 0);
  CHECK(a.e_triples < 0);
  CHECK(std::abs(d.ccsd) < kEnergyTol);
  CHECK(std::abs(d.t) < kEnergyTol);
  CHECK(d.density < kDensityTol);
  return d;
}

Molecule from_file(const char* name) { return read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/" + name, 0, 1); }

}  // namespace

TEST_CASE("cc: closed-shell equations reproduce the spin-orbital ones, water with a frozen core") {
  compare_paths(from_file("water.xyz"), "def2-svp", 1);
}

TEST_CASE("slow-cc: closed-shell equations reproduce the spin-orbital ones, water and CH3F") {
  compare_paths(from_file("water.xyz"), "def2-svp", 0);
  compare_paths(from_file("ch3f.xyz"), "def2-svp", 0);
  compare_paths(from_file("ch3f.xyz"), "def2-svp", 2);
}

// An unrestricted reference: spin_adapted selects the spin-blocked path, see test_cc_spin_blocked.cpp.

// The closed-shell path has neither option: with spin_adapted left on, an RHF job must still honour them (it once
// returned the plain CCSD density and ignored the perturbation).
TEST_CASE("cc: an RHF job with triples_density or frozen_orbital_perturbation is not run on the closed-shell path") {
  const Molecule mol = from_file("water.xyz");
  const auto basis = load_basis(mol, "sto-3g");
  SCF scf(mol, basis, tight(false));
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const CCResult plain = cc(scf, hf, {});
  const CCResult t = cc(scf, hf, {.triples_density = true});
  double dt = 0;  // the (T) part of the density
  for (std::size_t i = 0; i < t.D[0].size(); ++i) dt = std::max(dt, std::abs(t.D[0].a[i] - plain.D[0].a[i]));
  CHECK(dt > 1e-6);
  const std::size_t nbf = basis.nbf();
  Matrix V(nbf, nbf);
  for (std::size_t i = 0; i < nbf; ++i) V(i, i) = 1e-3;
  const CCResult p = cc(scf, hf, {.density = false, .frozen_orbital_perturbation = &V});
  CHECK(std::abs(p.e_hf - plain.e_hf) > 1e-5);
  CHECK(std::abs(p.e_ccsd_corr - plain.e_ccsd_corr) > 1e-9);
}

// DIIS with its history on disk: bitwise the same steps as in memory (same overlaps, same sums), two files per stored
// iteration (at most 8), none left afterwards; a missing directory keeps the history in memory.
TEST_CASE("cc: DIIS history on disk gives the same steps as in memory") {
  const auto dir = testing_dusk::temp_dir() / "dusk_diis_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directory(dir);
  auto files = [&] { return std::distance(std::filesystem::directory_iterator(dir), std::filesystem::directory_iterator{}); };
  {
    ccdetail::Diis mem, disk, none;
    disk.disk_dir = dir.string();
    none.disk_dir = (dir / "missing").string();
    unsigned s = 12345;
    auto rnd = [&] { return (s = s * 1103515245u + 12345u) / 4294967296.0 - 0.5; };
    std::vector<double> x(40, 0.0);
    for (int it = 1; it <= 12; ++it) {
      std::vector<double> e(x.size());
      for (double& v : e) v = rnd() / it;  // shrinking error vectors
      std::vector<double> xn = x;
      for (std::size_t k = 0; k < x.size(); ++k) xn[k] += e[k];
      const std::vector<double> a = mem.next(xn, e), b = disk.next(xn, e), c = none.next(xn, e);
      CHECK(a == b);
      CHECK(a == c);
      CHECK(files() == 2 * std::min(it, 8));
      x = a;
    }
  }
  CHECK(files() == 0);
  std::filesystem::remove_all(dir);
}

// DIIS with vectors long enough for the threaded overlaps and combination (U5): bitwise the same steps on one thread,
// on several and with the history on disk (serial), whatever the thread count.
TEST_CASE("cc: DIIS steps of long vectors are the same on one thread, on several and on disk") {
  const auto dir = testing_dusk::temp_dir() / "dusk_diis_long_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directory(dir);
  const int nt = omp_get_max_threads();
  auto run = [&](int threads, bool on_disk) {
    omp_set_num_threads(threads);
    ccdetail::Diis d;
    if (on_disk) d.disk_dir = dir.string();
    unsigned s = 4711;
    auto rnd = [&] { return (s = s * 1103515245u + 12345u) / 4294967296.0 - 0.5; };
    std::vector<double> x(300001, 0.0);
    std::vector<std::vector<double>> steps;
    for (int it = 1; it <= 11; ++it) {
      std::vector<double> e(x.size());
      for (double& v : e) v = rnd() / it;
      std::vector<double> xn = x;
      for (std::size_t k = 0; k < x.size(); ++k) xn[k] += e[k];
      x = d.next(std::move(xn), std::move(e));
      steps.push_back(x);
    }
    omp_set_num_threads(nt);
    return steps;
  };
  const auto one = run(1, false), many = run(std::max(nt, 4), false), disk = run(std::max(nt, 4), true);
  CHECK(one == many);
  CHECK(one == disk);
  std::filesystem::remove_all(dir);
}

// (ac|bd) on disk (MOBlock) and applied row by row in the residual and in the Lambda pass: the same CCSD, (T) and density
// as with it in memory. Water def2-SVP, o = 5, v = 19: (ac|bd) 1.04 MB; memory_mb 4 leaves less (asserted). Tolerances
// fixed before the run: energies 1e-10, density elements 1e-9 (those of this file).
TEST_CASE("cc: closed-shell CCSD(T) and density with (ac|bd) on disk equal the in-memory run") {
  const Molecule mol = read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/water.xyz", 0, 1);
  Options o = tight(false);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  SCF scf(mol, load_basis(mol, "def2-svp"), o);
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const CCOptions co{.conv_energy = 1e-13, .conv_residual = 1e-12};
  const CCResult a = cc(scf, hf, co);
  const std::size_t no = static_cast<std::size_t>(hf.wfn.nalpha), nv = hf.wfn.nmo - no;
  REQUIRE(8.0 * nv * nv * nv * nv <= ccdetail::ccsd_vvvv_budget(no, nv, scf.options()));  // default: in memory
  scf.options().memory_mb = 4;
  REQUIRE(8.0 * nv * nv * nv * nv > ccdetail::ccsd_vvvv_budget(no, nv, scf.options()));   // now on disk
  const CCResult b = cc(scf, hf, co);
  double dd = 0;
  for (int s = 0; s < 2; ++s)
    for (std::size_t k = 0; k < a.D[s].a.size(); ++k) dd = std::max(dd, std::abs(a.D[s].a[k] - b.D[s].a[k]));
  MESSAGE("(ac|bd) in memory - on disk: CCSD ", a.e_ccsd_corr - b.e_ccsd_corr, ", (T) ", a.e_triples - b.e_triples,
          ", density ", dd);
  CHECK(std::abs(a.e_ccsd_corr - b.e_ccsd_corr) < kEnergyTol);
  CHECK(std::abs(a.e_triples - b.e_triples) < kEnergyTol);
  CHECK(dd < kDensityTol);
}

// (ia|bc) on disk too: read in slices of i in the residual, the Lambda pass and (T) (occupied blocks); the same CCSD,
// (T) and density. Water def2-SVP: memory_mb 2.8 leaves less than ovvv and its 2A - A form (asserted). Tolerances of
// this file, fixed before the run.
TEST_CASE("cc: closed-shell CCSD(T) and density with (ia|bc) and (ac|bd) on disk equal the in-memory run") {
  const Molecule mol = read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/water.xyz", 0, 1);
  Options o = tight(false);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  SCF scf(mol, load_basis(mol, "def2-svp"), o);
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const CCOptions co{.conv_energy = 1e-13, .conv_residual = 1e-12};
  const CCResult a = cc(scf, hf, co);
  const std::size_t no = static_cast<std::size_t>(hf.wfn.nalpha), nv = hf.wfn.nmo - no;
  REQUIRE_FALSE(ccdetail::ccsd_ovvv_on_disk(no, nv, scf.options()));
  scf.options().memory_mb = 2.8;
  scf.options().scratch_dir = temp_dir().string();  // not the working directory: tests run in parallel there
  REQUIRE(ccdetail::ccsd_ovvv_on_disk(no, nv, scf.options()));
  const CCResult b = cc(scf, hf, co);
  double dd = 0;
  for (int s = 0; s < 2; ++s)
    for (std::size_t k = 0; k < a.D[s].a.size(); ++k) dd = std::max(dd, std::abs(a.D[s].a[k] - b.D[s].a[k]));
  MESSAGE("(ia|bc), (ac|bd) in memory - on disk: CCSD ", a.e_ccsd_corr - b.e_ccsd_corr, ", (T) ", a.e_triples - b.e_triples,
          ", density ", dd);
  CHECK(std::abs(a.e_ccsd_corr - b.e_ccsd_corr) < kEnergyTol);
  CHECK(std::abs(a.e_triples - b.e_triples) < kEnergyTol);
  CHECK(dd < kDensityTol);
}

// The per-block route (all nmo^4 does not fit memory_mb) cuts the blocks from grouped integral passes: the same CCSD,
// (T) and density as the all-MO route. Water def2-SVP: memory_mb 6 is below the all-MO route (9.6 MB, no AO tensor
// asserted below) with (ac|bd) and (ia|bc) in memory (asserted); 4 puts (ac|bd) on disk, 2.8 (ia|bc) too (the two tests
// above). Counts the bite integral passes of each run: mo_eri (post_mo_eri) and half transforms to disk
// (post_mo_block_disk). Tolerances of this file, fixed before the run.
TEST_CASE("cc: grouped integral passes equal the in-memory blocks (closed shell, small memory_mb)") {
  const Molecule mol = read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/water.xyz", 0, 1);
  Options o = tight(false);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  SCF scf(mol, load_basis(mol, "def2-svp"), o);
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const CCOptions co{.conv_energy = 1e-13, .conv_residual = 1e-12, .triples = true, .density = true};
  const CCResult a = cc(scf, hf, co);
  const std::size_t no = static_cast<std::size_t>(hf.wfn.nalpha), nv = hf.wfn.nmo - no;
  // passes: blocks in memory, (vv) and (oo) one mo_eri pass each (one per block, 7, before U4); (ac|bd) on disk: its
  // half transform, (ov|vv) with (oo|vv) one mo_eri pass (before: 6 + 1); (ia|bc) on disk too: oovv, ovvv and vvvv one
  // half transform (before: 5 + 2)
  struct Run {
    double mb;
    long want_mo_eri, want_disk, mo_eri, disk, ao;
  };
  std::vector<Run> runs = {{6, 2, 0, 0, 0, 0}, {4, 2, 1, 0, 0, 0}, {2.8, 1, 1, 0, 0, 0}};
  for (Run& r : runs) {
    scf.options().memory_mb = r.mb;
    if (r.mb == 6) {
      REQUIRE(8.0 * nv * nv * nv * nv <= ccdetail::ccsd_vvvv_budget(no, nv, scf.options()));
      REQUIRE_FALSE(ccdetail::ccsd_ovvv_on_disk(no, nv, scf.options()));
    }
    TimerTable tab;
    CCResult b;
    {
      TimerScope scope(tab);
      b = cc(scf, hf, co);
    }
    for (const TimerEntry& e : tab.entries()) {
      if (!std::strcmp(e.name, "post_mo_eri")) r.mo_eri = e.calls;
      if (!std::strcmp(e.name, "post_mo_block_disk")) r.disk = e.calls;
      if (!std::strcmp(e.name, "post_ao_eri")) r.ao = e.calls;
    }
    double dd = 0;
    for (int s = 0; s < 2; ++s)
      for (std::size_t k = 0; k < a.D[s].a.size(); ++k) dd = std::max(dd, std::abs(a.D[s].a[k] - b.D[s].a[k]));
    std::printf("cc PRINT grouped passes, memory_mb %g: bite passes mo_eri %ld, to disk %ld (AO tensor %ld); all-MO - "
                "per-block route: CCSD %.2e, (T) %.2e, density %.2e\n",
                r.mb, r.mo_eri, r.disk, r.ao, a.e_ccsd_corr - b.e_ccsd_corr, a.e_triples - b.e_triples, dd);
    CHECK(r.ao == 0);  // the per-block route without the AO tensor
    CHECK(r.mo_eri == r.want_mo_eri);
    CHECK(r.disk == r.want_disk);
    CHECK(std::abs(a.e_ccsd_corr - b.e_ccsd_corr) < kEnergyTol);
    CHECK(std::abs(a.e_triples - b.e_triples) < kEnergyTol);
    CHECK(dd < kDensityTol);
  }
  scf.options().memory_mb = o.memory_mb;
}

// The fallback of the grouped passes: one pass per block when a group's pass and cut exceed both memory_mb and the
// iterations' own need. LiH def2-SVP with a frozen core (o = 1, v = 12, v >> o): the (v v) group's pass over (a a|v v)
// with the packed (ac|bd) needs more than the blocks and working set; Spill::Never keeps (ac|bd) and (ia|bc) in memory
// at memory_mb 0.3 (below the all-MO route). Passes: oovv, ovvv, vvvv one each, (o o) group one = 4 mo_eri. The same
// CCSD, (T) and density as the all-MO route. Tolerances of this file, fixed before the run.
TEST_CASE("cc: grouped integral passes fall back to one pass per block (closed shell, frozen core)") {
  const Molecule mol = read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/lih.xyz", 0, 1);
  Options o = tight(false);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  SCF scf(mol, load_basis(mol, "def2-svp"), o);
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const CCOptions co{.frozen_core = 1, .conv_energy = 1e-13, .conv_residual = 1e-12, .triples = true, .density = true};
  const CCResult a = cc(scf, hf, co);
  scf.options().memory_mb = 0.3;
  scf.options().spill = Spill::Never;
  TimerTable tab;
  CCResult b;
  {
    TimerScope scope(tab);
    b = cc(scf, hf, co);
  }
  long mo_eri = 0, disk = 0, ao = 0;
  for (const TimerEntry& e : tab.entries()) {
    if (!std::strcmp(e.name, "post_mo_eri")) mo_eri = e.calls;
    if (!std::strcmp(e.name, "post_mo_block_disk")) disk = e.calls;
    if (!std::strcmp(e.name, "post_ao_eri")) ao = e.calls;
  }
  double dd = 0;
  for (int s = 0; s < 2; ++s)
    for (std::size_t k = 0; k < a.D[s].a.size(); ++k) dd = std::max(dd, std::abs(a.D[s].a[k] - b.D[s].a[k]));
  std::printf("cc PRINT grouped passes fallback (LiH, frozen core): bite passes mo_eri %ld, to disk %ld (AO tensor %ld); "
              "all-MO - per-block route: CCSD %.2e, (T) %.2e, density %.2e\n",
              mo_eri, disk, ao, a.e_ccsd_corr - b.e_ccsd_corr, a.e_triples - b.e_triples, dd);
  CHECK(ao == 0);
  CHECK(mo_eri == 4);
  CHECK(disk == 0);
  CHECK(std::abs(a.e_ccsd_corr - b.e_ccsd_corr) < kEnergyTol);
  CHECK(std::abs(a.e_triples - b.e_triples) < kEnergyTol);
  CHECK(dd < kDensityTol);
  scf.options() = o;
}
