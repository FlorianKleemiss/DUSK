// Unrelaxed DF-CCSD one-particle density (DFCorrelationOptions::density) against pyscf 2.15.1's dfccsd.RCCSD /
// dfuccsd.UCCSD make_rdm1 with the same auxiliary basis file (tools/gen_df_ccsd_density_refs.py ->
// tests/ref/df_ccsd_density.inc, written before the implementation was run). Only AO-order and MO-phase independent
// quantities are compared: natural occupations per spin, dipole, Tr(D h) and, where no orbitals are degenerate, |gamma_MO|.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#if defined(_WIN32)
#include <io.h>  // dup, dup2, close (POSIX names, _CRT_NONSTDC_NO_DEPRECATE in tests/CMakeLists.txt)
#else
#include <unistd.h>
#endif
#include <string>
#include <vector>

#include "doctest.h"

#include <bite/drivers.hpp>

#include "common.hpp"
#include "core/linalg.hpp"
#include "dusk/df_corr.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

constexpr double kTol = 1e-8;  // fixed before the run: energies (Eh), dipole and Tr(D h) (a.u.), occupations, |gamma_MO|

struct Ref {
  const char* mol;
  const char* xyz;
  int charge, mult, nfc, naux;
  double e_hf, e_ccsd;
  std::array<double, 3> mu;
  double tr_h;
  std::vector<double> occ_a, occ_b, abs_mo;
};
const std::vector<Ref>& refs() {
  static const std::vector<Ref> r = {
#include "ref/df_ccsd_density.inc"
  };
  return r;
}

Options conv(bool uhf) {
  Options o = tight(uhf);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  return o;
}

// AO matrix of the position operator component x (origin 0)
Matrix position(const bite::Basis& b, int x) {
  const std::size_t n = b.nbf();
  const auto m = bite::multipole(b, {0, 0, 0}, 1);
  Matrix M(n, n);
  std::copy(m.begin() + x * n * n, m.begin() + (x + 1) * n * n, M.a.begin());
  return M;
}

double max_diff(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double d = 0;
  for (std::size_t k = 0; k < a.size(); ++k) d = std::max(d, std::abs(a[k] - b[k]));
  return d;
}

void compare(const std::string& mol_name, int nfc) {
  const Ref* rp = nullptr;
  for (const Ref& r : refs())
    if (mol_name == r.mol && nfc == r.nfc) rp = &r;
  REQUIRE(rp != nullptr);
  const Ref& rf = *rp;
  const bool uhf = rf.mult != 1;
  const Molecule mol = read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/" + rf.xyz, rf.charge, rf.mult);
  const bite::Basis basis = load_basis(mol, "def2-svp");
  SCF scf(mol, basis, conv(uhf));
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const bite::Basis aux = load_basis(mol, "def2-svp-rifit");
  DFCorrelationOptions o{.aux_basis = &aux, .frozen_core = nfc, .ccsd = true, .conv_energy = 1e-13, .conv_residual = 1e-11, .open_shell = uhf};
  const DFCorrelationResult e_only = df_correlation(scf, hf, o);
  o.density = true;
  const DFCorrelationResult r = df_correlation(scf, hf, o);
  std::printf("cc PRINT df density %s nfc %d (%s): naux %d, %d amplitude / %d Lambda iterations; E_HF diff %.2e, DF-CCSD %.15f diff %.2e\n",
              rf.mol, nfc, uhf ? "UHF" : "RHF", r.naux, r.iterations, r.iterations_lambda, hf.energy - rf.e_hf, r.e_ccsd, r.e_ccsd - rf.e_ccsd);
  CHECK(r.naux == rf.naux);
  CHECK(std::abs(r.e_ccsd - rf.e_ccsd) < kTol);
  CHECK(r.e_ccsd == e_only.e_ccsd);  // the density does not change the energy (same equations, same iterations)
  CHECK(r.e_mp2 == e_only.e_mp2);
  CHECK(e_only.D[0].a.empty());
  CHECK(r.iterations_lambda > 0);

  double dmu = 0;
  for (int x = 0; x < 3; ++x) {
    const Matrix M = position(basis, x);
    double mu = 0;
    for (int s = 0; s < 2; ++s) mu -= la::dot(r.D[s], M);
    for (const auto& a : mol.atoms) mu += a.Z * a.position[x];
    dmu = std::max(dmu, std::abs(mu - rf.mu[x]));
  }
  const double trh = la::dot(r.D[0], scf.core_hamiltonian()) + la::dot(r.D[1], scf.core_hamiltonian());
  const Matrix& S = scf.overlap();
  const Wavefunction& w = hf.wfn;
  double docc = 0, dmo = 0, asym = 0, dtr = 0;
  for (int s = 0; s < 2; ++s) {
    const Matrix& D = r.D[s];
    REQUIRE(D.rows == basis.nbf());
    for (std::size_t i = 0; i < D.rows; ++i)
      for (std::size_t j = 0; j < i; ++j) asym = std::max(asym, std::abs(D(i, j) - D(j, i)));
    dtr = std::max(dtr, std::abs(la::dot(D, S) - (s == 0 ? w.nalpha : w.nbeta)));
    const Matrix SC = la::gemm(S, false, w.C[w.unrestricted ? s : 0], false);
    const Matrix G = la::gemm(la::gemm(SC, true, D, false), false, SC, false);  // MO basis
    std::vector<double> occ;
    la::eigh(G, occ);
    docc = std::max(docc, max_diff(occ, s == 0 ? rf.occ_a : rf.occ_b));
    if (s == 0 && !rf.abs_mo.empty()) {
      std::vector<double> a(G.a.size());
      for (std::size_t k = 0; k < a.size(); ++k) a[k] = std::abs(G.a[k]);
      dmo = max_diff(a, rf.abs_mo);
    }
  }
  std::printf("cc PRINT   dipole diff %.2e, Tr(D h) diff %.2e, occupation diff %.2e, |gamma_MO| diff %.2e%s, asymmetry %.2e, trace - N %.2e\n", dmu,
              trh - rf.tr_h, docc, dmo, rf.abs_mo.empty() ? " (not compared: degenerate orbitals)" : "", asym, dtr);
  CHECK(dmu < kTol);
  CHECK(std::abs(trh - rf.tr_h) < kTol);
  CHECK(docc < kTol);
  CHECK(dmo < kTol);
  CHECK(asym < 1e-12);
  CHECK(dtr < 1e-10);
  if (!uhf) CHECK(max_diff(r.D[0].a, r.D[1].a) == 0.0);
}

}  // namespace

TEST_CASE("cc: fitted CCSD unrelaxed density equals pyscf's dfccsd make_rdm1 (RHF water, frozen core 0 and 1; NH3)") {
  compare("water", 0);
  compare("water", 1);
  compare("nh3", 1);
}

TEST_CASE("cc: fitted CCSD unrelaxed density of a UHF reference equals pyscf's dfuccsd make_rdm1 (NH3+)") { compare("nh3_cation", 1); }

TEST_CASE("cc: fitted CCSD density refusals") {
  const Molecule mol = water();
  SCF scf(mol, load_basis(mol, "def2-svp"), tight());
  const Result hf = scf.run();
  REQUIRE(hf.converged);
  const bite::Basis aux = load_basis(mol, "def2-svp-rifit");
  auto refuses = [&](const DFCorrelationOptions& o, const char* what) {
    try {
      df_correlation(scf, hf, o);
      FAIL("no exception: " << what);
    } catch (const std::invalid_argument& e) {
      CHECK_MESSAGE(std::string(e.what()).find(what) != std::string::npos, e.what());
    }
  };
  refuses({.aux_basis = &aux, .density = true}, "needs ccsd");
  refuses({.aux_basis = &aux, .ccsd = true, .triples = true, .density = true}, "no CCSD(T) density");
}

// memory_mb (the relaxed-CC rule of cc(), docs/CHANGES.md Y1): the DF-CCSD density holds all fitted integrals with no
// disk route, so above twice memory_mb it is refused before any integral, with the memory_mb it needs; between once and
// twice it runs (a note at verbosity >= 1) and gives the density of the default memory_mb.
TEST_CASE("cc: fitted CCSD density refused above twice memory_mb, runs between once and twice (RHF water, UHF water+)") {
  for (const bool uhf : {false, true}) {
    Molecule mol = water();
    if (uhf) mol.charge = 1, mol.multiplicity = 2;
    SCF scf(mol, load_basis(mol, "def2-svp"), tight(uhf));
    const Result hf = scf.run();
    REQUIRE(hf.converged);
    const bite::Basis aux = load_basis(mol, "def2-svp-rifit");
    const DFCorrelationOptions o{.aux_basis = &aux, .ccsd = true, .open_shell = uhf, .density = true};
    const DFCorrelationResult ref = df_correlation(scf, hf, o);  // default memory_mb (8000)
    const double mb0 = scf.options().memory_mb;
    scf.options().memory_mb = 1;
    double need_mb = 0;
    try {
      df_correlation(scf, hf, o);
      FAIL("no exception at memory_mb 1");
    } catch (const std::runtime_error& e) {
      const std::string m = e.what();
      CHECK_MESSAGE(m.find("more than 2 times memory_mb = 1;") != std::string::npos, m);
      CHECK_MESSAGE(m.find("it runs with memory_mb >= ") != std::string::npos, m);
      REQUIRE(std::sscanf(m.c_str(), "df_correlation: the DF-CCSD density needs about %lf MB", &need_mb) == 1);
    }
    std::printf("cc PRINT df density %s: estimate %.0f MB\n", uhf ? "UHF" : "RHF", need_mb);
    REQUIRE(need_mb > 2);
    scf.options().memory_mb = 0.75 * need_mb;  // between once and twice: runs
    const DFCorrelationResult r = df_correlation(scf, hf, o);
    scf.options().memory_mb = mb0;
    CHECK(std::abs(r.e_ccsd - ref.e_ccsd) < 1e-12);
    for (int s = 0; s < 2; ++s) CHECK(max_diff(r.D[s].a, ref.D[s].a) < 1e-12);
  }
}

// memory_mb for the energy-only DF-CCSD (and (T)): same rule as the density, estimate without the Lambda terms; refused
// before any integral above twice memory_mb, a note (verbosity >= 1) between once and twice, energies unchanged.
TEST_CASE("cc: energy-only DF-CCSD beyond memory_mb is refused before the integrals (RHF, UHF)") {
  for (const bool uhf : {false, true}) {
    Molecule mol = water();
    if (uhf) mol.charge = 1, mol.multiplicity = 2;
    Options so = tight(uhf);
    so.verbosity = 1;
    SCF scf(mol, load_basis(mol, "def2-svp"), so);
    const Result hf = scf.run();
    REQUIRE(hf.converged);
    const bite::Basis aux = load_basis(mol, "def2-svp-rifit");
    const DFCorrelationOptions o{.aux_basis = &aux, .ccsd = true, .triples = true, .open_shell = uhf};
    const DFCorrelationResult ref = df_correlation(scf, hf, o);
    const double mb0 = scf.options().memory_mb;
    scf.options().memory_mb = 1;
    double need_mb = 0;
    try {
      df_correlation(scf, hf, o);
      FAIL("no exception at memory_mb 1");
    } catch (const std::runtime_error& e) {
      const std::string m = e.what();
      CHECK_MESSAGE(m.find("more than 2 times memory_mb = 1;") != std::string::npos, m);
      CHECK_MESSAGE(m.find("or use cc() (exact") != std::string::npos, m);
      REQUIRE(std::sscanf(m.c_str(), "df_correlation: the energy-only DF-CCSD needs about %lf MB", &need_mb) == 1);
    }
    std::printf("cc PRINT df energy %s: estimate %.0f MB\n", uhf ? "UHF" : "RHF", need_mb);
    REQUIRE(need_mb > 2);
    scf.options().memory_mb = 0.75 * need_mb;  // between once and twice: runs, with the note
    const std::string log = (temp_dir() / "df_energy_note.txt").string();
    std::fflush(stdout);
    const int saved = dup(fileno(stdout));
    std::FILE* f = std::freopen(log.c_str(), "w", stdout);
    REQUIRE(f != nullptr);
    DFCorrelationResult r;
    try {
      r = df_correlation(scf, hf, o);
    } catch (...) {
      std::fflush(stdout), dup2(saved, fileno(stdout)), close(saved);
      throw;
    }
    std::fflush(stdout), dup2(saved, fileno(stdout)), close(saved);
    std::string note;
    {
      std::ifstream in(log);
      for (std::string l; std::getline(in, l);) note += l + "\n";
    }
    std::remove(log.c_str());
    CHECK_MESSAGE(note.find("the energy-only DF-CCSD needs about") != std::string::npos, note);
    CHECK(r.e_ccsd == ref.e_ccsd);  // bit identical
    CHECK(r.e_triples == ref.e_triples);
    scf.options().memory_mb = mb0;
  }
}
