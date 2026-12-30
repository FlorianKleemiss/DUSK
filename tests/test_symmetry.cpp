// Options::symmetry: the action of the group on the basis functions, and energies against the run without it.
#include <cmath>

#include "doctest.h"

#include <array>
#include <cmath>
#include <numbers>

#include <bite/drivers.hpp>

#include "common.hpp"
#include "core/symmetry.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

// methane with its axes along x, y, z: Td, every operation permutes the axes
Molecule methane(int charge = 0, int mult = 1) {
  const double a = 0.6276;
  return make_mol({{6, {0, 0, 0}}, {1, {a, a, a}}, {1, {-a, -a, a}}, {1, {-a, a, -a}}, {1, {a, -a, -a}}}, charge, mult);
}

Result energy(const Molecule& m, Options o, bool symmetry, const char* aux = "def2-universal-jkfit") {
  o.symmetry = symmetry, o.convergence = Convergence::tight();
  const bite::Basis b = load_basis(m, "def2-tzvp");
  SCF scf(m, b, o);
  scf.set_aux_basis(load_basis(m, aux));
  return scf.run();
}

}  // namespace

TEST_SUITE("symmetry") {
  TEST_CASE("symmetry: operations found") {
    const auto s = find_symmetry(methane());
    REQUIRE(s);
    CHECK(s->order() == 24);
    CHECK(s->orbit == std::vector<int>{1, 4, 0, 0, 0});
    CHECK(find_symmetry(make_mol({{8, {0, 0, 0}}, {1, {0.9, 0.1, 0}}, {1, {-0.2, 0.95, 0.3}}})) == nullptr);
    CHECK(find_symmetry(make_mol({{6, {0, 0, 0}}, {8, {0, 0, 1.1}}, {8, {0, 0, -1.1}}})) == nullptr);  // linear
    // one atom moved by more than the tolerance
    Molecule m = methane();
    m.atoms[1].position[0] += 0.01;
    CHECK((!find_symmetry(m) || find_symmetry(m)->order() < 24));
  }

  TEST_CASE("symmetry: overlap and fitted functions are invariant, up to l = 6") {
    const Molecule m = methane();
    const auto s = find_symmetry(m);
    for (const char* name : {"def2-tzvp", "def2-universal-jkfit", "cc-pv6z-rifit"}) {
      const bite::Basis b = load_basis(m, name);
      const SymmetryMap map(b, s);
      Matrix S(b.nbf(), b.nbf());
      S.a = bite::overlap(b);
      Matrix A = S;
      map.average(A, 2);
      double d = 0;
      for (std::size_t k = 0; k < A.a.size(); ++k) d = std::max(d, std::abs(A.a[k] - S.a[k]));
      CHECK(d < 1e-12);
    }
    // every pair is in exactly one orbit
    const bite::Basis b = load_basis(m, "def2-tzvp");
    std::size_t sum = 0, kept = 0;
    for (int w : SymmetryMap(b, s).pair_orbits()) sum += (std::size_t)w, kept += w > 0;
    CHECK(sum == b.nshell() * (b.nshell() + 1) / 2);
    CHECK(kept < sum / 2);  // the pairs on the central carbon stand for themselves
  }

  TEST_CASE("symmetry: energies of the run without it") {
    struct Case { const char* method; JKMethod jk; double mb; Reference ref; };
    for (const Case& c : {Case{"hf", JKMethod::COSX, 1000, Reference::Restricted}, Case{"pbe", JKMethod::RI, 1000, Reference::Restricted},
                          Case{"pbe", JKMethod::RI, 5, Reference::Restricted}, Case{"b3lyp", JKMethod::COSX, 1000, Reference::Unrestricted},
                          Case{"tpss", JKMethod::RI, 1000, Reference::Restricted}}) {
      CAPTURE(c.method);
      CAPTURE(c.mb);
      Options o;
      o.method = c.method, o.jk = c.jk, o.memory_mb = c.mb, o.reference = c.ref;
      const Result a = energy(methane(), o, false), b = energy(methane(), o, true);
      CHECK(b.converged);
      // COSX: its screening; the run without symmetry of the molecule mirrored or turned by 90 degrees moves by 4e-9
      CHECK(std::abs(a.energy - b.energy) < (c.jk == JKMethod::COSX ? 2e-8 : 1e-9));
    }
  }

  // the whole Fock matrix is averaged: with Vxc alone rounding errors grew in DIIS, 14 iterations instead of 11 here
  TEST_CASE("symmetry: as many iterations as without (benzene PBE), also with the coarse XC grid") {
    std::vector<std::pair<int, std::array<double, 3>>> at;
    for (int k = 0; k < 6; ++k)
      for (const auto& [z, d] : {std::pair{6, 1.397}, std::pair{1, 2.481}})
        at.push_back({z, {d * std::cos(k * std::numbers::pi / 3), d * std::sin(k * std::numbers::pi / 3), 0}});
    Molecule m;
    for (const auto& [z, x] : at) m.atoms.push_back({z, {x[0] / 0.529177210903, x[1] / 0.529177210903, 0}});
    const bite::Basis b = load_basis(m, "def2-svp"), aux = load_basis(m, "def2-universal-jkfit");
    for (const int coarse : {0, 1}) {
      Result r[2];
      for (int k = 0; k < 2; ++k) {
        Options o;
        o.method = "pbe", o.jk = JKMethod::RI, o.convergence = Convergence::tight(), o.symmetry = k > 0;
        o.xc_coarse_level = coarse, o.xc_grid_final = coarse ? 1e-5 : 0;
        SCF scf(m, b, o);
        scf.set_aux_basis(aux);
        r[k] = scf.run();
        REQUIRE(r[k].converged);
      }
      CHECK(std::abs(r[1].energy - r[0].energy) < 1e-9);
      CHECK(r[1].iterations <= r[0].iterations + 1);
    }
  }

  // J is made from one shell pair per orbit: with atoms 1e-6 bohr off their images the energy came out 1e-5 Eh off
  TEST_CASE("symmetry: positions with rounding errors are made exact") {
    Molecule m = methane();
    const double d[5] = {1e-6, -2e-6, 1.5e-6, 5e-7, -1e-6};
    for (int i = 0; i < 5; ++i) m.atoms[i].position[i % 3] += d[i];
    Molecule e = m;
    REQUIRE(symmetrise(e));
    CHECK(find_symmetry(e)->order() == 24);
    for (int i = 0; i < 5; ++i)
      for (int x = 0; x < 3; ++x) CHECK(std::abs(e.atoms[i].position[x] - m.atoms[i].position[x]) < 1e-5);
    Molecule again = e;
    CHECK(!symmetrise(again));
    Options o;
    o.method = "pbe", o.memory_mb = 5, o.jk = JKMethod::RI;
    CHECK(std::abs(energy(m, o, true).energy - energy(e, o, false).energy) < 1e-9);
  }

  TEST_CASE("symmetry: a density that breaks it falls back to the run without") {
    Options o;
    o.method = "pbe", o.reference = Reference::Unrestricted;
    const Result a = energy(methane(1, 2), o, false), b = energy(methane(1, 2), o, true);  // hole in t2
    CHECK(std::abs(a.energy - b.energy) < 1e-7);
  }

  // the averaged Fock matrix leads a spin-broken start to a symmetric state 0.010 Eh higher, without a word
  TEST_CASE("symmetry: a start that breaks the spin symmetry is not averaged away") {
    const Molecule m = make_mol({{8, {0, 0, 0}}, {1, {0, 1.6, 1.2}}, {1, {0, -1.6, 1.2}}});  // water, OH 2 A
    REQUIRE(find_symmetry(m));
    const bite::Basis b = load_basis(m, "def2-svp"), aux = load_basis(m, "def2-universal-jkfit");
    const auto run = [&](bool symmetry, bool read) {
      Options o;
      o.reference = Reference::Unrestricted, o.jk = JKMethod::COSX, o.symmetry = symmetry, o.convergence = Convergence::tight();
      if (!read) o.broken_symmetry = 45;
      SCF scf(m, b, o);
      scf.set_aux_basis(aux);
      if (read) {
        Options p = o;
        p.symmetry = false, p.broken_symmetry = 45;
        SCF start(m, b, p);
        start.set_aux_basis(aux);
        scf.set_guess(start.run().wfn);
      }
      return scf.run().energy;
    };
    const double e = run(false, false);
    Options h;
    h.jk = JKMethod::COSX;
    SCF restricted(m, b, h);
    restricted.set_aux_basis(aux);
    CHECK(e < restricted.run().energy - 0.1);  // the broken state, not the restricted one
    CHECK(std::abs(run(true, false) - e) < 1e-7);
    CHECK(std::abs(run(true, true) - e) < 1e-7);
  }

  TEST_CASE("symmetry: no derivatives from the symmetric builders") {
    Options o;
    o.method = "pbe", o.symmetry = true;
    const Molecule m = methane();
    SCF scf(m, load_basis(m, "def2-svp"), o);
    scf.set_aux_basis(load_basis(m, "def2-universal-jkfit"));
    const Result r = scf.run();
    CHECK_THROWS(scf.gradient(r));
  }
}
