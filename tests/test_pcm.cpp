// Implicit solvent (Options::solvent, dusk/solvent.hpp): C-PCM, IEF-PCM and COSMO energies and gradients against pyscf's
// solvent.PCM (tests/ref/pyscf_pcm.inc, written by tools/gen_pcm_refs.py), the response products against differences of
// the Fock matrix, the gradient against central finite differences of DUSK's own energy.
#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.hpp"
#include "core/linalg.hpp"
#include "dusk/ci.hpp"
#include "dusk/solvent.hpp"
#include "dusk/tddft.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

struct PcmRef {
  const char* id;
  int points;  // surface points of pyscf
  double e, evac, esolv;
  std::vector<double> g;  // [atom][xyz], hartree/bohr; empty: no gradient reference
};
const std::vector<PcmRef> kRef = {
#include "ref/pyscf_pcm.inc"
};
const PcmRef& ref(const std::string& id) {
  for (const auto& r : kRef)
    if (id == r.id) return r;
  throw std::logic_error("no pyscf PCM reference " + id);
}

// the geometries of tools/gen_pcm_refs.py (angstrom), distorted so that no gradient component vanishes by symmetry
Molecule water_d(int charge = 0, int mult = 1) {
  return make_mol({{8, {0, 0, 0.117790}}, {1, {0.05, 0.755453, -0.471161}}, {1, {0, -0.80, -0.45}}}, charge, mult);
}
Molecule formaldehyde() {
  return make_mol({{6, {0, 0, -0.53}}, {8, {0.02, 0, 0.675}}, {1, {0, 0.94, -1.12}}, {1, {0.05, -0.93, -1.10}}});
}
Molecule acetate() {
  return make_mol({{6, {-1.52, 0.0, 0.0}}, {1, {-1.90, 1.025, 0.0}}, {1, {-1.90, -0.512, 0.888}}, {1, {-1.88, -0.512, -0.888}},
                   {6, {0.02, 0.0, 0.02}}, {8, {0.60, 1.11, 0.0}}, {8, {0.62, -1.10, -0.05}}},
                  -1, 1);
}

struct Case {
  const char* id;
  Molecule mol;
  const char* method;
  bool uhf;
  SolventModel model;
  double eps;
  int points;
};
constexpr double kEpsWater = 78.3553;

std::vector<Case> cases() {
  return {
      {"water_hf_cpcm", water_d(), "hf", false, SolventModel::CPCM, 0, 302},
      {"water_hf_iefpcm", water_d(), "hf", false, SolventModel::IEFPCM, 0, 302},
      {"water_hf_cosmo_chloroform", water_d(), "hf", false, SolventModel::COSMO, 0, 302},
      {"water_hf_cpcm_194", water_d(), "hf", false, SolventModel::CPCM, 0, 194},
      {"formaldehyde_hf_cpcm_acetonitrile", formaldehyde(), "hf", false, SolventModel::CPCM, 0, 302},
      {"formaldehyde_hf_iefpcm", formaldehyde(), "hf", false, SolventModel::IEFPCM, 0, 302},
      {"acetate_hf_cpcm", acetate(), "hf", false, SolventModel::CPCM, 0, 302},
      {"acetate_hf_iefpcm", acetate(), "hf", false, SolventModel::IEFPCM, 0, 302},
      {"water+_uhf_cpcm", water_d(1, 2), "hf", true, SolventModel::CPCM, 0, 302},
      {"water_pbe_cpcm", water_d(), "pbe", false, SolventModel::CPCM, 0, 302},
      {"acetate_pbe_iefpcm", acetate(), "pbe", false, SolventModel::IEFPCM, 0, 302},
      {"water+_upbe_cpcm", water_d(1, 2), "pbe", true, SolventModel::CPCM, 0, 302},
  };
}

Solvent solvent_of(const Case& c) {
  Solvent s;
  const std::string id = c.id;
  s.name = id.find("chloroform") != std::string::npos ? "chloroform" : id.find("acetonitrile") != std::string::npos ? "acetonitrile" : "water";
  s.model = c.model;
  s.lebedev_points = c.points;
  return s;
}

// converged far below the default: the error of a gradient is first order in what the SCF leaves
Options popt(const Case& c, bool solvent = true) {
  Options o = tight(c.uhf);
  o.method = c.method;
  o.convergence = {1e-10, 2e-9, 2e-8, 1e-9, 1e-8};
  if (solvent) o.solvent = solvent_of(c);
  return o;
}

double max_dev(const Matrix& g, const std::vector<double>& r) {
  double m = 0;
  for (std::size_t k = 0; k < r.size(); ++k) m = std::max(m, std::abs(g.a[k] - r[k]));
  return m;
}

}  // namespace

TEST_CASE("pcm: C-PCM energies against pyscf") {
  // HF: total energies and the reaction-field energy against pyscf; DFT: the grids differ (DUSK grid 3, pyscf level 3),
  // so the solvation shift E - E_vacuum and the reaction-field energy are compared
  double worst_hf = 0, worst_dft = 0;
  for (const Case& c : cases()) {
    const PcmRef& r = ref(c.id);
    const auto basis = load_basis(c.mol, "def2-svp");
    CHECK(pcm_surface(c.mol, solvent_of(c)).points.size() == (std::size_t)r.points);
    SCF vac(c.mol, basis, popt(c, false));
    const Result rv = vac.run();
    SCF scf(c.mol, basis, popt(c));
    const Result rs = scf.run();
    REQUIRE(rv.converged);
    REQUIRE(rs.converged);
    REQUIRE(rs.components.count("solvent") == 1);
    CHECK(rv.components.count("solvent") == 0);
    const double es = rs.components.at("solvent");
    const double dshift = (rs.energy - rv.energy) - (r.e - r.evac), dsolv = es - r.esolv;
    char line[256];
    std::snprintf(line, sizeof line, "%-34s E = %.10f  - pyscf %+.1e (vacuum %+.1e), shift %+.1e, E_solvent %.10f %+.1e", c.id,
                  rs.energy, rs.energy - r.e, rv.energy - r.evac, dshift, es, dsolv);
    MESSAGE(line);
    if (std::string(c.method) == "hf") {
      worst_hf = std::max({worst_hf, std::abs(rs.energy - r.e), std::abs(dsolv)});
      CHECK(std::abs(rs.energy - r.e) < 1e-9);
      CHECK(std::abs(dsolv) < 1e-9);
    } else {
      worst_dft = std::max({worst_dft, std::abs(dshift), std::abs(dsolv)});
      CHECK(std::abs(dshift) < 2e-7);
      CHECK(std::abs(dsolv) < 2e-7);
    }
  }
  MESSAGE("largest deviation from pyscf: HF ", worst_hf, " Eh (total and solvent energy), DFT ", worst_dft, " Eh (shift and solvent energy)");
}

TEST_CASE("pcm: response products are the derivative of the Fock matrix") {
  const Molecule mol = water_d();
  const auto basis = load_basis(mol, "def2-svp");
  SCF scf(mol, basis, tight());
  const Result r = scf.run();
  REQUIRE(r.converged);
  const Matrix D = r.wfn.total_density();
  const std::size_t n = basis.nbf();
  Matrix dD(n, n);  // a symmetric density change
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) dD(i, j) = dD(j, i) = 0.01 * std::sin(1.0 + 3.0 * i + 7.0 * j);
  for (SolventModel m : {SolventModel::CPCM, SolventModel::IEFPCM}) {
    Solvent s;
    s.name = "water";
    s.model = m;
    auto p = pcm(scf, s);
    Matrix F0(n, n), F1(n, n), Fp(n, n), Fm(n, n), R(n, n);
    Matrix Dp = D, Dm = D;
    la::axpy(Dp, 1.0, dD);
    la::axpy(Dm, -1.0, dD);
    const double e0 = p->evaluate(D, F0), ep = p->evaluate(Dp, Fp), em = p->evaluate(Dm, Fm);
    REQUIRE(p->response(D, dD, R));
    // E is quadratic in D: the differences are exact up to rounding
    double worst = 0;
    for (std::size_t k = 0; k < n * n; ++k) worst = std::max(worst, std::abs(0.5 * (Fp.a[k] - Fm.a[k]) - R.a[k]));
    const double second = 0.5 * (ep + em) - e0, first = 0.5 * (ep - em);
    MESSAGE(std::string(m == SolventModel::CPCM ? "C-PCM" : "IEF-PCM"), ": |dF - response| = ", worst, ", first order ", first - la::dot(F0, dD),
            ", second order ", second - 0.5 * la::dot(dD, R));
    CHECK(worst < 1e-12);
    CHECK(std::abs(first - la::dot(F0, dD)) < 1e-12);
    CHECK(std::abs(second - 0.5 * la::dot(dD, R)) < 1e-12);
    // F is symmetric and the energy is the reaction-field energy of a solvated molecule: negative
    CHECK(la::nearly_symmetric(F0));
    CHECK(e0 < 0);
  }
  // the second-order solver uses the response: it reaches the DIIS solution
  for (const Case& c : {cases()[1], cases()[8]}) {
    Options o = popt(c), o2 = o;
    o.second_order = SecondOrder::Off;
    o2.second_order = SecondOrder::On;
    o2.stability_check = true;
    const Result a = run(c.mol, "def2-svp", o), b = run(c.mol, "def2-svp", o2);
    REQUIRE(a.converged);
    REQUIRE(b.converged);
    MESSAGE(std::string(c.id), ": DIIS ", a.energy, ", second order ", b.energy, " (", b.iterations, " iterations), lowest Hessian eigenvalue ",
            b.lowest_hessian_eigenvalue);
    CHECK(std::abs(a.energy - b.energy) < 1e-9);
    CHECK(b.lowest_hessian_eigenvalue > 0);
  }
}

TEST_CASE("pcm: gradient against pyscf and finite differences") {
  double worst_pyscf = 0, worst_fd = 0;
  for (const Case& c : cases()) {
    const PcmRef& r = ref(c.id);
    const bool fd = std::string(c.id) == "water_hf_cpcm" || std::string(c.id) == "water_hf_iefpcm" ||
                    std::string(c.id) == "water+_uhf_cpcm" || std::string(c.id) == "water_pbe_cpcm";
    if (r.g.empty() && !fd) continue;
    const auto basis = load_basis(c.mol, "def2-svp");
    SCF scf(c.mol, basis, popt(c));
    const Result res = scf.run();
    REQUIRE(res.converged);
    const Matrix g = scf.gradient(res);
    if (!r.g.empty()) {
      const double d = max_dev(g, r.g);
      worst_pyscf = std::max(worst_pyscf, d);
      MESSAGE(std::string(c.id), ": max |g - pyscf| = ", d);
      CHECK(d < 1e-8);
    }
    if (!fd) continue;
    // central differences of DUSK's energy along every coordinate of one atom (all atoms for the C-PCM water)
    const double h = 1e-4;
    double worst = 0;
    const std::size_t nat = c.mol.atoms.size();
    for (std::size_t a = 0; a < nat; ++a) {
      if (a > 0 && std::string(c.id) != "water_hf_cpcm") break;
      for (int x = 0; x < 3; ++x) {
        double e[2];
        for (int s = 0; s < 2; ++s) {
          Molecule m = c.mol;
          m.atoms[a].position[x] += s ? -h : h;
          const Result rr = run(m, "def2-svp", popt(c));
          REQUIRE(rr.converged);
          e[s] = rr.energy;
        }
        worst = std::max(worst, std::abs((e[0] - e[1]) / (2 * h) - g(a, x)));
      }
    }
    worst_fd = std::max(worst_fd, worst);
    MESSAGE(std::string(c.id), ": max |g - finite difference| = ", worst);
    CHECK(worst < 2e-8);
  }
  MESSAGE("largest gradient deviation: from pyscf ", worst_pyscf, ", from finite differences ", worst_fd, " Eh/bohr");
}

TEST_CASE("pcm: options, solvent table, the perturbation route, no solvent by default") {
  CHECK(solvent_epsilon("water") == 78.3553);
  CHECK(solvent_epsilon("DMSO") == 46.826);
  CHECK(solvent_epsilon("Di-Methyl Sulfoxide") == 46.826);
  CHECK(solvent_epsilon("n,n-dimethylformamide") == solvent_epsilon("dmf"));
  CHECK_THROWS_AS(solvent_epsilon("whisky"), std::invalid_argument);
  const auto names = solvent_names();
  CHECK(std::is_sorted(names.begin(), names.end()));
  CHECK(std::find(names.begin(), names.end(), "acetonitrile") != names.end());

  Options def;
  CHECK(!def.solvent.active());
  const Molecule mol = water_d();
  const auto basis = load_basis(mol, "def2-svp");
  const Options o0 = tight();
  {
    Options bad = o0;
    bad.solvent.name = "whisky";
    CHECK_THROWS_AS(SCF(mol, basis, bad).run(), std::invalid_argument);
    bad.solvent = {};
    bad.solvent.eps = 0.5;
    CHECK_THROWS_AS(SCF(mol, basis, bad).run(), std::invalid_argument);
    bad.solvent.eps = 10;
    bad.solvent.lebedev_points = 300;
    CHECK_THROWS_AS(SCF(mol, basis, bad).run(), std::invalid_argument);
  }
  // Options::solvent and the same term added as a perturbation give the same energy; eps alone works without a name
  Options os = o0;
  os.solvent.eps = kEpsWater;
  SCF a(mol, basis, os);
  const Result ra = a.run();
  SCF b(mol, basis, o0);
  Solvent s;
  s.name = "water";
  b.add_perturbation(pcm(b, s));
  const Result rb = b.run();
  REQUIRE(ra.converged);
  REQUIRE(rb.converged);
  CHECK(std::abs(ra.energy - rb.energy) < 1e-10);
  // first order in the density: the first run ends with quasi-Newton steps, the perturbed one with DIIS (1.4e-9)
  CHECK(std::abs(ra.components.at("solvent") - rb.components.at("perturbation")) < 1e-8);
  CHECK(b.perturbation_count() == 1);
  CHECK(a.perturbation_count() == 0);  // the solvent is not one of the user's perturbations
  // switched off again on the same object: the vacuum energy, no solvent component
  a.options().solvent = {};
  const Result rv = a.run();
  SCF c(mol, basis, o0);
  const Result rc = c.run();
  CHECK(rv.components.count("solvent") == 0);
  CHECK(std::abs(rv.energy - rc.energy) < 1e-10);
  // a conductor (eps infinite) screens more than water
  a.options().solvent.eps = std::numeric_limits<double>::infinity();
  const Result ri = a.run();
  REQUIRE(ri.converged);
  CHECK(ri.components.at("solvent") < ra.components.at("solvent"));
}

TEST_CASE("pcm: CI refuses a solvated reference") {
  // the CI Hamiltonian is H + ERIs only: on a PCM reference its energies would lack the reaction field
  const Case c = cases()[0];
  SCF scf(c.mol, load_basis(c.mol, "def2-svp"), popt(c));
  const Result r = scf.run();
  REQUIRE(r.converged);
  CHECK_THROWS_AS(ci(scf, r), std::invalid_argument);
}

TEST_CASE("pcm: excitation energies with equilibrium solvation against pyscf") {
  // tools/gen_pcm_td_refs.py: pyscf TDA / TDHF with equilibrium_solvation=True, lowest 3 states (Eh). Without the
  // solvent's response the same orbitals give states up to 7e-3 Eh higher; triplets have no solvent response.
  struct TdRef {
    int c;  // index into cases()
    TDKind kind;
    bool triplet;
    std::vector<double> w;
  };
  const std::vector<TdRef> refs = {
      {0, TDKind::TDA, false, {0.356451682025, 0.424185801812, 0.440677380512}},
      {1, TDKind::RPA, false, {0.354032093413, 0.421460011890, 0.438381181159}},
      {0, TDKind::TDA, true, {0.325396604515, 0.396997283596, 0.403274858819}},
      {8, TDKind::TDA, false, {0.090096451041, 0.251926359372, 0.542282950887}},
  };
  const std::vector<Case> cs = cases();
  double worst = 0;
  for (const TdRef& t : refs) {
    const Case& c = cs[t.c];
    SCF scf(c.mol, load_basis(c.mol, "def2-svp"), popt(c));
    const Result r = scf.run();
    REQUIRE(r.converged);
    TDOptions o;
    o.nroots = 3;
    o.kind = t.kind;
    o.triplet = t.triplet;
    o.solver = TDSolver::Dense;
    const TDResult td = tddft(scf, r, o);
    REQUIRE(td.states.size() == 3);
    for (int k = 0; k < 3; ++k) worst = std::max(worst, std::abs(td.states[k].energy - t.w[k]));
    for (int k = 0; k < 3; ++k) CHECK(std::abs(td.states[k].energy - t.w[k]) < 1e-7);
  }
  MESSAGE("largest excitation energy deviation from pyscf (equilibrium solvation): ", worst, " Eh");
}
