// Feature combinations of docs/user-guide.md section 3 ("What combines with what") that had neither a test nor a refusal
// test: one case per cell, named with the suite prefix of the feature it exercises (mp2:, cc:, local:, response:,
// gradient:, ...). Every refusal is checked for its exception type and a stable part of the message.
#include "doctest.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <cmath>
#include <functional>
#include <memory>
#include <cstdio>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "common.hpp"
#include "dusk/cc.hpp"
#include "dusk/df_corr.hpp"
#include "dusk/local.hpp"
#include "dusk/ecp.hpp"
#include "dusk/hessian.hpp"
#include "dusk/mp2.hpp"
#include "dusk/opt.hpp"
#include "dusk/response.hpp"
#include "dusk/solvent.hpp"
#include "dusk/tddft.hpp"
#include "core/linalg.hpp"
#include "cosx/cosx.hpp"
#include "dusk/perturbation.hpp"
#include "integrals/jk.hpp"
#include "integrals/jk_builders.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

// printed to stdout (visible in the ctest log also for a passing case)
template <class... A>
void say(const A&... a) {
  std::ostringstream ss;
  (ss << ... << a);
  std::printf("combo PRINT %s\n", ss.str().c_str());
}

// the call must throw std::invalid_argument whose message contains `part`
template <class F>
void refuses(F&& f, const std::string& part) {
  try {
    f();
    FAIL("no exception, expected one with '" << part << "'");
  } catch (const std::invalid_argument& e) {
    const std::string m = e.what();
    CHECK_MESSAGE(m.find(part) != std::string::npos, "message was: " << m);
  }
}

Options ref_opt(const char* method = "hf", JKMethod jk = JKMethod::Direct, Reference ref = Reference::Restricted) {
  Options o = tight();
  o.method = method;
  o.jk = jk;
  o.reference = ref;
  return o;
}

struct Run {
  SCF scf;
  Result r;
  Run(const Molecule& m, const char* basis, const Options& o, bool aux = false) : scf(m, load_basis(m, basis), o) {
    if (aux) scf.set_aux_basis(load_basis(m, "def2-universal-jkfit"));
    r = scf.run();
    REQUIRE(r.converged);
  }
};

}  // namespace

TEST_CASE("mp2: refusals on RI, DFT and ROHF-for-CC references, one per correlation method (R5, R9)") {
  const Molecule mol = water();
  {  // R9: a Kohn-Sham reference
    Run k(mol, "sto-3g", ref_opt("pbe"));
    refuses([&] { mp2(k.scf, k.r); }, "must be Hartree-Fock");
    refuses([&] { cc(k.scf, k.r); }, "must be Hartree-Fock");
    refuses([&] { df_correlation(k.scf, k.r, {}); }, "must be Hartree-Fock");
    refuses([&] { local_correlation(k.scf, k.r); }, "must be Hartree-Fock");
  }
  {  // R5: RI reference
    Run k(mol, "sto-3g", ref_opt("hf", JKMethod::RI), true);
    refuses([&] { mp2(k.scf, k.r); }, "exact integrals");
    refuses([&] { cc(k.scf, k.r); }, "exact integrals");
    refuses([&] { df_correlation(k.scf, k.r, {.ccsd = true}); }, "exact integrals");
    refuses([&] { local_correlation(k.scf, k.r); }, "exact integrals");
  }
  {  // R5: RI through JKMethod::Auto with an auxiliary basis (accepted before 2026-12-20; the relaxed CC density's
     // Z-vector then used exact J/K on RI-JK orbitals)
    Run k(mol, "sto-3g", ref_opt("hf", JKMethod::Auto), true);
    CHECK(k.scf.density_fitted());
    refuses([&] { mp2(k.scf, k.r); }, "exact integrals");
    refuses([&] { cc(k.scf, k.r, {.density = true, .relaxed_density = true}); }, "exact integrals");
    refuses([&] { df_correlation(k.scf, k.r, {.ccsd = true}); }, "exact integrals");
    refuses([&] { local_correlation(k.scf, k.r); }, "exact integrals");
  }
  {  // without an auxiliary basis Auto is exact
    Run k(mol, "sto-3g", ref_opt("hf", JKMethod::Auto));
    CHECK(!k.scf.density_fitted());
  }
}

TEST_CASE("cc: a COSX reference is refused by CC, DF and local correlation (R5)") {
  const Molecule mol = water();
  Options o = ref_opt("hf", JKMethod::COSX);
  Run k(mol, "sto-3g", o);
  refuses([&] { cc(k.scf, k.r); }, "exact integrals");
  refuses([&] { df_correlation(k.scf, k.r, {.ccsd = true}); }, "exact integrals");
  refuses([&] { local_correlation(k.scf, k.r); }, "exact integrals");
}

TEST_CASE("jk: ri_mixed_precision without jk = RI has no effect (exact J/K, same energy bit for bit)") {
  const Molecule mol = water();
  double e[2];
  for (int mixed = 0; mixed < 2; ++mixed) {
    Options o = ref_opt("hf", JKMethod::Direct);
    o.ri_mixed_precision = mixed;
    SCF scf(mol, load_basis(mol, "def2-svp"), o);
    int low = 0;
    scf.set_iteration_callback([&](const IterationInfo& i) { low += i.low_precision; });
    const Result r = scf.run();
    REQUIRE(r.converged);
    CHECK(low == 0);  // no single-precision K iteration either
    e[mixed] = r.energy;
  }
  say("ri_mixed_precision with exact J/K: energy difference ", e[1] - e[0], " Eh");
  CHECK(e[0] == e[1]);
}

TEST_CASE("cc: ROHF reference is refused by CC, closed-shell local correlation and the open-shell local code (R3, R4)") {
  const Molecule m = methyl();
  Run k(m, "sto-3g", ref_opt("hf", JKMethod::Direct, Reference::RestrictedOpen));
  refuses([&] { cc(k.scf, k.r); }, "restricted open-shell");
  LocalCorrelationOptions lo;
  refuses([&] { local_correlation(k.scf, k.r, lo); }, "only restricted closed-shell references");
  lo.open_shell = true;
  refuses([&] { local_correlation(k.scf, k.r, lo); }, "needs an unrestricted");
}

TEST_CASE("response: ROHF reference is refused (R2), and so is a Result of another run") {
  const Molecule m = methyl();
  Run k(m, "sto-3g", ref_opt("hf", JKMethod::Direct, Reference::RestrictedOpen));
  Matrix X(k.r.wfn.nbf, k.r.wfn.nbf);
  const std::vector<Matrix> trial{X};
  refuses([&] { response_products(k.scf, k.r, trial, ResponseSpin::Singlet); }, "RestrictedOpen is not covered");
  // a Result of another SCF object (same molecule, basis and options) is refused too
  Run a(m, "sto-3g", ref_opt("hf", JKMethod::Direct, Reference::Unrestricted));
  Run b(m, "sto-3g", ref_opt("hf", JKMethod::Direct, Reference::Unrestricted));
  const std::vector<Matrix> pair{X, X};
  CHECK_NOTHROW(response_products(b.scf, b.r, pair, ResponseSpin::Unrestricted));
  refuses([&] { response_products(b.scf, a.r, pair, ResponseSpin::Unrestricted); }, "is not the one this SCF object's last run() returned");
}

TEST_CASE("gradient: a projected-out linear dependence is refused (R20)") {
  const Molecule mol = water();
  Options o = tight();
  o.linear_dependence = 0.2;  // far above the smallest overlap eigenvalue of water/def2-SVP: nmo < nbf
  Run k(mol, "def2-svp", o);
  REQUIRE(k.r.wfn.nmo < k.r.wfn.nbf);
  refuses([&] { k.scf.gradient(k.r); }, "linear dependencies were projected out");
}

TEST_CASE("gradient: ri_mixed_precision gives the double-precision gradient (RHF, B3LYP, UHF; RI-JK)") {
  struct Case {
    const char* name;
    bool uhf;
    const char* method;
  };
  double worst = 0;
  for (const Case& c : {Case{"water RHF", false, "hf"}, Case{"water B3LYP", false, "b3lyp"}, Case{"methyl UHF", true, "hf"}}) {
    const Molecule mol = c.uhf ? methyl() : water();
    Matrix g[2];
    double e[2];
    for (int mixed = 0; mixed < 2; ++mixed) {
      Options o = tight(c.uhf);
      o.method = c.method;
      o.jk = JKMethod::RI;
      o.convergence = {1e-10, 2e-9, 2e-8, 1e-9, 1e-8};
      o.ri_mixed_precision = mixed;
      SCF scf(mol, load_basis(mol, "def2-svp"), o);
      scf.set_aux_basis(load_basis(mol, "def2-universal-jkfit"));
      int low = 0;  // single-precision K iterations: without them the comparison would not test the option
      scf.set_iteration_callback([&](const IterationInfo& i) { low += i.low_precision; });
      const Result r = scf.run();
      REQUIRE(r.converged);
      CHECK(mixed ? low > 0 : low == 0);
      e[mixed] = r.energy;
      g[mixed] = scf.gradient(r);
    }
    double d = 0;
    for (std::size_t i = 0; i < g[0].a.size(); ++i) d = std::max(d, std::abs(g[1].a[i] - g[0].a[i]));
    say(c.name, ": mixed - double: energy ", e[1] - e[0], " Eh, gradient ", d, " Eh/bohr");
    worst = std::max(worst, d);
    CHECK(std::abs(e[1] - e[0]) < 1e-9);
    CHECK(d < 1e-8);
  }
  say("largest gradient deviation ", worst);
}

// ------------------------------------------------------------------------------------------------------------------
// References of tools/gen_combo_refs.py (pyscf 2.15.1, geomeTRIC 1.1.1). Tolerances fixed before the comparison (2026-12-19):
// energies 1e-8 Eh (HF/PBE total energies, E_solvent, MP2 and CCSD totals; PBE on DUSK's grid 3 reproduced in pyscf),
// finite-difference Hessians 1e-5 Eh/bohr^2 (the tolerance of test_hessian), minima 1e-6 Eh and 2e-3 bohr in every
// interatomic distance, excitation energies 1e-7 Eh (test_tddft, on the converged grid pair for iodine).
// ------------------------------------------------------------------------------------------------------------------

namespace {

const char* const kAuxName = "def2-universal-jkfit";

std::string ref_path(const std::string& name) { return std::string(DUSK_TEST_DIR) + "/ref/" + name; }

Molecule water_pcm() {  // gen_pcm_refs.py
  return make_mol({{8, {0, 0, 0.117790}}, {1, {0.05, 0.755453, -0.471161}}, {1, {0, -0.80, -0.45}}});
}
Molecule water_start() {  // gen_opt_refs.py / gen_hessian_refs.py start
  return make_mol({{8, {0, 0, 0.12}}, {1, {0.02, 0.80, -0.50}}, {1, {0, -0.78, -0.47}}});
}
Molecule hi_mol() { return make_mol({{53, {0, 0, 0}}, {1, {0.10, 0, 1.609}}}); }
Molecule hi_start() { return make_mol({{53, {0, 0, 0}}, {1, {0, 0, 1.70}}}); }
Molecule hbr_mol() { return make_mol({{35, {0, 0, 0}}, {1, {0, 0, 1.45}}}); }

Solvent water_solvent() {
  Solvent s;
  s.eps = 78.3553;
  s.model = SolventModel::CPCM;
  s.lebedev_points = 302;
  return s;
}

Molecule from_bohr(const std::vector<int>& Z, const std::vector<double>& x) {
  Molecule m;
  for (std::size_t i = 0; i < Z.size(); ++i) m.atoms.push_back({Z[i], {x[3 * i], x[3 * i + 1], x[3 * i + 2]}});
  return m;
}
std::vector<double> flat(const Molecule& m) {
  std::vector<double> x;
  for (const auto& a : m.atoms) x.insert(x.end(), a.position.begin(), a.position.end());
  return x;
}

// SCF for a case id of the generator: the pieces are named in the id (ri, pcm, ecp, x2c, pbe)
SCF make_case(const Molecule& mol, const std::string& id, Options o) {
  const bool x2c = id.find("x2c") != std::string::npos;
  // DFT grid of the generator: water on DUSK's level 3 (reproduced in pyscf), HI and HBr on the converged pair (pyscf
  // (400, 1454) unpruned = DUSK level 5 with 400 radial points). Set here, not by the caller: a caller's grid was overwritten
  if (id.find("pbe") != std::string::npos) {
    o.method = "pbe";
    const bool heavy = std::any_of(mol.atoms.begin(), mol.atoms.end(), [](const auto& a) { return a.Z > 10; });
    o.grid_level = heavy ? 5 : 3, o.grid_radial_points = heavy ? 400 : 0;
  }
  if (id.find("_pcm") != std::string::npos) o.solvent = water_solvent();
  if (id.find("_ri") != std::string::npos) o.jk = JKMethod::RI;
  if (x2c) o.relativity = Relativity::X2C;
  SCF scf(mol, load_basis(mol, x2c ? ref_path("dzp-dkh.gbs") : std::string("def2-svp")), o);
  if (id.find("_ri") != std::string::npos) scf.set_aux_basis(load_basis(mol, kAuxName));
  if (id.find("_ecp") != std::string::npos) scf.set_ecp(load_ecp(mol, "def2-svp"));
  return scf;
}

struct PcmRow {
  const char* id;
  double e, esolv, mp2, ccsd;
};
const PcmRow kPcm[] = {
#include "ref/combo_pcm.inc"
};
struct OptRow {
  const char* id;
  std::vector<int> Z;
  std::vector<double> start, minimum;
  double e_min;
};
const OptRow kOpt[] = {
#include "ref/combo_opt.inc"
};
struct HessRow {
  const char* id;
  std::vector<int> Z;
  std::vector<double> x;
  double e0;
  std::vector<double> H;
};
const HessRow kHess[] = {
#include "ref/combo_hess.inc"
};
struct X2cRow {
  const char* id;
  double e, mp2, ccsd;
  std::vector<double> tda, rpa;
};
const X2cRow kX2c[] = {
#include "ref/combo_x2c.inc"
};
struct TdRow {
  const char* id;
  std::vector<double> tda, rpa;
};
const TdRow kTd[] = {
#include "ref/combo_td.inc"
};

Molecule pcm_molecule(const std::string& id) {
  return id.rfind("water", 0) == 0 ? water_pcm() : id.rfind("hi", 0) == 0 ? hi_mol() : hbr_mol();
}

}  // namespace

TEST_CASE("pcm: C-PCM with RI-JK (HF, PBE), ECP, ECP with RI, X2C; MP2 and CCSD on the solvated reference, against pyscf") {
  double worst = 0;
  for (const PcmRow& c : kPcm) {
    const std::string id = c.id;
    CAPTURE(id);
    const Molecule mol = pcm_molecule(id);
    Options o = tight();
    o.convergence = {1e-11, 1e-9, 1e-9, 1e-10, 1e-9};
    SCF scf = make_case(mol, id, o);
    const Result r = scf.run();
    REQUIRE(r.converged);
    const double de = r.energy - c.e, ds = r.components.at("solvent") - c.esolv;
    double dm = 0, dc = 0;
    if (!std::isnan(c.mp2)) {
      MP2Options mo;
      mo.relaxed = false, mo.density = false;
      dm = mp2(scf, r, mo).e_total - c.mp2;
      CCOptions co;
      co.conv_energy = 1e-12, co.conv_residual = 1e-10;
      dc = cc(scf, r, co).e_ccsd - c.ccsd;
    }
    say(id, ": E - pyscf ", de, ", E_solvent ", ds, ", MP2 ", dm, ", CCSD ", dc);
    worst = std::max({worst, std::abs(de), std::abs(ds), std::abs(dm), std::abs(dc)});
    CHECK(std::abs(de) < 1e-8);
    CHECK(std::abs(ds) < 1e-8);
    CHECK(std::abs(dm) < 1e-8);
    CHECK(std::abs(dc) < 1e-8);
  }
  say("largest deviation from pyscf ", worst, " Eh");
}

TEST_CASE("opt: RI-JK, ECP and C-PCM (HF) reach pyscf + geomeTRIC's minimum") {
  for (const OptRow& c : kOpt) {
    const std::string id = c.id;
    CAPTURE(id);
    Options o = tight();
    SCFFactory make = [&](const Molecule& m) { return make_case(m, id, o); };
    OptOptions oo;
    oo.convergence = OptConvergence::tight();  // the reference minima are geomeTRIC's very tight ones
    const OptResult res = optimize_scf(from_bohr(c.Z, c.start), make, oo);
    const std::vector<double> x = flat(res.molecule);
    double dd = 0;
    const std::size_t n = c.Z.size();
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = i + 1; j < n; ++j) {
        double a = 0, b = 0;
        for (int k = 0; k < 3; ++k)
          a += std::pow(x[3 * i + k] - x[3 * j + k], 2), b += std::pow(c.minimum[3 * i + k] - c.minimum[3 * j + k], 2);
        dd = std::max(dd, std::abs(std::sqrt(a) - std::sqrt(b)));
      }
    // E of DUSK at pyscf's minimum, in pyscf's orientation: the energy function itself at the stationary point
    SCF at_min = make_case(from_bohr(c.Z, c.minimum), id, o);
    const double e_at = at_min.run().energy;
    // The PCM surface (Lebedev points in the lab frame) is not rotation invariant, and geomeTRIC returns the minimum in an
    // orientation of its own: the energy of the same structure differs by ~1e-6 Eh between orientations (the DFT-grid case
    // of test_opt's check_case). HF with RI or ECP has no such dependence.
    const bool oriented = id.find("_pcm") != std::string::npos;
    say(id, ": converged ", res.converged, ", evaluations ", res.evaluations, ", E - pyscf ", res.energy - c.e_min,
        " Eh, E(DUSK at pyscf's minimum) - pyscf ", e_at - c.e_min, ", max distance deviation ", dd, " bohr");
    CHECK(res.converged);
    CHECK(std::abs(e_at - c.e_min) < 1e-8);
    CHECK(std::abs(res.energy - c.e_min) < (oriented ? 1e-5 : 1e-6));
    CHECK(res.energy - c.e_min > -1e-8 - (oriented ? 1e-5 : 0.0));
    CHECK(dd < 2e-3);
  }
}

TEST_CASE("hessian: finite-difference Hessians with RI-JK, ECP and C-PCM (HF) against pyscf's analytic Hessians") {
  for (const HessRow& c : kHess) {
    const std::string id = c.id;
    CAPTURE(id);
    Options o = tight();
    o.convergence = {1e-12, 1e-9, 1e-8, 1e-10, 1e-9};  // as test_hessian's very_tight()
    SCFFactory make = [&](const Molecule& m) { return make_case(m, id, o); };
    const HessianResult h = hessian_fd_scf(from_bohr(c.Z, c.x), make);
    double dmax = 0;
    for (std::size_t i = 0; i < h.hessian.rows; ++i)
      for (std::size_t j = 0; j < h.hessian.cols; ++j) dmax = std::max(dmax, std::abs(h.hessian(i, j) - c.H[i * h.hessian.cols + j]));
    say(id, ": max |H - H_pyscf| ", dmax, ", E - pyscf ", h.energy - c.e0, ", asymmetry ", h.asymmetry);
    CHECK(std::abs(h.energy - c.e0) < 1e-8);
    CHECK(dmax < 1e-5);
  }
}

TEST_CASE("tddft: ECP (HI) TDA and RPA, HF and PBE, against pyscf") {
  for (const TdRow& c : kTd) {
    const std::string id = c.id;
    CAPTURE(id);
    const Molecule mol = hi_mol();
    Options o = tight();
    o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
    SCF scf = make_case(mol, id, o);
    const Result r = scf.run();
    REQUIRE(r.converged);
    for (int kind = 0; kind < 2; ++kind) {
      TDOptions t;
      t.nroots = 4;
      t.kind = kind ? TDKind::RPA : TDKind::TDA;
      t.residual = 1e-8;
      const TDResult res = tddft(scf, r, t);
      REQUIRE(res.states.size() == 4);
      const std::vector<double>& ref = kind ? c.rpa : c.tda;
      double dw = 0;
      for (std::size_t k = 0; k < 4; ++k) dw = std::max(dw, std::abs(res.states[k].energy - ref[k]));
      say(id, kind ? " RPA" : " TDA", ": max |dw| ", dw, " Eh");
      CHECK(dw < 1e-7);
    }
  }
}

// ------------------------------------------------------------------------------------------------------------------
// Refusals of the optimiser and the Hessian, and the second-order solver with the features that had no test
// ------------------------------------------------------------------------------------------------------------------
TEST_CASE("opt: COSX, ROHF, double hybrid and a host J/K builder are refused by optimize and hessian_fd (R1, R6, R11, R16)") {
  struct Case {
    const char* name;
    bool open;
    std::function<void(Options&)> set;
    bool hook;
    const char* message;
  };
  const std::vector<Case> cases = {
      {"COSX", false, [](Options& o) { o.jk = JKMethod::COSX; }, false, "COSX"},
      {"ROHF", true, [](Options& o) { o.reference = Reference::RestrictedOpen; }, false, "ROHF"},
      {"double hybrid", false, [](Options& o) { o.method = "b2plyp"; }, false, "double hybrid"},
      {"host J/K builder", false, [](Options& o) { o.jk = JKMethod::Direct; }, true, "set_jk_builder"},
  };
  for (const Case& c : cases) {
    CAPTURE(std::string(c.name));
    const Molecule mol = c.open ? methyl() : water();
    SCFFactory make = [&](const Molecule& m) {
      Options o = tight(c.open);
      c.set(o);
      const auto basis = std::make_shared<bite::Basis>(load_basis(m, "sto-3g"));  // the builder refers to it
      std::shared_ptr<JKBuilder> jk = c.hook ? make_jk(*basis, nullptr, o) : nullptr;
      SCF scf(m, *basis, o);
      if (c.hook)
        scf.set_jk_builder([jk, basis](const Matrix* D, int nd, Matrix* J, Matrix* K) {
          std::vector<Matrix> d(D, D + nd), j, k;
          jk->build(d, &j, K ? &k : nullptr);
          for (int s = 0; s < nd; ++s) {
            J[s] = j[s];
            if (K) K[s] = k[s];
          }
        });
      return scf;
    };
    refuses([&] { optimize_scf(mol, make); }, c.message);
    refuses([&] { hessian_fd_scf(mol, make); }, c.message);
  }
}

TEST_CASE("solver: second order and the stability analysis reach the DIIS energy with X2C, ECP, VV10, laplacian meta-GGA and a double hybrid") {
  struct Case {
    const char* name;
    Molecule mol;
    const char* basis;  // "x2c": tests/ref/dzp-dkh.gbs
    const char* method;
    bool ecp, x2c;
  };
  const Molecule hi = make_mol({{53, {0, 0, 0}}, {1, {0.10, 0, 1.609}}});
  const Molecule hbr = make_mol({{35, {0, 0, 0}}, {1, {0, 0, 1.45}}});
  const std::vector<Case> cases = {
      {"X2C HBr HF", hbr, "x2c", "hf", false, true},
      {"X2C HBr PBE", hbr, "x2c", "pbe", false, true},
      {"ECP HI HF", hi, "def2-svp", "hf", true, false},
      {"ECP HI PBE", hi, "def2-svp", "pbe", true, false},
      {"VV10 water wB97X-V", water(), "def2-svp", "wb97x-v", false, false},
      {"laplacian water SCAN-L", water(), "def2-svp", "scan-l", false, false},
      {"double hybrid water B2PLYP", water(), "def2-svp", "b2plyp", false, false},
  };
  for (const Case& c : cases) {
    CAPTURE(std::string(c.name));
    double e[2];
    for (int so = 0; so < 2; ++so) {
      Options o = tight();
      o.method = c.method;
      o.grid_level = 3;
      o.second_order = so ? SecondOrder::On : SecondOrder::Off;
      o.stability_check = so;
      if (c.x2c) o.relativity = Relativity::X2C;
      const std::string b = std::string(c.basis) == "x2c" ? ref_path("dzp-dkh.gbs") : std::string(c.basis);
      SCF scf(c.mol, load_basis(c.mol, b), o);
      if (c.ecp) scf.set_ecp(load_ecp(c.mol, "def2-svp"));
      const Result r = scf.run();
      REQUIRE(r.converged);
      e[so] = r.energy;
    }
    say(c.name, ": second order + stability - DIIS = ", e[1] - e[0], " Eh");
    CHECK(std::abs(e[1] - e[0]) < 1e-8);
  }
}

TEST_CASE("x2c: MP2, CCSD and TDA/RPA on the sfX2C-1e reference (HBr, DZP-DKH) against pyscf") {
  for (const X2cRow& c : kX2c) {
    const Molecule mol = hbr_mol();
    Options o = tight();
    o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
    o.relativity = Relativity::X2C;
    SCF scf(mol, load_basis(mol, ref_path("dzp-dkh.gbs")), o);
    const Result r = scf.run();
    REQUIRE(r.converged);
    MP2Options mo;
    mo.relaxed = false, mo.density = false;
    const double dm = mp2(scf, r, mo).e_total - c.mp2;
    CCOptions co;
    co.conv_energy = 1e-12, co.conv_residual = 1e-10;
    const double dc = cc(scf, r, co).e_ccsd - c.ccsd;
    double dw[2] = {0, 0};
    for (int kind = 0; kind < 2; ++kind) {
      TDOptions t;
      t.nroots = 4;
      t.kind = kind ? TDKind::RPA : TDKind::TDA;
      t.residual = 1e-8;
      const TDResult res = tddft(scf, r, t);
      REQUIRE(res.states.size() == 4);
      for (std::size_t k = 0; k < 4; ++k) dw[kind] = std::max(dw[kind], std::abs(res.states[k].energy - (kind ? c.rpa : c.tda)[k]));
    }
    say("HBr X2C: E - pyscf ", r.energy - c.e, ", MP2 ", dm, ", CCSD ", dc, ", TDA ", dw[0], ", RPA ", dw[1]);
    CHECK(std::abs(r.energy - c.e) < 1e-8);
    CHECK(std::abs(dm) < 1e-8);
    CHECK(std::abs(dc) < 1e-8);
    CHECK(dw[0] < 1e-7);
    CHECK(dw[1] < 1e-7);
  }
}

// ------------------------------------------------------------------------------------------------------------------
// U7 (2026-12-19): the cells T1 left untested. References of tools/gen_combo_refs.py vv|x2cx|cosx. DFT cases run on DUSK's grids
// reproduced in pyscf including the weight cut-off (water: grid level 3, VV10 level 1). Tolerances fixed before the comparison:
// energies 1e-8 Eh, Hessians 1e-5 Eh/bohr^2 (as T1), minima as O5.
// ------------------------------------------------------------------------------------------------------------------

namespace {

struct ERow {
  const char* id;
  double e, x;  // x: E_solvent (pcm rows) or the scaled MP2 term (double hybrid)
};
const ERow kU7E[] = {
#include "ref/combo_u7_e.inc"
};
const ERow& u7e(const std::string& id) {
  for (const ERow& r : kU7E)
    if (id == r.id) return r;
  FAIL("no U7 reference " << id);
  return kU7E[0];
}
const HessRow kU7Hess[] = {
#include "ref/combo_u7_hess.inc"
};
const OptRow kU7Opt[] = {
#include "ref/combo_u7_opt.inc"
};

struct PointSet {
  std::vector<double> xyz, w;
};
// x y z w in bohr (tools/gen_combo_refs.py cosx writes combo_cosx_hbr_grid.txt; cosx_water_grid.txt is gen_cosx_refs.py's)
PointSet read_points(const std::string& file) {
  std::ifstream in(ref_path(file));
  REQUIRE(in.good());
  PointSet g;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream s(line);
    double x, y, z, w;
    s >> x >> y >> z >> w;
    REQUIRE(!s.fail());
    g.xyz.insert(g.xyz.end(), {x, y, z});
    g.w.push_back(w);
  }
  return g;
}

// COSX K on pyscf's sgX points (overlap fit as in Options), exact J, as a host J/K builder: the grid is pyscf's, so the energy is comparable
JKCallback cosx_hook(const bite::Basis& basis, const Options& o, const PointSet& g) {
  Options e = o;
  e.jk = JKMethod::Direct;
  auto jk = std::make_shared<CosxBuilder>(basis, g.xyz, g.w, o, 0.0, make_jk(basis, nullptr, e));
  return [jk](const Matrix* D, int nd, Matrix* J, Matrix* K) {
    std::vector<Matrix> d(D, D + nd), j, k;
    jk->build(d, &j, K ? &k : nullptr);
    for (int s = 0; s < nd; ++s) {
      J[s] = j[s];
      if (K) K[s] = k[s];
    }
  };
}

double max_dist_dev(const std::vector<double>& x, const std::vector<double>& y, std::size_t n) {
  double dd = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) {
      double a = 0, b = 0;
      for (int k = 0; k < 3; ++k) a += std::pow(x[3 * i + k] - x[3 * j + k], 2), b += std::pow(y[3 * i + k] - y[3 * j + k], 2);
      dd = std::max(dd, std::abs(std::sqrt(a) - std::sqrt(b)));
    }
  return dd;
}

double max_abs_diff(const Matrix& A, const Matrix& B) {
  double m = 0;
  for (std::size_t i = 0; i < A.a.size(); ++i) m = std::max(m, std::abs(A.a[i] - B.a[i]));
  return m;
}

Options vv_options() {
  Options o = tight();
  o.convergence = {1e-12, 1e-9, 1e-8, 1e-10, 1e-9};
  o.method = "wb97x-v";
  o.grid_level = 3;  // VV10 grid: nl_grid_default(3) = level 1
  return o;
}

}  // namespace

TEST_CASE("hessian: finite-difference Hessian with VV10 (wB97X-V water) against central differences of pyscf's analytic nlc gradients") {
  const HessRow& c = kU7Hess[0];
  Options o = vv_options();
  SCFFactory make = [&](const Molecule& m) { return SCF(m, load_basis(m, "def2-svp"), o); };
  const HessianResult h = hessian_fd_scf(from_bohr(c.Z, c.x), make);
  double dmax = 0;
  for (std::size_t i = 0; i < h.hessian.rows; ++i)
    for (std::size_t j = 0; j < h.hessian.cols; ++j) dmax = std::max(dmax, std::abs(h.hessian(i, j) - c.H[i * h.hessian.cols + j]));
  say(c.id, ": max |H - H_pyscf| ", dmax, ", E - pyscf ", h.energy - c.e0, ", asymmetry ", h.asymmetry);
  CHECK(std::abs(h.energy - c.e0) < 1e-8);
  CHECK(dmax < 1e-5);
}

TEST_CASE("opt: VV10 (wB97X-V water) reaches pyscf + geomeTRIC's minimum on the same grids") {
  const OptRow& c = kU7Opt[0];
  Options o = vv_options();
  SCFFactory make = [&](const Molecule& m) { return SCF(m, load_basis(m, "def2-svp"), o); };
  OptOptions oo;
  oo.convergence = OptConvergence::tight();
  const OptResult res = optimize_scf(from_bohr(c.Z, c.start), make, oo);
  const double dd = max_dist_dev(flat(res.molecule), c.minimum, c.Z.size());
  const double e_at = make(from_bohr(c.Z, c.minimum)).run().energy;
  say(c.id, ": converged ", res.converged, ", evaluations ", res.evaluations, ", E - pyscf ", res.energy - c.e_min,
      " Eh, E(DUSK at pyscf's minimum) - pyscf ", e_at - c.e_min, ", max distance deviation ", dd, " bohr");
  CHECK(res.converged);
  CHECK(std::abs(e_at - c.e_min) < 1e-8);
  // DFT grids are not rotation invariant and geomeTRIC returns its own orientation: test_opt's check_case allows 1e-5
  CHECK(std::abs(res.energy - c.e_min) < 1e-6);  // measured 9e-12: the grids are matched, the orientation effect is not seen here
  CHECK(dd < 2e-3);
}

TEST_CASE("pcm: C-PCM with VV10 (wB97X-V water) against pyscf") {
  const ERow& c = u7e("water_wb97xv_pcm");
  const Molecule mol = water_pcm();
  Options o = vv_options();
  o.solvent = water_solvent();
  Run k(mol, "def2-svp", o);
  const double de = k.r.energy - c.e, ds = k.r.components.at("solvent") - c.x;
  say("water wB97X-V C-PCM: E - pyscf ", de, ", E_solvent ", ds);
  CHECK(std::abs(c.x) > 1e-3);  // the solvent term is there
  CHECK(std::abs(de) < 1e-8);
  CHECK(std::abs(ds) < 1e-8);
}

TEST_CASE("x2c: RI-JK, wB97X-V and an electric field on the sfX2C-1e reference (HBr, DZP-DKH) against pyscf") {
  const Molecule mol = hbr_mol();
  const bite::Basis basis = load_basis(mol, ref_path("dzp-dkh.gbs"));
  for (const char* kind : {"ri", "field", "wb97xv"}) {
    const std::string id = std::string("hbr_x2c_") + kind;
    CAPTURE(id);
    Options o = tight();
    o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
    o.relativity = Relativity::X2C;
    if (std::string(kind) == "ri") o.jk = JKMethod::RI;
    if (std::string(kind) == "wb97xv") o.method = "wb97x-v", o.grid_level = 3;
    SCF scf(mol, basis, o);
    if (std::string(kind) == "ri") scf.set_aux_basis(load_basis(mol, kAuxName));
    if (std::string(kind) == "field") scf.add_perturbation(electric_field(scf, {1.0, 0.0, 2.0}), 0.01);
    const Result r = scf.run();
    REQUIRE(r.converged);
    // the same run without X2C is far away: the combination is in effect
    Options nr = o;
    nr.relativity = Relativity::None;
    SCF scf0(mol, basis, nr);
    if (std::string(kind) == "ri") scf0.set_aux_basis(load_basis(mol, kAuxName));
    if (std::string(kind) == "field") scf0.add_perturbation(electric_field(scf0, {1.0, 0.0, 2.0}), 0.01);
    const double rel = r.energy - scf0.run().energy;
    const double de = r.energy - u7e(id).e;
    say(id, ": E - pyscf ", de, ", relativistic shift ", rel);
    CHECK(std::abs(rel) > 1.0);
    CHECK(std::abs(de) < 1e-8);
  }
}

TEST_CASE("pcm: C-PCM with COSX (water HF): sgX grid against pyscf sgx + PCM; the jk = COSX route keeps the solvation") {
  const Molecule mol = water();
  const bite::Basis basis = load_basis(mol, "def2-svp");
  const ERow& c = u7e("water_hf_pcm_cosx");
  Options o = tight();
  o.convergence = {1e-11, 1e-9, 1e-9, 1e-10, 1e-9};
  o.solvent = water_solvent();
  {  // pyscf's grid: energy comparable to 1e-8
    SCF scf(mol, basis, o);
    scf.set_jk_builder(cosx_hook(basis, o, read_points("cosx_water_grid.txt")));
    const Result r = scf.run();
    REQUIRE(r.converged);
    const double de = r.energy - c.e, ds = r.components.at("solvent") - c.x;
    say("water HF C-PCM with COSX on pyscf's grid: E - pyscf ", de, ", E_solvent ", ds);
    CHECK(std::abs(c.x) > 1e-3);
    CHECK(std::abs(de) < 1e-8);
    CHECK(std::abs(ds) < 1e-8);
  }
  {  // DUSK's own COSX route (its grid): COSX with PCM against exact K with PCM and the two without PCM
    double e[2][2], es[2];  // [exact, cosx][pcm, vacuum]
    for (int cosx = 0; cosx < 2; ++cosx)
      for (int pcm = 0; pcm < 2; ++pcm) {
        Options p = o;
        p.jk = cosx ? JKMethod::COSX : JKMethod::Direct;
        p.cosx_grid_level = 3;
        if (!pcm) p.solvent = Solvent{};
        Run k(mol, "def2-svp", p);
        e[cosx][pcm] = k.r.energy;
        if (pcm) es[cosx] = k.r.components.at("solvent");
      }
    const double dsolv = (e[1][0] - e[1][1]) - (e[0][0] - e[0][1]);
    say("jk = COSX level 3: E_solvent ", es[1], " (exact K ", es[0], "), total solvation shift minus the exact-K one ", dsolv);
    CHECK(es[1] < -1e-3);
    CHECK(std::abs(es[1] - es[0]) < 2e-5);
    CHECK(std::abs(dsolv) < 2e-5);
  }
}

TEST_CASE("x2c: COSX (HBr HF, DZP-DKH): sgX grid against pyscf sfx2c1e + sgx; the jk = COSX route keeps the relativistic shift") {
  const Molecule mol = hbr_mol();
  const bite::Basis basis = load_basis(mol, ref_path("dzp-dkh.gbs"));
  Options o = tight();
  o.convergence = {1e-11, 1e-9, 1e-9, 1e-10, 1e-9};
  o.relativity = Relativity::X2C;
  {
    SCF scf(mol, basis, o);
    scf.set_jk_builder(cosx_hook(basis, o, read_points("combo_cosx_hbr_grid.txt")));
    const Result r = scf.run();
    REQUIRE(r.converged);
    const double de = r.energy - u7e("hbr_x2c_hf_cosx").e;
    say("HBr X2C HF with COSX on pyscf's grid: E - pyscf ", de);
    CHECK(std::abs(de) < 1e-8);
  }
  {
    double e[2][2];  // [cosx][x2c]
    for (int cosx = 0; cosx < 2; ++cosx)
      for (int x2c = 0; x2c < 2; ++x2c) {
        Options p = o;
        p.jk = cosx ? JKMethod::COSX : JKMethod::Direct;
        p.cosx_grid_level = 3;
        p.relativity = x2c ? Relativity::X2C : Relativity::None;
        SCF scf(mol, basis, p);
        const Result r = scf.run();
        REQUIRE(r.converged);
        e[cosx][x2c] = r.energy;
      }
    const double shift_c = e[1][1] - e[1][0], shift_x = e[0][1] - e[0][0];
    say("jk = COSX level 3: relativistic shift ", shift_c, " (exact K ", shift_x, "), COSX - exact K with X2C ", e[1][1] - e[0][1]);
    CHECK(std::abs(shift_x) > 1.0);
    CHECK(std::abs(shift_c - shift_x) < 2e-4);
    CHECK(std::abs(e[1][1] - e[0][1]) < 2e-3);
  }
}

TEST_CASE("dh: B2PLYP with COSX exchange in the SCF part: sgX grid against pyscf (SCF + 0.27 MP2 on its orbitals); the jk = COSX route is supported") {
  const Molecule mol = water();
  const bite::Basis basis = load_basis(mol, "def2-svp");
  const ERow& c = u7e("water_b2plyp_cosx");
  Options o = tight();
  o.convergence = {1e-11, 1e-9, 1e-9, 1e-10, 1e-9};
  o.method = "b2plyp";
  o.grid_level = 3;
  {
    SCF scf(mol, basis, o);
    scf.set_jk_builder(cosx_hook(basis, o, read_points("cosx_water_grid.txt")));
    const Result r = scf.run();
    REQUIRE(r.converged);
    const DoubleHybridResult x = double_hybrid(scf, r);
    say("water B2PLYP, COSX on pyscf's grid: E_scf - pyscf ", r.energy - c.e, ", 0.27 MP2 ", x.e_pt2 - c.x);
    CHECK(std::abs(r.energy - c.e) < 1e-8);
    CHECK(std::abs(x.e_pt2 - c.x) < 1e-8);
  }
  {  // jk = COSX: mp2.cpp's exemption for double hybrids lets the MP2 part run on the COSX orbitals
    double e_scf[2], pt2[2];
    for (int cosx = 0; cosx < 2; ++cosx) {
      Options p = o;
      p.jk = cosx ? JKMethod::COSX : JKMethod::Direct;
      p.cosx_grid_level = 1;  // coarse: the COSX orbitals differ visibly from the exact-K ones
      Run k(mol, "def2-svp", p);
      const DoubleHybridResult x = double_hybrid(k.scf, k.r);
      e_scf[cosx] = x.e_scf;
      pt2[cosx] = x.e_pt2;
      CHECK(x.e_total == doctest::Approx(x.e_scf + x.e_pt2).epsilon(1e-14));
    }
    say("jk = COSX level 1: E_scf - exact K ", e_scf[1] - e_scf[0], ", E_pt2 - exact K ", pt2[1] - pt2[0]);
    CHECK(std::abs(e_scf[1] - e_scf[0]) < 5e-4);
    CHECK(std::abs(e_scf[1] - e_scf[0]) > 1e-9);  // the COSX exchange is in effect
    CHECK(std::abs(pt2[1] - pt2[0]) < 5e-5);
    CHECK(std::abs(pt2[1] - pt2[0]) > 1e-10);  // the MP2 part runs on the COSX orbitals
  }
}

TEST_CASE("opt: ri_mixed_precision ends at the double-precision minimum, and its finite-difference Hessian equals the double one (water RHF, RI-JK)") {
  struct Out {
    OptResult opt;
    HessianResult hess;
    int low = 0;
  } out[2];
  for (int mixed = 0; mixed < 2; ++mixed) {
    int* low = &out[mixed].low;
    Options o = tight();
    o.jk = JKMethod::RI;
    o.convergence = {1e-12, 1e-9, 1e-8, 1e-10, 1e-9};
    o.ri_mixed_precision = mixed;
    SCFFactory make = [&](const Molecule& m) {
      SCF scf(m, load_basis(m, "def2-svp"), o);
      scf.set_aux_basis(load_basis(m, kAuxName));
      scf.set_iteration_callback([low](const IterationInfo& i) { *low += i.low_precision; });
      return scf;
    };
    OptOptions oo;
    oo.convergence = OptConvergence::tight();
    out[mixed].opt = optimize_scf(water_start(), make, oo);
    REQUIRE(out[mixed].opt.converged);
    out[mixed].hess = hessian_fd_scf(water_start(), make);
  }
  CHECK(out[0].low == 0);
  CHECK(out[1].low > 0);  // single-precision K iterations ran: the option took effect in opt and hessian
  const double de = out[1].opt.energy - out[0].opt.energy;
  const double dd = max_dist_dev(flat(out[1].opt.molecule), flat(out[0].opt.molecule), 3);
  const double dh = max_abs_diff(out[1].hess.hessian, out[0].hess.hessian);
  say("ri_mixed_precision: opt E mixed - double ", de, " Eh, distances ", dd, " bohr; Hessian ", dh, " Eh/bohr^2; low-precision iterations ", out[1].low);
  CHECK(std::abs(de) < 1e-8);
  CHECK(dd < 1e-4);
  CHECK(dh < 1e-5);
}

TEST_CASE("hessian: finite-difference Hessian in a uniform electric field (library) equals second differences of the energy (water HF)") {
  const std::vector<int> Z = {8, 1, 1};
  const std::vector<double> x0 = flat(water_start());
  auto energy_at = [&](const std::vector<double>& x, double strength) {
    Options o = tight();
    o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
    const Molecule m = from_bohr(Z, x);
    SCF scf(m, load_basis(m, "def2-svp"), o);
    if (strength != 0) scf.add_perturbation(electric_field(scf, {1.0, 0.0, 2.0}), strength);
    const Result r = scf.run();
    REQUIRE(r.converged);
    return r.energy;
  };
  const double F = 0.01;
  Options oh = tight();
  oh.convergence = {1e-12, 1e-9, 1e-8, 1e-10, 1e-9};
  HessianResult hf[2];
  for (int fld = 0; fld < 2; ++fld) {
    SCFFactory make = [&](const Molecule& m) {
      SCF scf(m, load_basis(m, "def2-svp"), oh);
      if (fld) scf.add_perturbation(electric_field(scf, {1.0, 0.0, 2.0}), F);
      return scf;
    };
    hf[fld] = hessian_fd_scf(from_bohr(Z, x0), make);
  }
  // second differences of the field energy, Richardson over h = 0.02 and 0.01 bohr
  const std::size_t n = x0.size();
  auto second = [&](double h) {
    Matrix H(n, n);
    const double e0 = energy_at(x0, F);
    for (std::size_t i = 0; i < n; ++i) {
      auto at = [&](std::size_t a, double da, std::size_t b, double db) {
        std::vector<double> x = x0;
        x[a] += da;
        x[b] += db;
        return energy_at(x, F);
      };
      H(i, i) = (at(i, h, i, 0) - 2 * e0 + at(i, -h, i, 0)) / (h * h);
      for (std::size_t j = i + 1; j < n; ++j)
        H(i, j) = H(j, i) = (at(i, h, j, h) - at(i, h, j, -h) - at(i, -h, j, h) + at(i, -h, j, -h)) / (4 * h * h);
    }
    return H;
  };
  const Matrix A = second(0.02), B = second(0.01);
  Matrix R(n, n);
  for (std::size_t i = 0; i < R.a.size(); ++i) R.a[i] = (4 * B.a[i] - A.a[i]) / 3;
  const double dev = max_abs_diff(hf[1].hessian, R), field_effect = max_abs_diff(hf[1].hessian, hf[0].hessian);
  say("water HF in a field of ", F, " au: |H_FD(gradient) - H(energy second differences)| ", dev, ", effect of the field on H ", field_effect);
  CHECK(field_effect > 1e-4);  // the field is in the Hessian run
  CHECK(dev < 1e-5);
}

TEST_CASE("tddft: z_vector polarisability with laplacian meta-GGAs (SCAN-L, r2SCAN-L water) against the finite field") {
  const Molecule mol = water();
  const bite::Basis basis = load_basis(mol, "def2-svp");
  const auto m = bite::multipole(basis, {0, 0, 0}, 1);
  const std::size_t nb = basis.nbf();
  Matrix Z(nb, nb);
  std::copy(m.begin() + 2 * nb * nb, m.begin() + 3 * nb * nb, Z.a.begin());
  for (const char* method : {"scan-l", "r2scan-l"}) {
    CAPTURE(std::string(method));
    Options o = tight();
    o.convergence = {1e-12, 1e-9, 1e-8, 1e-10, 1e-9};
    o.method = method;
    o.grid_level = 3;
    SCF scf(mol, basis, o);
    const std::size_t p = scf.add_perturbation(electric_field(scf, {0, 0, 1}), 0.0);
    auto zz = [&](double f) {
      scf.set_strength(p, f);
      const Result r = scf.run();
      REQUIRE(r.converged);
      return la::dot(r.wfn.total_density(), Z);
    };
    auto central = [&](double h) { return (zz(h) - zz(-h)) / (2 * h); };
    const double d1 = central(1e-3), d2 = central(5e-4), fd = (4 * d2 - d1) / 3;
    scf.set_strength(p, 0.0);
    const Result r = scf.run();
    REQUIRE(r.converged);
    const Wavefunction& w = r.wfn;
    const std::size_t no = w.nalpha, nv = w.nmo - no;
    const Matrix G = la::gemm(la::gemm(w.C[0], true, Z, false), false, w.C[0], false);
    Matrix b(no, nv);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t a = 0; a < nv; ++a) b(i, a) = -G(i, no + a);
    const std::vector<Matrix> x = z_vector(scf, r, std::vector<Matrix>{b}, ResponseSpin::Singlet);
    const double an = -4 * la::dot(x[0], b);
    say(method, ": d<z>/dF Z-vector ", an, ", finite field ", fd, ", diff ", std::abs(an - fd), " au");
    CHECK(std::abs(an) > 1.0);
    CHECK(std::abs(an - fd) < 1e-5);  // test_tddft's kPolarTol
  }
}

// ------------------------------------------------------------------------------------------------------------------
// V4 (2026-12-19): TDDFT with a field and point charges, ri_mixed_precision and TDDFT, post-HF on a reference made with a host
// J/K builder, COSX with VV10. References: tools/gen_combo_refs.py tdf -> tests/ref/combo_v4_td.inc (water, def2-SVP, DUSK's
// grid 3 with the weight cut-off in pyscf). Tolerances written before the comparison: excitation energies 1e-7 Eh (as T1),
// mixed precision against double 1e-7 Eh, post-HF with an exact host builder 1e-9 Eh, COSX/VV10 consistency 5e-8 Eh.
// ------------------------------------------------------------------------------------------------------------------

namespace {

const TdRow kV4Td[] = {
#include "ref/combo_v4_td.inc"
};

// exact J/K of DUSK's own builder as a host builder; `kscale` != 1 turns it into a different Hamiltonian (the in-effect check)
JKCallback exact_hook(const bite::Basis& basis, const Options& o, double kscale, int* calls) {
  Options e = o;
  e.jk = JKMethod::Direct;
  auto jk = std::shared_ptr<JKBuilder>(make_jk(basis, nullptr, e));
  return [jk, kscale, calls](const Matrix* D, int nd, Matrix* J, Matrix* K) {
    std::vector<Matrix> d(D, D + nd), j, k;
    jk->build(d, &j, K ? &k : nullptr);
    if (calls) ++*calls;
    for (int s = 0; s < nd; ++s) {
      J[s] = j[s];
      if (K) {
        K[s] = k[s];
        for (double& x : K[s].a) x *= kscale;
      }
    }
  };
}

}  // namespace

TEST_CASE("tddft: field and point charges (water HF and PBE, TDA and RPA) against pyscf with the perturbation in hcore") {
  const Molecule mol = make_mol({{8, {0, 0, 0.117790}}, {1, {0.05, 0.755453, -0.471161}}, {1, {0, -0.80, -0.45}}});
  const bite::Basis basis = load_basis(mol, "def2-svp");
  double worst = 0;
  for (const TdRow& c : kV4Td) {
    const std::string id = c.id;
    CAPTURE(id);
    const bool field = id.find("field") != std::string::npos, pc = id.find("_pc") != std::string::npos;
    Options o = tight();
    o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
    if (id.find("pbe") != std::string::npos) o.method = "pbe", o.grid_level = 3;
    for (int perturbed = 1; perturbed >= 0; --perturbed) {
      SCF scf(mol, basis, o);
      if (perturbed && field) scf.add_perturbation(electric_field(scf, {1.0, 0.0, 2.0}), 0.01);
      if (perturbed && pc) scf.add_perturbation(point_charges(scf, {{0.5, {0, 0, 5.0}}, {-0.3, {2.0, -1.0, -4.0}}}), 1.0);
      const Result r = scf.run();
      REQUIRE(r.converged);
      for (int kind = 0; kind < 2; ++kind) {
        TDOptions t;
        t.nroots = 4;
        t.kind = kind ? TDKind::RPA : TDKind::TDA;
        t.residual = 1e-8;
        const TDResult res = tddft(scf, r, t);
        REQUIRE(res.states.size() == 4);
        const std::vector<double>& ref = kind ? c.rpa : c.tda;
        double dw = 0;
        for (std::size_t k = 0; k < 4; ++k) dw = std::max(dw, std::abs(res.states[k].energy - ref[k]));
        if (perturbed) {
          say(id, kind ? " RPA" : " TDA", ": max |dw - pyscf| ", dw, " Eh");
          worst = std::max(worst, dw);
          CHECK(dw < 1e-7);
        } else {
          // the same run without the perturbation is far from pyscf's: the perturbation is in effect in the response
          say(id, kind ? " RPA" : " TDA", " without the perturbation: max |dw - pyscf| ", dw, " Eh");
          CHECK(dw > 1e-4);
        }
      }
    }
  }
  say("largest TDDFT deviation from pyscf ", worst, " Eh");
}

TEST_CASE("tddft: ri_mixed_precision gives the double-precision excitation energies (water RI-JK HF and B3LYP, TDA and RPA)") {
  const Molecule mol = water();
  double worst = 0;
  for (const char* method : {"hf", "b3lyp"}) {
    double w[2][2][4];  // [mixed][kind][root]
    for (int mixed = 0; mixed < 2; ++mixed) {
      Options o = tight();
      o.method = method;
      o.jk = JKMethod::RI;
      o.ri_mixed_precision = mixed;
      o.convergence = {1e-12, 1e-9, 1e-9, 1e-10, 1e-9};
      SCF scf(mol, load_basis(mol, "def2-svp"), o);
      scf.set_aux_basis(load_basis(mol, kAuxName));
      int low = 0;
      scf.set_iteration_callback([&](const IterationInfo& i) { low += i.low_precision; });
      const Result r = scf.run();
      REQUIRE(r.converged);
      CHECK(mixed ? low > 0 : low == 0);  // the option took effect in the SCF
      for (int kind = 0; kind < 2; ++kind) {
        TDOptions t;
        t.nroots = 4;
        t.kind = kind ? TDKind::RPA : TDKind::TDA;
        t.residual = 1e-8;
        const TDResult res = tddft(scf, r, t);
        REQUIRE(res.states.size() == 4);
        for (int k = 0; k < 4; ++k) w[mixed][kind][k] = res.states[k].energy;
      }
    }
    double d = 0;
    for (int kind = 0; kind < 2; ++kind)
      for (int k = 0; k < 4; ++k) d = std::max(d, std::abs(w[1][kind][k] - w[0][kind][k]));
    say(method, ": mixed - double excitation energies ", d, " Eh");
    worst = std::max(worst, d);
    CHECK(d < 1e-7);
  }
  say("largest deviation ", worst, " Eh");
}

TEST_CASE("mp2: MP2 and CCSD on a reference made with set_jk_builder equal the run without it; a different host Hamiltonian changes them") {
  const Molecule mol = water();
  const bite::Basis basis = load_basis(mol, "def2-svp");
  Options o = ref_opt("hf");
  o.convergence = {1e-12, 1e-9, 1e-9, 1e-10, 1e-9};
  MP2Options mo;
  mo.relaxed = false, mo.density = false;
  CCOptions co;
  co.conv_energy = 1e-12, co.conv_residual = 1e-10;
  auto correlate = [&](double kscale, bool hooked, int* calls, double* e_scf) {
    SCF scf(mol, basis, o);
    if (hooked) scf.set_jk_builder(exact_hook(basis, o, kscale, calls));
    const Result r = scf.run();
    REQUIRE(r.converged);
    *e_scf = r.energy;
    return std::array<double, 2>{mp2(scf, r, mo).e_total, cc(scf, r, co).e_ccsd};
  };
  int calls = 0, calls_scaled = 0;
  double e0, e1, e2;
  const auto plain = correlate(1.0, false, nullptr, &e0);
  const auto hooked = correlate(1.0, true, &calls, &e1);
  const auto scaled = correlate(0.9, true, &calls_scaled, &e2);
  say("exact host builder: E_scf ", e1 - e0, ", MP2 ", hooked[0] - plain[0], ", CCSD ", hooked[1] - plain[1],
      " Eh; K x 0.9: E_scf ", e2 - e0, ", MP2 ", scaled[0] - plain[0], ", CCSD ", scaled[1] - plain[1], " Eh");
  CHECK(calls > 0);  // the host builder was used
  CHECK(calls_scaled > 0);
  CHECK(std::abs(e1 - e0) < 1e-9);
  CHECK(std::abs(hooked[0] - plain[0]) < 1e-9);
  CHECK(std::abs(hooked[1] - plain[1]) < 1e-9);
  // the hook is in effect: a different exchange changes the SCF and the post-HF energies
  CHECK(std::abs(e2 - e0) > 1e-3);
  CHECK(std::abs(scaled[0] - plain[0]) > 1e-5);
  CHECK(std::abs(scaled[1] - plain[1]) > 1e-5);
}

TEST_CASE("cosx: wB97X-V (VV10) with COSX exchange: the VV10 term is the exact-K one, the COSX error is that of the same functional without it (water def2-SVP)") {
  const Molecule mol = water();
  Options base = vv_options();  // wB97X-V, XC grid 3, VV10 grid level 1
  base.cosx_grid_level = 2;
  auto energy = [&](const char* method, bool cosx, int nl) {
    Options o = base;
    o.method = method;
    o.nl_grid_level = nl;
    o.jk = cosx ? JKMethod::COSX : JKMethod::Direct;
    Run k(mol, "def2-svp", o);
    return k.r.energy;
  };
  const double ex1 = energy("wb97x-v", false, 1), cx1 = energy("wb97x-v", true, 1);
  const double ex2 = energy("wb97x-v", false, 2), cx2 = energy("wb97x-v", true, 2);
  const double ex0 = energy("wb97x", false, 1), cx0 = energy("wb97x", true, 1);
  const double err_v = cx1 - ex1, err_0 = cx0 - ex0;
  const double shift_exact = ex2 - ex1, shift_cosx = cx2 - cx1;
  say("wB97X-V COSX level 2 - exact K: ", err_v, " (wB97X: ", err_0, "); VV10 grid 1 -> 2: exact K ", shift_exact, ", COSX ", shift_cosx);
  CHECK(std::abs(err_v) < 1e-4);
  CHECK(std::abs(err_v) > 1e-9);  // COSX is in effect
  CHECK(std::abs(shift_exact) > 1e-7);  // the VV10 grid is in effect (4.6e-7) ...
  CHECK(std::abs(shift_cosx - shift_exact) < 5e-8);  // ... and enters under COSX as under exact K
  CHECK(std::abs(err_v - err_0) < 1e-7);  // measured 3e-9
}
