// Feature combinations of docs/user-guide.md section 3 ("What combines with what") that had neither a test nor a refusal
// test: one case per cell, named with the suite prefix of the feature it exercises (mp2:, cc:, local:, response:,
// gradient:, ...). Every refusal is checked for its exception type and a stable part of the message.
#include "doctest.h"

#include <algorithm>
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
    refuses([&] { df_correlation(k.scf, k.r, {}); }, "exact integrals");
    refuses([&] { local_correlation(k.scf, k.r); }, "exact integrals");
  }
}

TEST_CASE("cc: a COSX reference is refused by CC, DF and local correlation (R5)") {
  const Molecule mol = water();
  Options o = ref_opt("hf", JKMethod::COSX);
  Run k(mol, "sto-3g", o);
  refuses([&] { cc(k.scf, k.r); }, "exact integrals");
  refuses([&] { df_correlation(k.scf, k.r, {}); }, "exact integrals");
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
TEST_CASE("opt: COSX, ROHF, laplacian meta-GGA, double hybrid and a host J/K builder are refused by optimize and hessian_fd (R1, R6, R10, R11, R16)") {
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
      {"laplacian meta-GGA", false, [](Options& o) { o.method = "scan-l"; }, false, "laplacian"},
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
