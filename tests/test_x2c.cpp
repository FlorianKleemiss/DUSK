// Spin-free X2C-1e (Options::relativity, src/x2c/x2c.cpp, docs/x2c.md): energies against pyscf's sfx2c1e()
// (tools/gen_x2c_refs.py, tests/ref/x2c_pyscf.inc; basis tests/ref/dzp-dkh.gbs read by both programs), the limit of a
// large speed of light, contractions, the refusals, and gradients, optimisation and FD Hessian (end of the file).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "doctest.h"

#include "common.hpp"
#include "core/linalg.hpp"
#include "dusk/ecp.hpp"
#include "dusk/hessian.hpp"
#include "dusk/opt.hpp"
#include "dusk/scf.hpp"
#include "x2c/x2c.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

// tolerances fixed before the comparison was run (2026-12-18): HF 1e-8 Eh (exact integrals, both converged to 1e-12);
// PBE 1e-7 Eh on matched converged grids (DUSK level 5 with 400 radial points, pyscf (400, 1454) unpruned: 1e-10 Eh
// for all-electron AgH and HI non-relativistically, docs/crosscheck.md)
constexpr double kHF = 1e-8, kPBE = 1e-7;

struct X2CRef {
  const char *id, *xyz;
  int charge, mult;
  const char* method;
  double e_x2c, e_nr;
};
const X2CRef kRefs[] = {
#include "ref/x2c_pyscf.inc"
};

std::string ref_path(const std::string& name) { return std::string(DUSK_TEST_DIR) + "/ref/" + name; }

Options x2c_options(const X2CRef& c) {
  Options o = tight(c.mult > 1);
  o.relativity = Relativity::X2C;
  o.method = c.method;
  if (o.method == "pbe") o.grid_level = 5, o.grid_radial_points = 400;
  return o;
}

// one case: E(X2C) - pyscf, and the deviation is reported
double x2c_deviation(const X2CRef& c) {
  const Molecule mol = read_xyz(ref_path(std::string("geom/") + c.xyz), c.charge, c.mult);
  SCF scf(mol, load_basis(mol, ref_path("dzp-dkh.gbs")), x2c_options(c));
  const Result r = scf.run();
  REQUIRE(r.converged);
  const double d = r.energy - c.e_x2c;
  char line[200];
  std::snprintf(line, sizeof line, "%s %s: E(X2C) %.10f, minus pyscf %.2e (relativistic shift %.6f)", c.id, c.method,
                r.energy, d, c.e_x2c - c.e_nr);
  MESSAGE(std::string(line));
  return d;
}

}  // namespace

TEST_CASE("x2c: HF and PBE energies against pyscf sfx2c1e (HBr, AgH, HI; HI+ UHF)") {
  for (const X2CRef& c : kRefs) {
    CAPTURE(std::string(c.id));
    CAPTURE(std::string(c.method));
    CHECK(std::abs(x2c_deviation(c)) <= (std::string(c.method) == "hf" ? kHF : kPBE));
  }
}

// The decoupling is a 2 n_prim eigenproblem of norm ~2c^2, so its rounding grows as c^2 (docs/x2c.md): the limit is
// checked by the 1/c^2 law of the relativistic shift, not by one huge c (at c ~ 1e5 the shift is rounding noise, in
// pyscf too). Water HF/cc-pVDZ, measured 2026-12-18: shift * c^2 = -913.9 (c0), -966.1 (10 c0), -943.3 (100 c0):
// between c0 and 10 c0 the 1/c^4 terms of the tight primitives (5 %, pyscf's core Hamiltonian shows the same 6 %), at
// 100 c0 rounding (1e-7 Eh of a 5e-6 Eh shift). 10 c0 against 20 c0: 1/c^4 left about 5e-4, rounding 4e-5.
TEST_CASE("x2c: large c gives the non-relativistic energy (shift falls as 1/c^2), and switching relativity rebuilds H") {
  const Molecule mol = water();
  const bite::Basis basis = load_basis(mol, "cc-pvdz");
  SCF scf(mol, basis, tight());
  const double e_nr = scf.run().energy;
  const double c0 = Options().light_speed;
  scf.options().relativity = Relativity::X2C;
  auto shift = [&](double k) {
    scf.options().light_speed = k * c0;
    return scf.run().energy - e_nr;
  };
  const double d0 = shift(1), d10 = shift(10), d20 = shift(20), d100 = shift(100);
  const double s10 = d10 * 100 * c0 * c0, s20 = d20 * 400 * c0 * c0;
  char line[200];
  std::snprintf(line, sizeof line, "water HF/cc-pVDZ: E_nr %.10f, shift %.3e (c0) %.3e (100 c0); shift * c^2 %.4f (10 c0) %.4f (20 c0)",
                e_nr, d0, d100, s10, s20);
  MESSAGE(std::string(line));
  CHECK(d0 < -1e-2);                                  // a real relativistic shift at c0 (about -0.05 Eh)
  CHECK(std::abs(d100) < 1e-5);                       // almost none at 100 c0
  CHECK(std::abs(s20 - s10) <= 2e-3 * std::abs(s10));  // 1/c^2
  // back to None: the non-relativistic H again
  scf.options().relativity = Relativity::None;
  CHECK(std::abs(scf.run().energy - e_nr) <= 1e-8);
  // a fresh object with X2C at c0 gives what the switched one gave
  Options ox = tight();
  ox.relativity = Relativity::X2C;
  CHECK(std::abs(SCF(mol, basis, ox).run().energy - (e_nr + d0)) <= 1e-8);
}

TEST_CASE("x2c: general and segmented contractions give the same Hamiltonian (HI, DZP-DKH)") {
  const Molecule mol = read_xyz(ref_path("geom/hi.xyz"));
  const bite::Basis seg = load_basis(mol, ref_path("dzp-dkh.gbs"));
  // the same functions as general contractions: consecutive shells of one atom and l become one shell over the union
  // of their exponents (zero coefficients where a shell lacks one); the function order stays the same
  std::vector<bite::Shell> gen;
  const auto in = seg.input_shells();
  for (std::size_t i = 0; i < in.size();) {
    std::size_t j = i;
    while (j < in.size() && in[j].atom == in[i].atom && in[j].l == in[i].l && in[j].center == in[i].center) ++j;
    bite::Shell g = in[i];
    g.exponents.clear();
    for (std::size_t k = i; k < j; ++k)
      for (double a : in[k].exponents)
        if (std::find(g.exponents.begin(), g.exponents.end(), a) == g.exponents.end()) g.exponents.push_back(a);
    const std::size_t np = g.exponents.size();
    g.ncontr = 0;
    g.coefficients.clear();
    for (std::size_t k = i; k < j; ++k)
      for (int c = 0; c < in[k].ncontr; ++c) {
        std::vector<double> col(np, 0.0);
        for (std::size_t p = 0; p < in[k].exponents.size(); ++p) {
          const std::size_t q = std::find(g.exponents.begin(), g.exponents.end(), in[k].exponents[p]) - g.exponents.begin();
          col[q] = in[k].coefficients[c * in[k].exponents.size() + p];
        }
        g.coefficients.insert(g.coefficients.end(), col.begin(), col.end());
        ++g.ncontr;
      }
    gen.push_back(std::move(g));
    i = j;
  }
  REQUIRE(gen.size() < in.size());  // something was merged
  const bite::Basis general(gen, seg.angular(), seg.normalization());
  REQUIRE(general.nbf() == seg.nbf());
  std::vector<bite::PointCharge> nuclei;
  for (const auto& a : mol.atoms) nuclei.push_back({static_cast<double>(a.Z), a.position});
  Options o;
  o.relativity = Relativity::X2C;
  const Matrix h1 = x2c_core_hamiltonian(seg, nuclei, o), h2 = x2c_core_hamiltonian(general, nuclei, o);
  double scale = 0, diff = 0;
  for (std::size_t k = 0; k < h1.a.size(); ++k) scale = std::max(scale, std::abs(h1.a[k])), diff = std::max(diff, std::abs(h1.a[k] - h2.a[k]));
  MESSAGE("max |h_seg - h_gen| " << diff << " of max |h| " << scale);
  CHECK(diff <= 1e-11 * scale);
  // c: refused when not finite and > 0
  o.light_speed = 0;
  CHECK_THROWS_AS(x2c_core_hamiltonian(seg, nuclei, o), std::invalid_argument);
}

TEST_CASE("x2c: refusals (ECP atoms, analytic Hessian, light_speed)") {
  const Molecule hi = read_xyz(ref_path("geom/hi.xyz"));
  const bite::Basis def2 = load_basis(hi, "def2-svp");
  Options o = tight();
  o.relativity = Relativity::X2C;
  {  // X2C first, then ECPs
    SCF scf(hi, def2, o);
    CHECK_THROWS_AS(scf.set_ecp(load_ecp(hi, "def2-svp")), std::invalid_argument);
  }
  {  // ECPs first, then X2C
    SCF scf(hi, def2, tight());
    scf.set_ecp(load_ecp(hi, "def2-svp"));
    scf.options().relativity = Relativity::X2C;
    CHECK_THROWS_AS(scf.run(), std::invalid_argument);
  }
  {  // the gradient exists (finite-difference X2C term, tests below), the analytic Hessian does not
    const Molecule w = water();
    SCF scf(w, load_basis(w, "sto-3g"), o);
    const Result r = scf.run();
    REQUIRE(r.converged);
    CHECK_NOTHROW(scf.gradient(r));
    CHECK_THROWS_AS(hessian_analytic(scf, r), std::invalid_argument);
  }
  {  // light_speed
    const Molecule w = water();
    Options bad = tight();
    bad.light_speed = -1;  // checked by validate() even without X2C
    SCF scf(w, load_basis(w, "sto-3g"), bad);
    CHECK_THROWS_AS(scf.run(), std::invalid_argument);
    bad.relativity = Relativity::X2C;
    bad.light_speed = std::nan("");
    CHECK_THROWS_AS(SCF(w, load_basis(w, "sto-3g"), bad), std::invalid_argument);
  }
}

// ---- gradient (V6, 2026-12-19): SCF::gradient with X2C, whose X2C correction h_X2C - T - V is differentiated by
// central differences (x2c_core_gradient, step kX2CGradientStep) and everything else analytically. References
// tools/gen_x2c_refs.py grads (pyscf sfx2c1e gradients: pyscf.x2c.sfx2c1e_grad, the exact derivative of the decoupling).
namespace {

// tolerances fixed before the comparison: 1e-6 Eh/bohr against pyscf (HF exact integrals; PBE on the converged grid
// pair of the energies, both with the grid response) and against the finite difference of DUSK's own X2C energy
constexpr double kGradTol = 1e-6;

struct X2CGradRef {
  const char *id, *xyz, *basis;
  int charge, mult;
  const char* method;
  double e;
  std::vector<double> g, g_nr;  // natom x 3, Eh/bohr: sfX2C-1e and non-relativistic
};
const X2CGradRef kGradRefs[] = {
#include "ref/x2c_grad_pyscf.inc"
};
#include "ref/x2c_opt_pyscf.inc"

const X2CGradRef& grad_ref(const std::string& id, const std::string& method) {
  for (const auto& r : kGradRefs)
    if (id == r.id && method == r.method) return r;
  FAIL("no reference " << id << " " << method);
  return kGradRefs[0];
}

Options grad_options(const X2CGradRef& c, bool x2c = true) {
  Options o = tight(c.mult > 1);
  if (x2c) o.relativity = Relativity::X2C;
  o.method = c.method;
  if (o.method == "pbe") o.grid_level = 5, o.grid_radial_points = 400;
  return o;
}

Molecule grad_mol(const X2CGradRef& c) { return read_xyz(ref_path(std::string("geom/") + c.xyz), c.charge, c.mult); }
bite::Basis grad_basis(const Molecule& m, const X2CGradRef& c) {
  return load_basis(m, std::string(DUSK_TEST_DIR) + "/../" + c.basis);
}

double max_dev(const Matrix& g, const std::vector<double>& ref) {
  REQUIRE(g.a.size() == ref.size());
  double d = 0;
  for (std::size_t k = 0; k < ref.size(); ++k) d = std::max(d, std::abs(g.a[k] - ref[k]));
  return d;
}

// DUSK's X2C gradient against pyscf (and, x2c = false, the non-relativistic one: the grid's share of a PBE deviation);
// returns the gradient
Matrix check_against_pyscf(const X2CGradRef& c) {
  const Molecule mol = grad_mol(c);
  Matrix g;
  for (const bool x2c : {true, false}) {
    SCF scf(mol, grad_basis(mol, c), grad_options(c, x2c));
    const Result r = scf.run();
    REQUIRE(r.converged);
    const Matrix gx = scf.gradient(r);
    const double d = max_dev(gx, x2c ? c.g : c.g_nr);
    double tr[3] = {0, 0, 0};
    for (std::size_t a = 0; a < gx.rows; ++a)
      for (int k = 0; k < 3; ++k) tr[k] += gx(a, k);
    MESSAGE(std::string(c.id) << " " << std::string(c.method) << (x2c ? " X2C" : " non-relativistic") << ": max |g - pyscf| = " << d
                 << ", |sum_A g_A| = " << std::hypot(tr[0], tr[1], tr[2]));
    if (x2c) {
      CHECK(std::abs(r.energy - c.e) < (c.method == std::string("hf") ? kHF : kPBE));
      CHECK(d < kGradTol);
      g = gx;
    }
  }
  return g;
}

// four-point central difference of DUSK's X2C energy along coordinate (atom, x) (step h = 2e-3 bohr: truncation
// h^4 E^(5) / 30 and the SCF convergence 1e-12 / h are both below 1e-8), against g(atom, x)
void check_fd(const X2CGradRef& c, const Matrix& g, std::size_t atom, int x) {
  const Molecule mol = grad_mol(c);
  const double h = 2e-3;
  const auto e = [&](double d) {
    Molecule m = mol;
    m.atoms[atom].position[x] += d;
    SCF scf(m, grad_basis(m, c), grad_options(c));
    const Result r = scf.run();
    REQUIRE(r.converged);
    return r.energy;
  };
  const double fd = (8 * (e(h) - e(-h)) - (e(2 * h) - e(-2 * h))) / (12 * h);
  MESSAGE(std::string(c.id) << " " << std::string(c.method) << " atom " << atom << " xyz " << x << ": g = " << g(atom, x) << ", |g - FD(E)| = "
                << std::abs(g(atom, x) - fd));
  CHECK(std::abs(g(atom, x) - fd) < kGradTol);
}

}  // namespace

TEST_CASE("x2c: gradient against pyscf and finite differences of the energy (HBr HF, def2-SVP)") {
  const X2CGradRef& c = grad_ref("hbr_svp", "hf");
  const Matrix g = check_against_pyscf(c);
  check_fd(c, g, 1, 0);  // H x
  check_fd(c, g, 0, 2);  // Br z
}

TEST_CASE("slow-x2c: gradient against pyscf and finite differences (HBr PBE, HI HF and PBE, HI+ UHF, CH3I HF and PBE)") {
  for (const auto& [id, method] : {std::pair{"hbr_svp", "pbe"}, {"hi", "hf"}, {"hi", "pbe"}, {"hi_cation", "hf"},
                                   {"ch3i", "hf"}, {"ch3i", "pbe"}}) {
    CAPTURE(id);
    CAPTURE(method);
    const X2CGradRef& c = grad_ref(id, method);
    const Matrix g = check_against_pyscf(c);
    if (std::string(id) == "ch3i") {
      check_fd(c, g, 0, 2);  // I z
      check_fd(c, g, 2, 0);  // H x
    } else {
      check_fd(c, g, 0, 1);  // heavy atom y
    }
  }
}

TEST_CASE("slow-x2c: gradient step study of the X2C correction (HBr, HI, CH3I HF)") {
  // G(step) = SCF::gradient - x2c_core_gradient(kX2CGradientStep) + x2c_core_gradient(step): the gradient as it would
  // be with another step, against pyscf's exact derivative
  for (const char* id : {"hbr_svp", "hi", "ch3i"}) {
    const X2CGradRef& c = grad_ref(id, "hf");
    const Molecule mol = grad_mol(c);
    const bite::Basis basis = grad_basis(mol, c);
    const Options o = grad_options(c);
    SCF scf(mol, basis, o);
    const Result r = scf.run();
    REQUIRE(r.converged);
    const Matrix g = scf.gradient(r);
    std::vector<bite::PointCharge> nuclei;
    for (std::size_t i = 0; i < mol.atoms.size(); ++i) nuclei.push_back({mol.z_eff(i), mol.atoms[i].position});
    const Matrix D = r.wfn.total_density();
    const Matrix c0 = x2c_core_gradient(basis, nuclei, D, o, kX2CGradientStep);
    for (const double step : {5e-2, 2e-2, 1e-2, 5e-3, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5}) {
      Matrix gs = g;
      la::axpy(gs, -1.0, c0);
      la::axpy(gs, 1.0, x2c_core_gradient(basis, nuclei, D, o, step));
      const double d = max_dev(gs, c.g);
      MESSAGE(std::string(id) << " step " << step << ": max |G(step) - pyscf| = " << d);
      if (step == kX2CGradientStep) CHECK(d < kGradTol);
    }
  }
}

TEST_CASE("x2c: optimisation reaches pyscf's minimum (HBr HF/def2-SVP)") {
  // start: the stretched, tilted HBr of the gradient test; tolerances as test_opt's (energy 1e-6 Eh, geometry 2e-3 bohr)
  const X2CGradRef& c = grad_ref("hbr_svp", "hf");
  const Molecule mol = grad_mol(c);
  const OptResult res = optimize(mol, std::string(DUSK_TEST_DIR) + "/../" + c.basis, grad_options(c));
  const auto &p = res.molecule.atoms[0].position, &q = res.molecule.atoms[1].position;
  const double r = std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
  MESSAGE("HBr X2C opt: " << res.evaluations << " evaluations, r - r_e(pyscf) = " << r - kHBrMinR << " bohr, E - E_min = "
                          << res.energy - kHBrMinE);
  CHECK(res.converged);
  CHECK(std::abs(r - kHBrMinR) < 2e-3);
  CHECK(std::abs(res.energy - kHBrMinE) < 1e-6);
}

TEST_CASE("slow-x2c: finite-difference Hessian at pyscf's minimum (HBr HF/def2-SVP); the analytic Hessian is refused") {
  // pyscf's force constant: central difference of its analytic gradient (step 1e-3); DUSK's hessian_fd differences its
  // gradients with its default step. Tolerance 1e-4 Eh/bohr^2 (2.5e-4 of k) set before the comparison.
  Molecule m;
  m.atoms.push_back({35, {0, 0, 0}});
  m.atoms.push_back({1, {0, 0, kHBrMinR}});
  const X2CGradRef& c = grad_ref("hbr_svp", "hf");
  const std::string basis = std::string(DUSK_TEST_DIR) + "/../" + c.basis;
  const HessianResult h = hessian_fd(m, basis, grad_options(c));
  const Frequencies f = frequencies(h.molecule, h.hessian);
  MESSAGE("HBr X2C: H_zz(H) = " << h.hessian(5, 5) << ", pyscf k = " << kHBrMinK << ", |diff| = "
                                << std::abs(h.hessian(5, 5) - kHBrMinK) << "; highest frequency " << f.frequencies.back() << " cm^-1");
  CHECK(std::abs(h.hessian(5, 5) - kHBrMinK) < 1e-4);
  CHECK(std::abs(h.hessian(2, 5) + kHBrMinK) < 1e-4);  // Br z / H z
  CHECK_THROWS_AS(hessian_analytic(m, basis, grad_options(c)), std::invalid_argument);
}

// ---- review of V6 (2026-12-19): the gradient on a molecule without symmetry, combined with RI and C-PCM, and the
// threading of x2c_core_gradient
namespace {

// four-point central difference of f at 0 with step h (as check_fd)
template <class F>
double fd4(const F& f, double h) {
  return (8 * (f(h) - f(-h)) - (f(2 * h) - f(-2 * h))) / (12 * h);
}

// CH3I of ch3i.xyz with every atom displaced (bohr) so that no gradient component vanishes by symmetry
Molecule bent_ch3i() {
  Molecule m = read_xyz(ref_path("geom/ch3i.xyz"));
  const double d[5][3] = {{0.05, -0.03, 0.02}, {-0.08, 0.06, 0.04}, {0.10, 0.07, -0.05}, {-0.04, -0.09, 0.06}, {0.03, 0.05, 0.11}};
  for (std::size_t a = 0; a < 5; ++a)
    for (int x = 0; x < 3; ++x) m.atoms[a].position[x] += d[a][x];
  return m;
}
bite::Basis dzp_dkh(const Molecule& m) { return load_basis(m, ref_path("dzp-dkh.gbs")); }

}  // namespace

TEST_CASE("x2c: gradient with RI and with C-PCM (water) against finite differences of the energy (HBr HF, def2-SVP)") {
  // X2C changes the core Hamiltonian only: the RI J/K gradient and the PCM term add to it unchanged. Tolerance kGradTol.
  const X2CGradRef& c = grad_ref("hbr_svp", "hf");
  const Molecule mol = grad_mol(c);
  for (const bool pcm : {false, true}) {
    CAPTURE(pcm);
    const auto run = [&](const Molecule& m, Matrix* g) {
      Options o = grad_options(c);
      if (pcm) o.solvent.name = "water";
      SCF scf(m, grad_basis(m, c), o);
      if (!pcm) scf.set_aux_basis(load_basis(m, "def2-universal-jkfit"));
      const Result r = scf.run();
      REQUIRE(r.converged);
      if (g) *g = scf.gradient(r);
      return r.energy;
    };
    Matrix g;
    run(mol, &g);
    for (const auto& [atom, x] : {std::pair<std::size_t, int>{1, 0}, {0, 2}}) {
      const double fd = fd4([&](double d) {
        Molecule m = mol;
        m.atoms[atom].position[x] += d;
        return run(m, nullptr);
      }, 2e-3);
      MESSAGE(std::string(pcm ? "X2C + C-PCM" : "X2C + RI") << " atom " << atom << " xyz " << x << ": |g - FD(E)| = " << std::abs(g(atom, x) - fd));
      CHECK(std::abs(g(atom, x) - fd) < kGradTol);
    }
  }
}

TEST_CASE("x2c: the gradient's X2C term is reproducible bit for bit and independent of the thread count (bent CH3I)") {
  // every displaced build runs on one thread with sequential BLAS whatever the team size, so the term is the same bits
  // for 1, 3 and 8 threads and on repetition; memory_mb = 1 forces one build at a time, threaded inside: another
  // rounding of h_X2C (~1e-10 Eh in Tr(D h), docs/x2c.md) divided by 2 step = 0.02, bound 1e-7 (measured: MKL 0,
  // OpenBLAS 1.9e-8; 1e-8 at first was below OpenBLAS's threaded LAPACK)
  const Molecule mol = bent_ch3i();
  const bite::Basis basis = dzp_dkh(mol);
  Options o = tight();
  o.relativity = Relativity::X2C;
  SCF scf(mol, basis, o);
  const Result r = scf.run();
  REQUIRE(r.converged);
  const Matrix D = r.wfn.total_density();
  std::vector<bite::PointCharge> nuclei;
  for (std::size_t i = 0; i < mol.atoms.size(); ++i) nuclei.push_back({mol.z_eff(i), mol.atoms[i].position});
  const auto term = [&](int threads, double memory_mb) {
    Options t = o;
    t.threads = threads;
    t.memory_mb = memory_mb;
    return x2c_core_gradient(basis, nuclei, D, t, kX2CGradientStep);
  };
  const auto dev = [](const Matrix& a, const Matrix& b) {
    double d = 0;
    for (std::size_t k = 0; k < a.a.size(); ++k) d = std::max(d, std::abs(a.a[k] - b.a[k]));
    return d;
  };
  const Matrix ref = term(1, o.memory_mb);
  for (const int th : {1, 3, 8, 8, 8}) {
    const double d = dev(term(th, o.memory_mb), ref);
    MESSAGE(th << " threads: max |term - term(1 thread)| = " << d);
    CHECK(d == 0);
  }
  const double d = dev(term(8, 1), ref);
  MESSAGE("8 threads, one build at a time: max |term - term(1 thread)| = " << d);
  CHECK(d < 1e-7);
}

TEST_CASE("slow-x2c: the gradient's X2C term of iodobenzene (DZP-DKH) is the same bits for 1 and 16 threads") {
  // 2 np is above kSerialDim here (CH3I's is not): with 1 thread the one build at a time must not run threaded LAPACK
  const Molecule mol = read_xyz(ref_path("geom/iodobenzene.xyz"));
  const bite::Basis basis = dzp_dkh(mol);
  Options o;
  o.relativity = Relativity::X2C;
  o.verbosity = 0;
  SCF scf(mol, basis, o);
  const Result r = scf.run();
  REQUIRE(r.converged);
  const Matrix D = r.wfn.total_density();
  std::vector<bite::PointCharge> nuclei;
  for (std::size_t i = 0; i < mol.atoms.size(); ++i) nuclei.push_back({mol.z_eff(i), mol.atoms[i].position});
  const auto term = [&](int threads) {
    Options t = o;
    t.threads = threads;
    return x2c_core_gradient(basis, nuclei, D, t, kX2CGradientStep);
  };
  const Matrix a = term(1), b = term(16);
  double d = 0;
  for (std::size_t k = 0; k < a.a.size(); ++k) d = std::max(d, std::abs(a.a[k] - b.a[k]));
  MESSAGE("iodobenzene: max |term(1 thread) - term(16 threads)| = " << d);
  CHECK(d == 0);
}

TEST_CASE("slow-x2c: gradient of bent CH3I (HF, DZP-DKH) against finite differences of the energy, every coordinate") {
  // no symmetry: every component of every atom against the four-point difference of the X2C energy (h = 2e-3 bohr,
  // as check_fd); tolerance kGradTol
  const Molecule mol = bent_ch3i();
  Options o = tight();
  o.relativity = Relativity::X2C;
  const auto energy = [&](const Molecule& m) {
    SCF scf(m, dzp_dkh(m), o);
    const Result r = scf.run();
    REQUIRE(r.converged);
    return r.energy;
  };
  SCF scf(mol, dzp_dkh(mol), o);
  const Result r = scf.run();
  REQUIRE(r.converged);
  const Matrix g = scf.gradient(r);
  double worst = 0;
  for (std::size_t a = 0; a < mol.atoms.size(); ++a)
    for (int x = 0; x < 3; ++x) {
      const double fd = fd4([&](double d) {
        Molecule m = mol;
        m.atoms[a].position[x] += d;
        return energy(m);
      }, 2e-3);
      worst = std::max(worst, std::abs(g(a, x) - fd));
      CHECK(std::abs(g(a, x) - fd) < kGradTol);
    }
  MESSAGE("bent CH3I X2C HF: max |g - FD(E)| over 15 components = " << worst);
}
