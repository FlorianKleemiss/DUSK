// Spin-free X2C-1e (Options::relativity, src/x2c/x2c.cpp, docs/x2c.md): energies against pyscf's sfx2c1e()
// (tools/gen_x2c_refs.py, tests/ref/x2c_pyscf.inc; basis tests/ref/dzp-dkh.gbs read by both programs), the limit of a
// large speed of light, contractions, and the refusals.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "doctest.h"

#include "common.hpp"
#include "dusk/ecp.hpp"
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

TEST_CASE("x2c: refusals (ECP atoms, gradient, light_speed)") {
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
  {  // no analytic gradient
    const Molecule w = water();
    SCF scf(w, load_basis(w, "sto-3g"), o);
    const Result r = scf.run();
    REQUIRE(r.converged);
    CHECK_THROWS_AS(scf.gradient(r), std::invalid_argument);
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
