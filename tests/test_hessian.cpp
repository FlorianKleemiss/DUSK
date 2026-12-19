// Finite-difference Hessian, harmonic frequencies and RRHO thermochemistry (dusk/hessian.hpp) against pyscf's analytic
// Hessian and pyscf.hessian.thermo (tests/ref/hessian_pyscf.inc, tools/gen_hessian_refs.py).
#include "doctest.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "common.hpp"
#include "dusk/hessian.hpp"

namespace {

struct HessRef {
  const char* id;
  const char* method;
  int grid_level;  // 0 for HF
  int sigma;       // rotational symmetry number
  std::vector<int> Z;
  std::vector<double> x;      // bohr, pyscf's minimum
  double e0;
  std::vector<double> H;      // 3N x 3N, hartree/bohr^2
  std::vector<double> freq;   // cm^-1
  std::vector<double> th298, th500;  // T, p, ZPE, E_tot, H_tot, S_tot, G_tot (298.15 K, 101325 Pa; 500 K, 2e5 Pa)
  int mult = 1;                      // spin multiplicity (> 1: unrestricted, S6)
  double s2 = 0;                     // <S^2> of pyscf's solution (open shells)
};
const HessRef kRefs[] = {
#include "ref/hessian_pyscf.inc"
};
const HessRef& ref(const std::string& id) {
  for (const auto& r : kRefs)
    if (id == r.id) return r;
  FAIL("no reference " << id);
  return kRefs[0];
}

dusk::Molecule molecule(const HessRef& r) {
  dusk::Molecule m;
  m.multiplicity = r.mult;
  for (std::size_t i = 0; i < r.Z.size(); ++i) m.atoms.push_back({r.Z[i], {r.x[3 * i], r.x[3 * i + 1], r.x[3 * i + 2]}});
  return m;
}
dusk::Matrix matrix(const std::vector<double>& v) {
  const auto n = static_cast<std::size_t>(std::lround(std::sqrt(static_cast<double>(v.size()))));
  dusk::Matrix H(n, n);
  H.a = v;
  return H;
}

// Convergence::tight() with the commutator and density converged 100x further: the gradients' SCF noise then lies
// below the step^2 error of the default step (docs/hessian.md, step study)
dusk::Options very_tight() {
  dusk::Options o = testing_dusk::tight();
  o.convergence.commutator = 1e-9, o.convergence.gradient = 1e-8;
  o.convergence.density_rms = 1e-10, o.convergence.density_max = 1e-9;
  return o;
}

dusk::Options scf_options(const HessRef& r) {
  dusk::Options o = very_tight();
  if (r.mult > 1) o.reference = dusk::Reference::Unrestricted;
  o.method = r.method;
  if (r.grid_level) o.grid_level = r.grid_level;
  return o;
}

// The pyscf numbers of r from a Hessian: frequencies (cm^-1), ZPE and the thermochemistry at both states (hartree)
void check_analysis(const HessRef& r, const dusk::Matrix& H, double e0, double tol_freq, double tol_e, double tol_s) {
  const dusk::Molecule m = molecule(r);
  const dusk::Frequencies f = dusk::frequencies(m, H);
  REQUIRE(f.frequencies.size() == r.freq.size());
  double dmax = 0;
  for (std::size_t k = 0; k < r.freq.size(); ++k) dmax = std::max(dmax, std::abs(f.frequencies[k] - r.freq[k]));
  for (const std::vector<double>* pth : {&r.th298, &r.th500}) {
    const std::vector<double>& th = *pth;
    const dusk::Thermo t = dusk::thermo(m, f, e0, th[0], th[1], r.sigma);
    MESSAGE(std::string(r.id) << " T = " << th[0] << ": max |dnu| = " << dmax << " cm^-1, dZPE = " << t.zpe - th[2] << ", dU = "
                 << t.u - th[3] << ", dH = " << t.h - th[4] << ", dS = " << t.s - th[5] << ", dG = " << t.g - th[6]);
    CHECK(std::abs(t.zpe - th[2]) < tol_e);
    CHECK(std::abs(t.u - th[3]) < tol_e);
    CHECK(std::abs(t.h - th[4]) < tol_e);
    CHECK(std::abs(t.s - th[5]) < tol_s);
    CHECK(std::abs(t.g - th[6]) < tol_e);
  }
  CHECK(dmax < tol_freq);
}

// DUSK's finite-difference Hessian at pyscf's minimum against pyscf's analytic one, then the analysis of it
void check_fd(const char* id) {
  const HessRef& r = ref(id);
  const dusk::HessianResult h = dusk::hessian_fd(molecule(r), "def2-svp", scf_options(r));
  const std::size_t n3 = 3 * r.Z.size();
  double dmax = 0, rowsum = 0;
  for (std::size_t i = 0; i < n3; ++i) {
    for (std::size_t j = 0; j < n3; ++j) dmax = std::max(dmax, std::abs(h.hessian(i, j) - r.H[i * n3 + j]));
    for (int k = 0; k < 3; ++k) {  // translational invariance: sum over the atoms of d2E/dx_i dx_(atom, k)
      double s = 0;
      for (std::size_t a = 0; a < r.Z.size(); ++a) s += h.hessian(i, 3 * a + k);
      rowsum = std::max(rowsum, std::abs(s));
    }
  }
  MESSAGE(std::string(id) << ": max |H - H_pyscf| = " << dmax << ", asymmetry " << h.asymmetry << ", translational residual "
             << rowsum << ", E - E_pyscf = " << h.energy - r.e0);
  CHECK(h.evaluations == static_cast<int>(2 * n3 + 1));
  REQUIRE(h.scf);
  CHECK(h.scf->energy == h.energy);
  CHECK(std::abs(h.energy - r.e0) < 1e-8);
  if (r.mult > 1) {
    MESSAGE(std::string(id) << ": <S^2> - pyscf's = " << h.scf->s_squared - r.s2);
    CHECK(std::abs(h.scf->s_squared - r.s2) < 1e-6);
  }
  CHECK(dmax < 1e-5);
  CHECK(h.asymmetry < 1e-5);
  CHECK(rowsum < 1e-5);
  check_analysis(r, h.hessian, h.energy, 0.5, 1e-6, 1e-8);
}

// A model energy with known derivatives: Morse bonds between all pairs plus an external harmonic tether on atom 0
dusk::EnergyGradient model(const dusk::Molecule& m) {
  const std::size_t n = m.atoms.size();
  dusk::EnergyGradient r{0.0, dusk::Matrix(n, 3)};
  for (std::size_t a = 0; a < n; ++a)
    for (std::size_t b = a + 1; b < n; ++b) {
      double d[3], R = 0;
      for (int k = 0; k < 3; ++k) d[k] = m.atoms[a].position[k] - m.atoms[b].position[k], R += d[k] * d[k];
      R = std::sqrt(R);
      const double e = std::exp(-1.2 * (R - 2.0)), De = 0.2;
      r.energy += De * (1 - e) * (1 - e);
      const double dEdR = 2 * De * (1 - e) * 1.2 * e;
      for (int k = 0; k < 3; ++k) r.gradient(a, k) += dEdR * d[k] / R, r.gradient(b, k) -= dEdR * d[k] / R;
    }
  return r;
}

}  // namespace

TEST_CASE("hessian: frequencies and thermochemistry of pyscf's Hessians against pyscf.hessian.thermo") {
  // the same Hessian in, so only the analysis is compared. Constants: CODATA 2018 here, 2014 in pyscf; k_B differs by
  // 3.5e-7 relative, so S by ~3e-11 Eh/K and T S at 500 K by ~1.5e-8 Eh; the frequencies agree to 5e-6 cm^-1
  for (const auto& r : kRefs) check_analysis(r, matrix(r.H), r.e0, 1e-4, 5e-8, 1e-10);
  const dusk::Frequencies co2 = dusk::frequencies(molecule(ref("co2_svp_hf")), matrix(ref("co2_svp_hf").H));
  CHECK(co2.linear);
  CHECK(co2.n_external == 5);
  CHECK(co2.frequencies.size() == 4);
  const dusk::Frequencies w = dusk::frequencies(molecule(ref("water_svp_hf")), matrix(ref("water_svp_hf").H));
  CHECK(!w.linear);
  CHECK(w.n_external == 6);
  CHECK(w.imaginary == 0);
  for (std::size_t k = 0; k < w.frequencies.size(); ++k) {
    CHECK(w.reduced_masses[k] > 1.0);
    CHECK(w.reduced_masses[k] < 16.0);
    double n2 = 0;
    for (std::size_t i = 0; i < 9; ++i) n2 += w.modes(i, k) * w.modes(i, k);
    CHECK(std::abs(n2 - 1) < 1e-12);
  }
  // an atom: three translations, no vibration, no rotational entropy
  dusk::Molecule ar;
  ar.atoms.push_back({18, {0.1, 0.2, 0.3}});
  const dusk::Frequencies fa = dusk::frequencies(ar, dusk::Matrix(3, 3));
  CHECK(fa.n_external == 3);
  CHECK(fa.frequencies.empty());
  const dusk::Thermo ta = dusk::thermo(ar, fa, -527.0);
  CHECK(ta.s_rot == 0);
  CHECK(ta.zpe == 0);
  // Ar at 298.15 K, 1 bar: Sackur-Tetrode 154.85 J/(mol K) (NIST-JANAF 154.845); here at 101325 Pa: 154.73
  CHECK(ta.s * 4.3597447222071e-18 * 6.02214076e23 == doctest::Approx(154.73).epsilon(1e-4));
  // a negative eigenvalue is an imaginary (negative) frequency and is left out of the thermochemistry
  dusk::Matrix Hn = matrix(ref("water_svp_hf").H);
  const dusk::Frequencies f0 = dusk::frequencies(molecule(ref("water_svp_hf")), Hn);
  for (std::size_t i = 0; i < 9; ++i)
    for (std::size_t j = 0; j < 9; ++j) Hn(i, j) -= 2 * f0.force_constants[0] * f0.masses[i / 3] * f0.masses[j / 3] * f0.modes(i, 0) * f0.modes(j, 0) / f0.reduced_masses[0];
  const dusk::Frequencies fn = dusk::frequencies(molecule(ref("water_svp_hf")), Hn);
  CHECK(fn.imaginary == 1);
  CHECK(fn.frequencies[0] == doctest::Approx(-f0.frequencies[0]).epsilon(1e-8));
  CHECK(dusk::thermo(molecule(ref("water_svp_hf")), fn, 0.0).zpe ==
        doctest::Approx(dusk::thermo(molecule(ref("water_svp_hf")), f0, 0.0).zpe - 0.5 * f0.frequencies[0] / 219474.6313632).epsilon(1e-9));
  // input checks
  const dusk::Molecule wm = molecule(ref("water_svp_hf"));
  CHECK_THROWS_AS(dusk::frequencies(wm, dusk::Matrix(6, 6)), std::invalid_argument);
  CHECK_THROWS_AS(dusk::frequencies(wm, matrix(ref("water_svp_hf").H), {1.0, 2.0}), std::invalid_argument);
  CHECK_THROWS_AS(dusk::frequencies(wm, matrix(ref("water_svp_hf").H), {1.0, -2.0, 1.0}), std::invalid_argument);
  CHECK_THROWS_AS(dusk::thermo(wm, w, 0.0, -1.0), std::invalid_argument);
  CHECK_THROWS_AS(dusk::thermo(wm, w, 0.0, 298.15, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(dusk::thermo(wm, w, 0.0, 298.15, 101325.0, 0), std::invalid_argument);
  CHECK_THROWS_AS(dusk::thermo(ar, w, 0.0), std::invalid_argument);
  CHECK_THROWS_AS(dusk::atomic_mass(0), std::invalid_argument);
  CHECK_THROWS_AS(dusk::atomic_mass(119), std::invalid_argument);
  CHECK(dusk::atomic_mass(1) == 1.008);
}

TEST_CASE("hessian: finite differences of a model energy, and the input checks") {
  dusk::Molecule m;  // a distorted tetrahedron of Morse atoms
  m.atoms.push_back({6, {0.0, 0.0, 0.0}});
  m.atoms.push_back({6, {2.1, 0.1, 0.0}});
  m.atoms.push_back({6, {0.9, 1.9, 0.2}});
  m.atoms.push_back({6, {1.0, 0.7, 1.8}});
  dusk::HessianOptions ho;
  ho.step = 1e-3;
  int calls = 0;
  ho.on_evaluation = [&](int done, int total) { CHECK(done == ++calls); CHECK(total == 25); };
  const dusk::HessianResult h = dusk::hessian_fd(m, model, ho);
  CHECK(calls == 25);
  CHECK(h.evaluations == 25);
  CHECK(h.energy == model(m).energy);
  // against a finer step with Richardson extrapolation (error O(step^4)): the step^2 error of step 1e-3 is ~1e-7
  dusk::HessianOptions h2;
  h2.step = 5e-4;
  const dusk::HessianResult f = dusk::hessian_fd(m, model, h2);
  double dmax = 0;
  for (std::size_t k = 0; k < h.hessian.a.size(); ++k)
    dmax = std::max(dmax, std::abs(h.hessian.a[k] - (4 * f.hessian.a[k] - h.hessian.a[k]) / 3));
  CHECK(dmax < 1e-6);
  CHECK(h.asymmetry < 1e-6);  // the step^2 error is not symmetric
  for (std::size_t i = 0; i < 12; ++i)
    for (std::size_t j = 0; j < 12; ++j) CHECK(h.hessian(i, j) == h.hessian(j, i));
  // input checks
  dusk::HessianOptions bad;
  bad.step = 0;
  CHECK_THROWS_AS(dusk::hessian_fd(m, model, bad), std::invalid_argument);
  bad.step = NAN;
  CHECK_THROWS_AS(dusk::hessian_fd(m, model, bad), std::invalid_argument);
  CHECK_THROWS_AS(dusk::hessian_fd(dusk::Molecule{}, model), std::invalid_argument);
  CHECK_THROWS_AS(dusk::hessian_fd(m, dusk::EnergyGradientFunction{}), std::invalid_argument);
  CHECK_THROWS_AS(dusk::hessian_fd(m, [](const dusk::Molecule&) { return dusk::EnergyGradient{0.0, dusk::Matrix(1, 3)}; }), std::invalid_argument);
  CHECK_THROWS_AS(dusk::hessian_fd(m, [](const dusk::Molecule& x) { auto r = model(x); r.gradient(0, 0) = NAN; return r; }), std::invalid_argument);
}

TEST_CASE("hessian: water HF/def2-SVP finite-difference Hessian and frequencies against pyscf") { check_fd("water_svp_hf"); }

TEST_CASE("hessian: UHF Hessians and frequencies of NH2 (doublet) and CH2 (triplet) against pyscf") {
  check_fd("nh2_svp_uhf");
  check_fd("ch2_svp_uhf");
}

TEST_CASE("hessian: methods without gradients throw at the reference geometry") {
  const dusk::Molecule m = testing_dusk::water();
  int calls = 0;
  dusk::HessianOptions ho;
  ho.on_evaluation = [&](int, int) { ++calls; };
  dusk::Options x2c = testing_dusk::tight();
  x2c.relativity = dusk::Relativity::X2C;
  CHECK_THROWS_AS(dusk::hessian_fd(m, "def2-svp", x2c, ho), std::invalid_argument);
  dusk::Options cosx = testing_dusk::tight();
  cosx.jk = dusk::JKMethod::COSX;
  CHECK_THROWS_AS(dusk::hessian_fd(m, "def2-svp", cosx, ho), std::invalid_argument);
  CHECK(calls == 0);
}

TEST_CASE("slow-hessian: NH3 HF, CO2 HF (linear), water and NH3 PBE (grid 5) against pyscf") {
  check_fd("nh3_svp_hf");
  check_fd("co2_svp_hf");
  check_fd("water_svp_pbe");
  check_fd("nh3_svp_pbe");
}

TEST_CASE("slow-hessian: UKS-PBE (grid 5) Hessians and frequencies of NH2 and triplet CH2 against pyscf") {
  check_fd("nh2_svp_upbe");
  check_fd("ch2_svp_upbe");
}

TEST_CASE("slow-hessian: step study, water HF and PBE/def2-SVP, two SCF convergences") {
  // max |H - H_pyscf| against the step: the step^2 truncation error (1e-5 at 5e-3 bohr) against the noise of the
  // gradients, which grows as 1/step (Convergence::tight(): ~4e-6 at 1e-3; very_tight(): ~5e-7). docs/hessian.md
  for (const char* id : {"water_svp_hf", "water_svp_pbe"}) {
    const HessRef& r = ref(id);
    for (int conv = 0; conv < 2; ++conv) {
      dusk::Options o = conv ? scf_options(r) : testing_dusk::tight();
      o.method = r.method;
      if (r.grid_level) o.grid_level = r.grid_level;
      for (double step : {2e-2, 1e-2, 5e-3, 2.5e-3, 1e-3, 5e-4, 2e-4}) {
        dusk::HessianOptions ho;
        ho.step = step;
        const dusk::HessianResult h = dusk::hessian_fd(molecule(r), "def2-svp", o, ho);
        double dmax = 0;
        for (std::size_t k = 0; k < h.hessian.a.size(); ++k) dmax = std::max(dmax, std::abs(h.hessian.a[k] - r.H[k]));
        const dusk::Frequencies f = dusk::frequencies(molecule(r), h.hessian);
        double dn = 0;
        for (std::size_t k = 0; k < f.frequencies.size(); ++k) dn = std::max(dn, std::abs(f.frequencies[k] - r.freq[k]));
        const std::string name = std::string(id) + (conv ? " very tight" : " tight");
        MESSAGE(name << ", step " << step << ": max |dH| " << dmax
                                << ", asymmetry " << h.asymmetry << ", max |dnu| " << dn << " cm^-1");
        if (step >= 1e-3 && step <= 2.5e-3) CHECK(dmax < 1e-5);  // tight, PBE, 5e-4: 2.5e-5 (noise)
        if (step >= 1e-2) CHECK(dmax > 1e-5);  // the truncation error is visible: the reference is sensitive
      }
    }
  }
}
