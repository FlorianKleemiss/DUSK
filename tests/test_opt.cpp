// Geometry optimiser (dusk/opt.hpp): internal coordinates against finite differences, model energies with known
// minima, and SCF minima against pyscf + geomeTRIC (tests/ref/opt_pyscf.inc, tools/gen_opt_refs.py).
#include "doctest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common.hpp"
#include "core/linalg.hpp"
#include "dusk/hessian.hpp"
#include "dusk/occ_input.hpp"
#include "dusk/opt.hpp"
#include "dusk/perturbation.hpp"
#include "opt/internals.hpp"

namespace {

struct OptRef {
  const char* id;
  const char* method;
  std::vector<int> Z;
  std::vector<double> start, minimum;  // bohr
  double e_min;                        // geomeTRIC, very tight criteria
  int steps;                           // geomeTRIC's gradient evaluations with its default criteria
  double e_default;                    // its energy then
  int mult = 1;                        // spin multiplicity (> 1: UHF, S6)
};
const OptRef kRefs[] = {
#include "ref/opt_pyscf.inc"
};
const OptRef& ref(const std::string& id) {
  for (const auto& r : kRefs)
    if (id == r.id) return r;
  FAIL("no reference " << id);
  return kRefs[0];
}

dusk::Molecule molecule(const std::vector<int>& Z, const std::vector<double>& x, int mult = 1) {
  dusk::Molecule m;
  m.multiplicity = mult;
  for (std::size_t i = 0; i < Z.size(); ++i) m.atoms.push_back({Z[i], {x[3 * i], x[3 * i + 1], x[3 * i + 2]}});
  return m;
}
std::vector<double> coords(const dusk::Molecule& m) {
  std::vector<double> x;
  for (const auto& a : m.atoms) x.insert(x.end(), a.position.begin(), a.position.end());
  return x;
}

// b superimposed onto a (Horn's quaternion method: translation and rotation that minimise the RMS deviation)
std::vector<double> superimpose(const std::vector<double>& a, const std::vector<double>& b) {
  const std::size_t n = a.size() / 3;
  double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0};
  for (std::size_t i = 0; i < n; ++i)
    for (int k = 0; k < 3; ++k) ca[k] += a[3 * i + k] / n, cb[k] += b[3 * i + k] / n;
  double R[3][3] = {};
  for (std::size_t i = 0; i < n; ++i)
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q < 3; ++q) R[p][q] += (a[3 * i + p] - ca[p]) * (b[3 * i + q] - cb[q]);
  const double xx = R[0][0], xy = R[0][1], xz = R[0][2], yx = R[1][0], yy = R[1][1], yz = R[1][2], zx = R[2][0],
               zy = R[2][1], zz = R[2][2];
  const double f[4][4] = {{xx + yy + zz, yz - zy, zx - xz, xy - yx},
                          {yz - zy, xx - yy - zz, xy + yx, zx + xz},
                          {zx - xz, xy + yx, -xx + yy - zz, yz + zy},
                          {xy - yx, zx + xz, yz + zy, -xx - yy + zz}};
  dusk::Matrix F(4, 4);
  for (int p = 0; p < 4; ++p)
    for (int q = 0; q < 4; ++q) F(p, q) = f[p][q];
  std::vector<double> w;
  const dusk::Matrix V = dusk::la::eigh(F, w);
  const double q0 = V(0, 3), q1 = V(1, 3), q2 = V(2, 3), q3 = V(3, 3);
  const double U[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                          {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                          {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  // U or its transpose, whichever maps b onto a (the convention of R decides)
  std::vector<double> best;
  double best_dev = 1e300;
  for (int t = 0; t < 2; ++t) {
    std::vector<double> c(b.size());
    double dev = 0;
    for (std::size_t i = 0; i < n; ++i)
      for (int p = 0; p < 3; ++p) {
        double v = ca[p];
        for (int q = 0; q < 3; ++q) v += (t ? U[q][p] : U[p][q]) * (b[3 * i + q] - cb[q]);
        c[3 * i + p] = v;
        dev += (v - a[3 * i + p]) * (v - a[3 * i + p]);
      }
    if (dev < best_dev) best_dev = dev, best = c;
  }
  return best;
}
// RMS deviation after the best superposition, bohr
double rmsd(const std::vector<double>& a, const std::vector<double>& b) {
  const std::vector<double> c = superimpose(a, b);
  double s = 0;
  for (std::size_t k = 0; k < a.size(); ++k) s += (c[k] - a[k]) * (c[k] - a[k]);
  return std::sqrt(s / (a.size() / 3));
}

// Lennard-Jones cluster (epsilon, sigma in Eh, bohr) plus, optionally, a harmonic tether of atom 0 to the origin
// (an energy that is not translation invariant)
dusk::EnergyGradient lennard_jones(const dusk::Molecule& m, double tether = 0.0) {
  const double eps = 4e-4, sig = 6.4;
  const std::size_t n = m.atoms.size();
  dusk::EnergyGradient r;
  r.gradient = dusk::Matrix(n, 3);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = i + 1; j < n; ++j) {
      double d[3], r2 = 0;
      for (int k = 0; k < 3; ++k) d[k] = m.atoms[i].position[k] - m.atoms[j].position[k], r2 += d[k] * d[k];
      const double s6 = std::pow(sig * sig / r2, 3);
      r.energy += 4 * eps * (s6 * s6 - s6);
      const double dEdr2 = 4 * eps * (-6 * s6 * s6 + 3 * s6) / r2;
      for (int k = 0; k < 3; ++k) r.gradient(i, k) += 2 * dEdr2 * d[k], r.gradient(j, k) -= 2 * dEdr2 * d[k];
    }
  for (int k = 0; k < 3; ++k) {
    const double p = m.atoms[0].position[k];
    r.energy += 0.5 * tether * p * p;
    r.gradient(0, k) += tether * p;
  }
  return r;
}

dusk::Options scf_options(const char* method, int mult = 1) {
  dusk::Options o = testing_dusk::tight(mult > 1);
  o.method = method;
  return o;
}

// One SCF reference case: DUSK from the same start, by default with the default criteria (then the evaluations are
// compared with geomeTRIC's under its default criteria; extra_steps < 0: not compared)
void check_case(const char* id, double geometry_tol, int extra_steps, double energy_tol = 1e-6, const dusk::OptOptions& oo = {}) {
  const OptRef& r = ref(id);
  const dusk::OptResult res = dusk::optimize(molecule(r.Z, r.start, r.mult), "def2-svp", scf_options(r.method, r.mult), oo);
  const double dev = rmsd(coords(res.molecule), r.minimum);
  // A DFT grid is not invariant to rotations of the molecule: the energy of the reference minimum is taken from DUSK
  // with that structure superimposed onto DUSK's final one (same orientation); for HF it is pyscf's E_min.
  double e_ref = r.e_min;
  if (std::string(r.method) != "hf") e_ref = testing_dusk::run(molecule(r.Z, superimpose(coords(res.molecule), r.minimum), r.mult), "def2-svp", scf_options(r.method, r.mult)).energy;
  MESSAGE(std::string(id) << ": evaluations " << res.evaluations << " (geomeTRIC " << r.steps << "), E - E_min = "
              << res.energy - r.e_min << " Eh, E - E(reference minimum, same orientation) = " << res.energy - e_ref
              << " Eh, RMSD " << dev << " bohr" << std::string(res.cartesian ? ", Cartesian" : ""));
  CHECK(res.converged);
  CHECK(res.message.find("converged") != std::string::npos);
  CHECK(std::abs(res.energy - e_ref) < energy_tol);
  CHECK(res.energy - e_ref > -1e-8);  // the reference is the tighter minimum
  CHECK(std::abs(res.energy - r.e_min) < 1e-5);  // pyscf on DUSK's grid, another orientation
  CHECK(dev < geometry_tol);
  if (extra_steps >= 0) CHECK(res.evaluations <= r.steps + extra_steps);
  CHECK(!res.cartesian);
  REQUIRE(res.scf);
  CHECK(res.scf->energy == res.energy);
  // the warm start: quasi-Newton steps of one Fock build each, no longer than the cold run (second-order steps before
  // 2026-12-29: about half as many iterations, each with several response builds)
  for (std::size_t k = 1; k < res.trajectory.size(); ++k) CHECK(res.trajectory[k].scf_iterations <= res.trajectory[0].scf_iterations + 2);
}

}  // namespace

TEST_CASE("opt: Wilson B matrix against finite differences of the internal coordinates") {
  // ethanol and hydrogen peroxide starts, formaldehyde (out-of-plane at C), a distorted ammonia
  std::vector<std::pair<std::vector<int>, std::vector<double>>> mols = {
      {ref("ethanol_svp_hf").Z, ref("ethanol_svp_hf").start},
      {ref("h2o2_svp_hf").Z, ref("h2o2_svp_hf").start},
      {{6, 8, 1, 1}, {0, 0, 0, 0, 0, 2.28, 0, 1.77, -1.1, 0.05, -1.77, -1.1}},
      {{7, 1, 1, 1}, {0, 0, 0.2, 1.8, 0, -0.5, -0.9, 1.6, -0.45, -0.95, -1.5, -0.6}},
  };
  for (const auto& [Z, x] : mols) {
    const auto ics = dusk::opt::build_internals(Z, x);
    const dusk::Matrix B = dusk::opt::wilson_b(ics, x);
    const double h = 1e-5;
    double worst = 0;
    for (std::size_t c = 0; c < x.size(); ++c) {
      std::vector<double> xp = x, xm = x;
      xp[c] += h, xm[c] -= h;
      for (std::size_t k = 0; k < ics.size(); ++k) {
        const double fd = dusk::opt::ic_difference(ics[k], dusk::opt::ic_value(ics[k], xp), dusk::opt::ic_value(ics[k], xm)) / (2 * h);
        worst = std::max(worst, std::abs(fd - B(k, c)));
      }
    }
    CHECK(worst < 1e-8);
    // the set spans the 3N-6 internal degrees of freedom
    std::vector<double> w;
    dusk::la::eigh(dusk::la::gemm(B, false, B, true), w);
    int rank = 0;
    for (double v : w) rank += v > 1e-8;
    CHECK(rank == dusk::opt::internal_dof(x));
    CHECK(rank == (int)x.size() - 6);
  }
  // formaldehyde: planar C has an out-of-plane coordinate (the angles alone do not see that motion)
  const auto ics = dusk::opt::build_internals({6, 8, 1, 1}, {0, 0, 0, 0, 0, 2.28, 0, 1.77, -1.1, 0, -1.77, -1.1});
  CHECK(std::count_if(ics.begin(), ics.end(), [](const dusk::opt::Ic& c) { return c.type == dusk::opt::IcType::OutOfPlane; }) == 1);
  // a diatomic: one bond, 3N-5
  CHECK(dusk::opt::internal_dof({0, 0, 0, 0, 0, 1.4}) == 1);
}

TEST_CASE("opt: a Lennard-Jones cluster reaches its tetrahedral minimum in internal and Cartesian coordinates") {
  const double rmin = std::pow(2.0, 1.0 / 6.0) * 6.4;
  const std::vector<double> x0 = {0, 0, 0, 7.6, 0.3, 0, 3.4, 6.1, -0.4, 3.9, 2.4, 6.6};
  for (auto c : {dusk::OptCoordinates::Redundant, dusk::OptCoordinates::Cartesian}) {
    dusk::OptOptions oo;
    oo.coordinates = c;
    oo.convergence = dusk::OptConvergence::tight();
    int calls = 0;
    oo.on_step = [&](const dusk::OptStep&) { ++calls; };
    const dusk::OptResult r = dusk::optimize(molecule({18, 18, 18, 18}, x0), [](const dusk::Molecule& m) { return lennard_jones(m); }, oo);
    CHECK(r.converged);
    CHECK(r.cartesian == (c == dusk::OptCoordinates::Cartesian));
    CHECK(calls == r.evaluations);
    CHECK(r.evaluations == (int)r.trajectory.size());
    CHECK(r.energy == doctest::Approx(-6 * 4e-4).epsilon(1e-9));
    const auto x = coords(r.molecule);
    for (int i = 0; i < 4; ++i)
      for (int j = i + 1; j < 4; ++j)
        CHECK(std::hypot(x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]) == doctest::Approx(rmin).epsilon(1e-4));
    MESSAGE(std::string(c == dusk::OptCoordinates::Cartesian ? "Cartesian" : "internal") << ": " << r.evaluations << " evaluations");
  }
  // an energy that is not invariant to translation: the optimiser leaves the internals for Cartesian coordinates
  dusk::OptOptions oo;
  oo.convergence = dusk::OptConvergence::tight();
  const std::vector<double> x1 = {1.0, -0.5, 0.3, 8.6, -0.2, 0.3, 4.4, 5.6, -0.1, 4.9, 1.9, 6.9};
  const dusk::OptResult r = dusk::optimize(molecule({18, 18, 18, 18}, x1), [](const dusk::Molecule& m) { return lennard_jones(m, 0.05); }, oo);
  CHECK(r.converged);
  CHECK(r.cartesian);
  CHECK(r.message.find("net force") != std::string::npos);
  CHECK(r.energy == doctest::Approx(-6 * 4e-4).epsilon(1e-9));
  const auto x = coords(r.molecule);
  CHECK(std::abs(x[0]) + std::abs(x[1]) + std::abs(x[2]) < 1e-4);  // atom 0 at the tether
  // a start at the minimum stops after one evaluation
  const dusk::OptResult again = dusk::optimize(r.molecule, [](const dusk::Molecule& m) { return lennard_jones(m, 0.05); }, oo);
  CHECK(again.converged);
  CHECK(again.evaluations == 1);
}

TEST_CASE("opt: options, energies and gradients are checked") {
  const dusk::Molecule m = molecule({18, 18}, {0, 0, 0, 0, 0, 7.5});
  auto lj = [](const dusk::Molecule& mm) { return lennard_jones(mm); };
  dusk::OptOptions bad;
  bad.max_steps = 0;
  CHECK_THROWS_AS(dusk::optimize(m, lj, bad), std::invalid_argument);
  bad = {};
  bad.trust_min = 2, bad.trust_max = 1;
  CHECK_THROWS_AS(dusk::optimize(m, lj, bad), std::invalid_argument);
  bad = {};
  bad.convergence.grms = -1;
  CHECK_THROWS_AS(dusk::optimize(m, lj, bad), std::invalid_argument);
  CHECK_THROWS_AS(dusk::optimize(dusk::Molecule{}, lj), std::invalid_argument);
  CHECK_THROWS_AS(dusk::optimize(m, [](const dusk::Molecule&) { return dusk::EnergyGradient{0.0, dusk::Matrix(1, 3)}; }), std::invalid_argument);
  CHECK_THROWS_AS(dusk::optimize(m, [](const dusk::Molecule& mm) { auto r = lennard_jones(mm); r.energy = NAN; return r; }), std::invalid_argument);
  // a diatomic: one bond coordinate, converges to r_min
  dusk::OptOptions oo;
  oo.convergence = dusk::OptConvergence::tight();
  const dusk::OptResult r = dusk::optimize(m, lj, oo);
  CHECK(r.converged);
  const auto x = coords(r.molecule);
  CHECK(std::abs(x[5] - x[2]) == doctest::Approx(std::pow(2.0, 1.0 / 6.0) * 6.4).epsilon(1e-5));
  // max_steps reached: not converged, the last accepted geometry is returned
  oo.max_steps = 2;
  const dusk::OptResult s = dusk::optimize(m, lj, oo);
  CHECK(!s.converged);
  CHECK(s.evaluations == 2);
  CHECK(s.message.find("maximum number of steps") != std::string::npos);
}

TEST_CASE("opt: water HF and PBE/def2-SVP reach pyscf's minimum") {
  check_case("water_svp_hf", 2e-3, 2);
  check_case("water_svp_pbe", 2e-3, 2);
}

TEST_CASE("opt: CH3 and NH2 UHF reach pyscf's minimum") {
  // open shells (S6): pyscf UHF + geomeTRIC, the same start; energy 1e-6 as the closed shells, geometry as water
  check_case("ch3_svp_uhf", 2e-3, 3);
  check_case("nh2_svp_uhf", 2e-3, 3);
}

TEST_CASE("opt: ethanol HF/def2-SVP reaches pyscf's minimum") { check_case("ethanol_svp_hf", 1e-3, 3); }

TEST_CASE("opt: hydrogen peroxide HF/def2-SVP (soft torsion) reaches pyscf's minimum") { check_case("h2o2_svp_hf", 5e-3, 3); }

TEST_CASE("slow-opt: ethanol PBE and n-butane HF/def2-SVP reach pyscf's minimum") {
  // ethanol PBE: E - E_min of pyscf is 2e-6 Eh because the grid is not rotation invariant (the same structure in
  // pyscf's orientation); in DUSK's orientation 9e-8 with the default criteria and 2e-9 with the tight ones
  check_case("ethanol_svp_pbe", 5e-3, 3);
  dusk::OptOptions tight;
  tight.convergence = dusk::OptConvergence::tight();
  check_case("ethanol_svp_pbe", 1e-4, -1, 1e-7, tight);
  check_case("butane_svp_hf", 1e-2, 3);
}

TEST_CASE("opt: Cartesian coordinates reach the same water minimum") {
  const OptRef& r = ref("water_svp_hf");
  dusk::OptOptions oo;
  oo.coordinates = dusk::OptCoordinates::Cartesian;
  const dusk::OptResult res = dusk::optimize(molecule(r.Z, r.start), "def2-svp", scf_options("hf"), oo);
  MESSAGE("Cartesian water: " << res.evaluations << " evaluations, E - E_min = " << res.energy - r.e_min);
  CHECK(res.converged);
  CHECK(res.cartesian);
  CHECK(std::abs(res.energy - r.e_min) < 1e-6);
  CHECK(rmsd(coords(res.molecule), r.minimum) < 3e-3);
}

TEST_CASE("opt: optimize(Input) from an occ input and the SCF factory overload") {
  const OptRef& r = ref("water_svp_hf");
  const auto dir = testing_dusk::temp_dir() / "opt_input";
  std::filesystem::create_directories(dir);
  {
    std::ofstream xyz(dir / "w.xyz");
    xyz << "3\nwater\n";
    const char* sym[] = {"O", "H", "H"};
    xyz.precision(12);
    for (int i = 0; i < 3; ++i)
      xyz << sym[i] << ' ' << r.start[3 * i] / bite::bohr_per_angstrom << ' ' << r.start[3 * i + 1] / bite::bohr_per_angstrom
          << ' ' << r.start[3 * i + 2] / bite::bohr_per_angstrom << '\n';
  }
  dusk::Input in = dusk::parse_occ_input("[scf]\ninput = \"w.xyz\"\nmethod = \"hf\"\nbasis = \"def2-svp\"\nspherical = true\n", dir);
  in.options = scf_options("hf");
  const dusk::OptResult a = dusk::optimize(in);
  CHECK(a.converged);
  CHECK(std::abs(a.energy - r.e_min) < 1e-6);
  // the same with a factory: identical steps
  const dusk::OptResult b = dusk::optimize_scf(molecule(r.Z, r.start), [](const dusk::Molecule& m) {
    return dusk::SCF(m, dusk::load_basis(m, "def2-svp"), scf_options("hf"));
  });
  CHECK(b.evaluations == a.evaluations);
  CHECK(std::abs(b.energy - a.energy) < 1e-9);
  // model terms are refused by the Input overload
  in.perturbations.push_back({nullptr, 1.0});
  CHECK_THROWS_AS(dusk::optimize(in), std::invalid_argument);
}

TEST_CASE("opt: water in an electric field: Cartesian coordinates, a stationary point of the field energy") {
  // field along the dipole (-z for this start): the molecule stays oriented, the net torque leaves the internals
  const OptRef& r = ref("water_svp_hf");
  const dusk::Options o = scf_options("hf");
  const dusk::OptResult res = dusk::optimize_scf(molecule(r.Z, r.start), [&](const dusk::Molecule& m) {
    dusk::SCF scf(m, dusk::load_basis(m, "def2-svp"), o);
    scf.add_perturbation(dusk::electric_field(scf, {0.0, 0.0, -0.01}));
    return scf;
  });
  MESSAGE("water in a field: " << res.evaluations << " evaluations");
  CHECK(res.converged);
  CHECK(res.cartesian);
  CHECK(res.message.find("net force or torque") != std::string::npos);
  CHECK(res.trajectory.back().gmax < 4.5e-4);
  CHECK(res.energy < r.e_min);  // the field lowers the energy
  // the D3-style additive term: a harmonic pull on atom 0 changes the minimum accordingly
  const dusk::OptResult add = dusk::optimize_scf(molecule(r.Z, r.start), [&](const dusk::Molecule& m) {
    return dusk::SCF(m, dusk::load_basis(m, "def2-svp"), o);
  }, {}, [](const dusk::Molecule& m) {
    dusk::EnergyGradient e;
    e.gradient = dusk::Matrix(m.atoms.size(), 3);
    for (int k = 0; k < 3; ++k) e.energy += 0.5 * 0.1 * m.atoms[0].position[k] * m.atoms[0].position[k], e.gradient(0, k) = 0.1 * m.atoms[0].position[k];
    return e;
  });
  CHECK(add.converged);
  REQUIRE(add.scf);
  CHECK(add.energy >= add.scf->energy);  // the added term is in OptResult::energy, not in the SCF's
  CHECK(add.energy - add.scf->energy < 1e-5);
  const auto& p0 = add.molecule.atoms[0].position;
  CHECK(std::hypot(p0[0], p0[1], p0[2]) < 1e-2);  // the molecule moved its oxygen to the origin
  CHECK(std::abs(add.scf->energy - r.e_min) < 1e-6);  // and kept the free molecule's minimum
}

TEST_CASE("opt: methods without gradients throw from the optimiser") {
  // (X2C has a gradient since V6, 2026-12-19: test_x2c "x2c: optimisation reaches pyscf's minimum (HBr HF/def2-SVP)")
  const dusk::Molecule m = testing_dusk::water();
  dusk::Options rohf = scf_options("hf");
  rohf.reference = dusk::Reference::RestrictedOpen;
  dusk::Molecule cation = m;
  cation.charge = 1, cation.multiplicity = 2;
  CHECK_THROWS(dusk::optimize(cation, "def2-svp", rohf));
}

TEST_CASE("opt: an initial Hessian from dusk::hessian_fd (internal and Cartesian coordinates)") {
  const OptRef& r = ref("water_svp_hf");
  const dusk::Molecule m = molecule(r.Z, r.start);
  dusk::Options o = scf_options("hf");
  const dusk::HessianResult h = dusk::hessian_fd(m, "sto-3g", o);
  for (const auto coords : {dusk::OptCoordinates::Redundant, dusk::OptCoordinates::Cartesian}) {
    dusk::OptOptions model, exact;
    model.coordinates = exact.coordinates = coords;
    model.convergence = exact.convergence = dusk::OptConvergence::tight();
    exact.hessian = h.hessian;
    const dusk::OptResult a = dusk::optimize(m, "sto-3g", o, model), b = dusk::optimize(m, "sto-3g", o, exact);
    MESSAGE(std::string(coords == dusk::OptCoordinates::Cartesian ? "Cartesian" : "internal") << ": evaluations with the Lindh model "
            << a.evaluations << ", with the finite-difference Hessian " << b.evaluations << ", E difference " << b.energy - a.energy);
    CHECK(a.converged);
    CHECK(b.converged);
    CHECK(std::abs(a.energy - b.energy) < 1e-8);
    CHECK(b.evaluations <= a.evaluations);
  }
  dusk::OptOptions bad;
  bad.hessian = dusk::Matrix(3, 3);
  CHECK_THROWS_AS(dusk::optimize(m, "sto-3g", o, bad), std::invalid_argument);
}
