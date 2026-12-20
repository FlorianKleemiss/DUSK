// Finite-difference Hessian of analytic gradients, harmonic analysis, rotational symmetry number and (quasi-)RRHO
// thermochemistry (dusk/hessian.hpp, docs/hessian.md). Frequencies and thermochemistry follow pyscf.hessian.thermo
// (harmonic_analysis, rotational_symmetry_number, thermo).
#include "dusk/hessian.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "core/linalg.hpp"
#include "dusk/ecp.hpp"
#include "opt/warm_start.hpp"

namespace dusk {
namespace {

// CODATA 2018 (DUSK's bohr, bite::bohr_per_angstrom, is the CODATA 2018 one)
constexpr double kPi = 3.14159265358979323846;
constexpr double kPlanck = 6.62607015e-34;        // J s
constexpr double kBoltzmann = 1.380649e-23;       // J/K
constexpr double kLight = 299792458.0;            // m/s
constexpr double kHartree = 4.3597447222071e-18;  // J
constexpr double kAmu = 1.66053906660e-27;        // kg
constexpr double kBohr = 0.529177210903e-10;      // m
constexpr double kRHartree = kBoltzmann / kHartree;  // k_B in hartree/K (R per molecule)

/// sqrt(hartree / (amu bohr^2)) / (2 pi) in Hz: angular frequency (atomic mass units) to frequency
double au_to_hz() { return std::sqrt(kHartree / (kAmu * kBohr * kBohr)) / (2 * kPi); }
/// hbar / (4 pi amu bohr^2) in Hz: rotational constant B = this / I, I in amu bohr^2
double rot_unit_hz() { return kPlanck / (2 * kPi) / (4 * kPi * kAmu * kBohr * kBohr); }
/// pyscf's rotor test: a rotational constant above 1e8 GHz is a vanishing moment of inertia
double moment_min() { return rot_unit_hz() * 1e-9 / 1e8; }

// pyscf data.elements.MASSES (Z = 1 .. 118), amu
constexpr double kMasses[118] = {
    1.008, 4.002602, 6.94, 9.0121831, 10.81, 12.011, 14.007, 15.999,  // Z = 1 ..
    18.998403163, 20.1797, 22.98976928, 24.305, 26.9815385, 28.085, 30.973761998, 32.06,  // Z = 9 ..
    35.45, 39.948, 39.0983, 40.078, 44.955908, 47.867, 50.9415, 51.9961,  // Z = 17 ..
    54.938044, 55.845, 58.933194, 58.6934, 63.546, 65.38, 69.723, 72.63,  // Z = 25 ..
    74.921595, 78.971, 79.904, 83.798, 85.4678, 87.62, 88.90584, 91.224,  // Z = 33 ..
    92.90637, 95.95, 97.90721, 101.07, 102.9055, 106.42, 107.8682, 112.414,  // Z = 41 ..
    114.818, 118.71, 121.76, 127.6, 126.90447, 131.293, 132.90545196, 137.327,  // Z = 49 ..
    138.90547, 140.116, 140.90766, 144.242, 144.91276, 150.36, 151.964, 157.25,  // Z = 57 ..
    158.92535, 162.5, 164.93033, 167.259, 168.93422, 173.054, 174.9668, 178.49,  // Z = 65 ..
    180.94788, 183.84, 186.207, 190.23, 192.217, 195.084, 196.966569, 200.592,  // Z = 73 ..
    204.38, 207.2, 208.9804, 208.98243, 209.98715, 222.01758, 223.01974, 226.02541,  // Z = 81 ..
    227.02775, 232.0377, 231.03588, 238.02891, 237.04817, 244.06421, 243.06138, 247.07035,  // Z = 89 ..
    247.07031, 251.07959, 252.083, 257.09511, 258.09843, 259.101, 262.11, 267.122,  // Z = 97 ..
    268.126, 271.134, 270.133, 269.1338, 278.156, 281.165, 281.166, 285.177,  // Z = 105 ..
    286.182, 289.19, 289.194, 293.204, 293.208, 294.214,  // Z = 113 ..
};

void check_eg(const EnergyGradient& eg, std::size_t natom) {
  if (!std::isfinite(eg.energy)) throw std::invalid_argument("hessian_fd: the energy is not finite");
  if (eg.gradient.rows != natom || eg.gradient.cols != 3)
    throw std::invalid_argument("hessian_fd: the gradient is not natom x 3");
  for (double v : eg.gradient.a)
    if (!std::isfinite(v)) throw std::invalid_argument("hessian_fd: the gradient is not finite");
}

/// Centre of mass at the origin: positions (natom x 3, bohr) and the inertia tensor's principal moments (ascending,
/// amu bohr^2) and axes (columns)
struct Inertia {
  std::vector<std::array<double, 3>> r;
  std::vector<double> moments;
  Matrix axes;
};
Inertia inertia(const Molecule& m, const std::vector<double>& mass) {
  Inertia in;
  double c[3] = {0, 0, 0}, mt = 0;
  for (std::size_t a = 0; a < m.atoms.size(); ++a) {
    mt += mass[a];
    for (int k = 0; k < 3; ++k) c[k] += mass[a] * m.atoms[a].position[k];
  }
  for (std::size_t a = 0; a < m.atoms.size(); ++a)
    in.r.push_back({m.atoms[a].position[0] - c[0] / mt, m.atoms[a].position[1] - c[1] / mt, m.atoms[a].position[2] - c[2] / mt});
  Matrix I(3, 3);
  for (std::size_t a = 0; a < in.r.size(); ++a) {
    const auto& x = in.r[a];
    const double r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) I(i, j) += mass[a] * ((i == j ? r2 : 0.0) - x[i] * x[j]);
  }
  in.axes = la::eigh(I, in.moments);
  return in;
}


using Vec3 = std::array<double, 3>;
double dot3(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm3(const Vec3& a) { return std::sqrt(dot3(a, a)); }
Vec3 cross3(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec3 rotate3(const double R[3][3], const Vec3& x) {
  return {R[0][0] * x[0] + R[0][1] * x[1] + R[0][2] * x[2], R[1][0] * x[0] + R[1][1] * x[1] + R[1][2] * x[2],
          R[2][0] * x[0] + R[2][1] * x[1] + R[2][2] * x[2]};
}
/// Orthonormal frame (columns u1, u2, u3) of a and the part of b orthogonal to a
void frame(const Vec3& a, const Vec3& b, double F[3][3]) {
  const double na = norm3(a);
  Vec3 u1{a[0] / na, a[1] / na, a[2] / na};
  const double p = dot3(b, u1);
  Vec3 u2{b[0] - p * u1[0], b[1] - p * u1[1], b[2] - p * u1[2]};
  const double n2 = norm3(u2);
  for (double& x : u2) x /= n2;
  const Vec3 u3 = cross3(u1, u2);
  for (int i = 0; i < 3; ++i) F[i][0] = u1[i], F[i][1] = u2[i], F[i][2] = u3[i];
}
/// Proper rotation R minimising sum_i w_i |R x_i - y_i|^2 (Horn 1987, unit quaternions: the eigenvector of the largest
/// eigenvalue of the 4 x 4 matrix of the correlation M = sum w x y^T)
void best_rotation(const std::vector<Vec3>& x, const std::vector<Vec3>& y, const std::vector<double>& w, double R[3][3]) {
  double M[3][3] = {};
  for (std::size_t i = 0; i < x.size(); ++i)
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) M[a][b] += w[i] * x[i][a] * y[i][b];
  Matrix N(4, 4);
  const double Sxx = M[0][0], Sxy = M[0][1], Sxz = M[0][2], Syx = M[1][0], Syy = M[1][1], Syz = M[1][2], Szx = M[2][0],
               Szy = M[2][1], Szz = M[2][2];
  const double n[4][4] = {{Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx},
                          {Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz},
                          {Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy},
                          {Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz}};
  for (int a = 0; a < 4; ++a)
    for (int b = 0; b < 4; ++b) N(a, b) = n[a][b];
  std::vector<double> ev;
  const Matrix V = la::eigh(N, ev);
  const double q0 = V(0, 3), qx = V(1, 3), qy = V(2, 3), qz = V(3, 3);
  R[0][0] = q0 * q0 + qx * qx - qy * qy - qz * qz, R[0][1] = 2 * (qx * qy - q0 * qz), R[0][2] = 2 * (qx * qz + q0 * qy);
  R[1][0] = 2 * (qy * qx + q0 * qz), R[1][1] = q0 * q0 - qx * qx + qy * qy - qz * qz, R[1][2] = 2 * (qy * qz - q0 * qx);
  R[2][0] = 2 * (qz * qx - q0 * qy), R[2][1] = 2 * (qz * qy + q0 * qx), R[2][2] = q0 * q0 - qx * qx - qy * qy + qz * qz;
}

std::vector<double> masses_of(const Molecule& m, const std::vector<double>& given) {
  if (given.empty()) {
    std::vector<double> w;
    for (const auto& a : m.atoms) w.push_back(atomic_mass(a.Z));
    return w;
  }
  if (given.size() != m.atoms.size()) throw std::invalid_argument("frequencies: one mass per atom");
  for (double w : given)
    if (!(w > 0) || !std::isfinite(w)) throw std::invalid_argument("frequencies: masses must be positive");
  return given;
}

}  // namespace

double atomic_mass(int Z) {
  if (Z < 1 || Z > 118) throw std::invalid_argument("atomic_mass: Z must be 1 .. 118");
  return kMasses[Z - 1];
}

HessianResult hessian_fd(const Molecule& m, const EnergyGradientFunction& f, const HessianOptions& ho) {
  const std::size_t natom = m.atoms.size();
  if (natom == 0) throw std::invalid_argument("hessian_fd: no atoms");
  if (!f) throw std::invalid_argument("hessian_fd: no energy function");
  if (!(ho.step > 0) || !std::isfinite(ho.step)) throw std::invalid_argument("hessian_fd: step must be positive");
  const std::size_t n3 = 3 * natom;
  const int total = static_cast<int>(2 * n3 + 1);
  HessianResult res;
  res.molecule = m;
  EnergyGradient e0 = f(m);
  check_eg(e0, natom);
  res.energy = e0.energy;
  res.gradient = std::move(e0.gradient);
  res.evaluations = 1;
  if (ho.verbosity > 0) std::printf("hessian: reference E = %.10f (%d evaluations to go)\n", res.energy, total - 1);
  if (ho.on_evaluation) ho.on_evaluation(1, total);
  Matrix H(n3, n3);
  for (std::size_t i = 0; i < n3; ++i) {
    EnergyGradient g[2];
    for (int s = 0; s < 2; ++s) {
      Molecule d = m;
      d.atoms[i / 3].position[i % 3] += s == 0 ? ho.step : -ho.step;
      g[s] = f(d);
      check_eg(g[s], natom);
      ++res.evaluations;
      if (ho.verbosity > 0)
        std::printf("hessian: atom %zu %c%c%.4g bohr  E - E0 = %.3e  iterations %d\n", i / 3 + 1, "xyz"[i % 3],
                    s == 0 ? '+' : '-', ho.step, g[s].energy - res.energy, g[s].scf_iterations);
      if (ho.on_evaluation) ho.on_evaluation(res.evaluations, total);
    }
    for (std::size_t j = 0; j < n3; ++j) H(i, j) = (g[0].gradient.a[j] - g[1].gradient.a[j]) / (2 * ho.step);
  }
  for (std::size_t i = 0; i < n3; ++i)
    for (std::size_t j = 0; j < i; ++j) {
      res.asymmetry = std::max(res.asymmetry, 0.5 * std::abs(H(i, j) - H(j, i)));
      H(i, j) = H(j, i) = 0.5 * (H(i, j) + H(j, i));
    }
  res.hessian = std::move(H);
  return res;
}

HessianResult hessian_fd_scf(const Molecule& m, const SCFFactory& make, const HessianOptions& ho, const EnergyGradientFunction& add) {
  if (!make) throw std::invalid_argument("hessian_fd_scf: no SCF factory");
  std::optional<Result> ref;
  auto f = [&](const Molecule& g) {
    SCF scf = make(g);
    // COSX: differences of the analytic gradient without the overlap fit (docs/cosx.md "Frequencies"); the grid moves
    // with the atoms and the gradient has its response, so these are differences of the derivative of one energy
    if (const Options& so = scf.options(); so.jk == JKMethod::COSX) {
      if (so.cosx_overlap_fit)
        throw std::invalid_argument("hessian_fd: COSX with the overlap fit (cosx_overlap_fit, the default) has no gradient, "
                                    "so no finite-difference Hessian; set cosx_overlap_fit = false (docs/cosx.md)");
      if (!ref && so.cosx_grid_level < 2 && ho.verbosity > 0)
        std::printf("hessian: warning: COSX grid level 1: its gradient error (1e-3 hartree/bohr) can move frequencies by "
                    "several cm^-1; use cosx_grid_level = 2 or higher (docs/cosx.md)\n");
    }
    if (ref) {  // the reference orbitals, orthonormal in this geometry's overlap
      Wavefunction w = ref->wfn;
      if (opt::reorthonormalise(w, scf.overlap())) scf.set_guess(w);
    }
    Result r = scf.run();
    Matrix grad = scf.gradient(r, ho.grid_response);
    EnergyGradient eg{r.energy, std::move(grad), r.iterations};
    if (add) {
      const EnergyGradient e = add(g);
      if (e.gradient.rows != eg.gradient.rows || e.gradient.cols != 3)
        throw std::invalid_argument("hessian_fd_scf: the added gradient is not natom x 3");
      eg.energy += e.energy;
      for (std::size_t k = 0; k < eg.gradient.a.size(); ++k) eg.gradient.a[k] += e.gradient.a[k];
    }
    if (!ref) ref = std::move(r);  // the first call is the reference geometry
    return eg;
  };
  HessianResult res = hessian_fd(m, f, ho);
  res.scf = std::move(ref);
  return res;
}

HessianResult hessian_fd(const Molecule& m, const std::string& basis, const Options& opt, const HessianOptions& ho) {
  Molecule m0 = m;
  m0.ncore.clear();  // set_ecp sets it again
  Options o = opt;
  if (o.grid_pruning == GridPruning::Auto) o.grid_pruning = GridPruning::Core;  // Options::grid_pruning
  return hessian_fd_scf(m0, [&](const Molecule& g) {
    SCF scf(g, load_basis(g, basis), o);
    std::vector<bite::EcpCenter> ecp = load_ecp(g, basis);
    if (!ecp.empty()) scf.set_ecp(std::move(ecp));
    return scf;
  }, ho);
}

HessianResult hessian_fd(const Input& in, const HessianOptions& ho) {
  if (!in.perturbations.empty())
    throw std::invalid_argument("hessian_fd(Input): model terms hold data of one geometry; create them in an SCFFactory (hessian_fd_scf)");
  const Molecule m0 = molecule(in);
  bool first = true;
  return hessian_fd_scf(m0, [&](const Molecule& g) {
    Input c = in;
    if (c.options.grid_pruning == GridPruning::Auto) c.options.grid_pruning = GridPruning::Core;  // Options::grid_pruning
    for (std::size_t a = 0; a < g.atoms.size(); ++a) c.positions[a] = g.atoms[a].position;
    if (!first) c.start.reset();
    first = false;
    return make_scf(c);
  }, ho);
}

Frequencies frequencies(const Molecule& m, const Matrix& hessian, const std::vector<double>& masses) {
  const std::size_t natom = m.atoms.size(), n3 = 3 * natom;
  if (natom == 0) throw std::invalid_argument("frequencies: no atoms");
  if (hessian.rows != n3 || hessian.cols != n3) throw std::invalid_argument("frequencies: the Hessian is not 3N x 3N");
  for (double v : hessian.a)
    if (!std::isfinite(v)) throw std::invalid_argument("frequencies: the Hessian is not finite");
  Frequencies fr;
  fr.masses = masses_of(m, masses);
  const Inertia in = inertia(m, fr.masses);
  // translations and the rotations about the principal axes of non-vanishing moment, mass-weighted, orthonormalised
  std::vector<std::vector<double>> tr;
  int zero_moments = 0;
  for (int k = 0; k < 3; ++k) {
    std::vector<double> t(n3, 0.0);
    for (std::size_t a = 0; a < natom; ++a) t[3 * a + k] = std::sqrt(fr.masses[a]);
    tr.push_back(std::move(t));
  }
  for (int k = 0; k < 3; ++k) {
    if (in.moments[k] < moment_min()) {
      ++zero_moments;
      continue;
    }
    const double e[3] = {in.axes(0, k), in.axes(1, k), in.axes(2, k)};
    std::vector<double> t(n3, 0.0);
    for (std::size_t a = 0; a < natom; ++a) {
      const auto& r = in.r[a];
      const double s = std::sqrt(fr.masses[a]);
      t[3 * a + 0] = s * (e[1] * r[2] - e[2] * r[1]);
      t[3 * a + 1] = s * (e[2] * r[0] - e[0] * r[2]);
      t[3 * a + 2] = s * (e[0] * r[1] - e[1] * r[0]);
    }
    tr.push_back(std::move(t));
  }
  fr.linear = zero_moments == 1;
  Matrix P(n3, n3);  // 1 - Q Q^T
  for (std::size_t i = 0; i < n3; ++i) P(i, i) = 1;
  std::vector<std::vector<double>> q;
  for (auto t : tr) {
    for (int pass = 0; pass < 2; ++pass)
      for (const auto& u : q) {
        double p = 0;
        for (std::size_t i = 0; i < n3; ++i) p += u[i] * t[i];
        for (std::size_t i = 0; i < n3; ++i) t[i] -= p * u[i];
      }
    double nt = 0;
    for (double v : t) nt += v * v;
    nt = std::sqrt(nt);
    if (nt < 1e-8) continue;
    for (double& v : t) v /= nt;
    for (std::size_t i = 0; i < n3; ++i)
      for (std::size_t j = 0; j < n3; ++j) P(i, j) -= t[i] * t[j];
    q.push_back(std::move(t));
  }
  fr.n_external = static_cast<int>(q.size());
  std::vector<double> pw;
  const Matrix PV = la::eigh(P, pw);
  std::vector<std::size_t> keep;
  for (std::size_t k = 0; k < n3; ++k)
    if (pw[k] > 0.5) keep.push_back(k);  // eigenvalues are 0 (the external motions) or 1
  const std::size_t nvib = keep.size();
  Matrix B(n3, nvib);
  for (std::size_t c = 0; c < nvib; ++c)
    for (std::size_t i = 0; i < n3; ++i) B(i, c) = PV(i, keep[c]);
  Matrix Hm(n3, n3);  // mass-weighted, symmetrised
  for (std::size_t i = 0; i < n3; ++i)
    for (std::size_t j = 0; j < n3; ++j)
      Hm(i, j) = 0.5 * (hessian(i, j) + hessian(j, i)) / std::sqrt(fr.masses[i / 3] * fr.masses[j / 3]);
  std::vector<double> fc;
  const Matrix U = la::eigh(la::gemm(B, true, la::gemm(Hm, false, B, false), false), fc);
  const Matrix V = la::gemm(B, false, U, false);  // mass-weighted modes, 3N x nvib
  const double to_cm = au_to_hz() / kLight * 1e-2;
  fr.modes = Matrix(n3, nvib);
  for (std::size_t k = 0; k < nvib; ++k) {
    fr.force_constants.push_back(fc[k]);
    fr.frequencies.push_back((fc[k] < 0 ? -1.0 : 1.0) * std::sqrt(std::abs(fc[k])) * to_cm);
    if (fc[k] < 0) ++fr.imaginary;
    double n2 = 0;
    for (std::size_t i = 0; i < n3; ++i) {
      fr.modes(i, k) = V(i, k) / std::sqrt(fr.masses[i / 3]);
      n2 += fr.modes(i, k) * fr.modes(i, k);
    }
    fr.reduced_masses.push_back(1.0 / n2);
    for (std::size_t i = 0; i < n3; ++i) fr.modes(i, k) /= std::sqrt(n2);
  }
  return fr;
}

int rotational_symmetry_number(const Molecule& m, double tolerance, const std::vector<double>& masses) {
  if (m.atoms.empty()) throw std::invalid_argument("rotational_symmetry_number: no atoms");
  if (!(tolerance > 0) || !std::isfinite(tolerance))
    throw std::invalid_argument("rotational_symmetry_number: the tolerance must be positive");
  const std::vector<double> w = masses_of(m, masses);
  const std::size_t n = m.atoms.size();
  if (n == 1) return 1;
  const Inertia in = inertia(m, w);
  const std::vector<Vec3>& r = in.r;
  // atoms that may be exchanged: the same element and mass
  auto same = [&](std::size_t i, std::size_t j) {
    return m.atoms[i].Z == m.atoms[j].Z && std::abs(w[i] - w[j]) <= 1e-9 * w[i];
  };
  // the image of atom i: the nearest atom of the same kind within `limit`, or n
  auto image = [&](std::size_t i, const Vec3& x, double limit) {
    std::size_t best = n;
    double dbest = limit;
    for (std::size_t j = 0; j < n; ++j) {
      if (!same(i, j)) continue;
      const double d = norm3({x[0] - r[j][0], x[1] - r[j][1], x[2] - r[j][2]});
      if (d <= dbest) dbest = d, best = j;
    }
    return best;
  };
  double rmax = 0;
  for (const auto& x : r) rmax = std::max(rmax, norm3(x));
  // linear: every atom within the tolerance of the axis of the smallest moment
  const Vec3 axis{in.axes(0, 0), in.axes(1, 0), in.axes(2, 0)};
  bool linear = true;
  for (const auto& x : r) linear = linear && norm3(cross3(x, axis)) <= tolerance;
  auto linear_sigma = [&] {  // the proper rotations are C_inf (1), plus perpendicular C2 axes with an inversion centre
    std::vector<int> hit(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t j = image(i, {-r[i][0], -r[i][1], -r[i][2]}, 2 * tolerance);
      if (j == n || hit[j]++) return 1;
    }
    return 2;
  };
  if (linear) return linear_sigma();
  // every proper rotation is fixed by the images a', b' of two atoms a, b that are not collinear with the centre: a far
  // from the centre and b far from the line of a, each from the smallest set of candidate images (same kind, same
  // distance from the centre). A candidate rotation maps every atom to its nearest atom of the same kind (a one-to-one
  // map within a bound that allows for the noise of a and b), is refitted to all atoms with that permutation and
  // counts if every atom lies within the tolerance of its image. Distinct permutations are distinct rotations.
  auto candidates = [&](std::size_t i) {
    std::vector<std::size_t> c;
    for (std::size_t j = 0; j < n; ++j)
      if (same(i, j) && std::abs(norm3(r[j]) - norm3(r[i])) <= 2 * tolerance) c.push_back(j);
    return c;
  };
  std::size_t a = n;
  std::vector<std::size_t> ca;
  for (std::size_t i = 0; i < n; ++i) {
    if (norm3(r[i]) < 0.5 * rmax) continue;
    std::vector<std::size_t> c = candidates(i);
    if (a == n || c.size() < ca.size() || (c.size() == ca.size() && norm3(r[i]) > norm3(r[a]))) a = i, ca = std::move(c);
  }
  const double ra = norm3(r[a]);
  const Vec3 ua{r[a][0] / ra, r[a][1] / ra, r[a][2] / ra};
  auto off_line = [&](const Vec3& x, const Vec3& u) { return norm3(cross3(x, u)); };
  double dmax = 0;
  for (const auto& x : r) dmax = std::max(dmax, off_line(x, ua));
  std::size_t b = n;
  std::vector<std::size_t> cb;
  for (std::size_t i = 0; i < n; ++i) {
    if (off_line(r[i], ua) < 0.5 * dmax) continue;
    std::vector<std::size_t> c = candidates(i);
    if (b == n || c.size() < cb.size() || (c.size() == cb.size() && off_line(r[i], ua) > off_line(r[b], ua)))
      b = i, cb = std::move(c);
  }
  if (b == n || off_line(r[b], ua) <= tolerance) return linear_sigma();  // all atoms on the line of a: linear after all
  const double db = off_line(r[b], ua);
  double F[3][3], G[3][3], R[3][3];
  frame(r[a], r[b], F);
  std::set<std::vector<std::size_t>> found;
  std::vector<std::size_t> perm(n);
  std::vector<Vec3> y(n);
  for (std::size_t a2 : ca)
    for (std::size_t b2 : cb) {
      if (a2 == b2) continue;
      const double ra2 = norm3(r[a2]);
      const Vec3 ua2{r[a2][0] / ra2, r[a2][1] / ra2, r[a2][2] / ra2};
      if (std::abs(off_line(r[b2], ua2) - db) > 4 * tolerance) continue;
      if (std::abs(dot3(r[b2], ua2) - dot3(r[b], ua)) > 4 * tolerance) continue;
      frame(r[a2], r[b2], G);
      for (int i = 0; i < 3; ++i)  // R = G F^T
        for (int j = 0; j < 3; ++j) R[i][j] = G[i][0] * F[j][0] + G[i][1] * F[j][1] + G[i][2] * F[j][2];
      std::vector<int> hit(n, 0);
      bool ok = true;
      for (std::size_t i = 0; i < n && ok; ++i) {
        const double ri = norm3(r[i]);
        const double limit = 2 * tolerance + 4 * tolerance * ri * (1 / ra + 1 / db);
        perm[i] = image(i, rotate3(R, r[i]), limit);
        ok = perm[i] != n && !hit[perm[i]]++;
      }
      if (!ok) continue;
      for (std::size_t i = 0; i < n; ++i) y[i] = r[perm[i]];
      best_rotation(r, y, w, R);
      for (std::size_t i = 0; i < n && ok; ++i) {
        const Vec3 x = rotate3(R, r[i]);
        ok = norm3({x[0] - y[i][0], x[1] - y[i][1], x[2] - y[i][2]}) <= tolerance;
      }
      if (ok) found.insert(perm);
    }
  return std::max<int>(1, static_cast<int>(found.size()));
}

Thermo thermo(const Molecule& m, const Frequencies& f, double energy, const ThermoOptions& o) {
  const double T = o.temperature, p = o.pressure;
  if (!(T > 0) || !std::isfinite(T)) throw std::invalid_argument("thermo: the temperature must be positive");
  if (!(p > 0) || !std::isfinite(p)) throw std::invalid_argument("thermo: the pressure must be positive");
  if (o.symmetry_number < 0) throw std::invalid_argument("thermo: the symmetry number must be >= 1 (0: detected)");
  if (!(o.qrrho_freq0 > 0) || !std::isfinite(o.qrrho_freq0))
    throw std::invalid_argument("thermo: qrrho_freq0 must be positive");
  if (!(o.qrrho_bav >= 0) || !std::isfinite(o.qrrho_bav))
    throw std::invalid_argument("thermo: qrrho_bav must be >= 0 (0: the molecule's)");
  if (m.atoms.empty() || f.masses.size() != m.atoms.size())
    throw std::invalid_argument("thermo: the frequencies are of another molecule");
  Thermo t;
  t.temperature = T, t.pressure = p, t.energy = energy;
  t.symmetry_detected = o.symmetry_number == 0;
  const int symmetry_number =
      t.symmetry_detected ? rotational_symmetry_number(m, o.symmetry_tolerance, f.masses) : o.symmetry_number;
  t.symmetry_number = symmetry_number;
  const double R = kRHartree;
  // electronic: spin degeneracy only
  t.s_elec = R * std::log(static_cast<double>(m.multiplicity));
  // translations
  double mtot = 0;
  for (double w : f.masses) mtot += w;
  mtot *= kAmu;
  const double q_trans = std::pow(2 * kPi * mtot * kBoltzmann * T / (kPlanck * kPlanck), 1.5) * kBoltzmann * T / p;
  t.s_trans = R * (2.5 + std::log(q_trans));
  t.e_trans = 1.5 * R * T;
  t.cv = 1.5 * R;
  // rotations
  const Inertia in = inertia(m, f.masses);
  int zero = 0;
  for (int k = 0; k < 3; ++k) {  // moments ascending, constants descending
    const bool vanishing = in.moments[k] < moment_min();
    zero += vanishing;
    t.rotational_constants[k] = vanishing ? 0.0 : rot_unit_hz() / in.moments[k] * 1e-9;
  }
  if (zero == 1) {  // linear: B of the two equal moments
    const double B = t.rotational_constants[1] * 1e9;
    const double q_rot = kBoltzmann * T / (symmetry_number * kPlanck * B);
    t.s_rot = R * (1 + std::log(q_rot));
    t.e_rot = R * T;
    t.cv += R;
  } else if (zero == 0) {
    const double ABC = t.rotational_constants[0] * t.rotational_constants[1] * t.rotational_constants[2] * 1e27;
    const double q_rot = std::pow(kBoltzmann * T / kPlanck, 1.5) * std::sqrt(kPi) / (symmetry_number * std::sqrt(ABC));
    t.s_rot = R * (1.5 + std::log(q_rot));
    t.e_rot = 1.5 * R * T;
    t.cv += 1.5 * R;
  }
  // quasi-RRHO: Grimme's entropy, Li/Head-Gordon's energy, the same weight (pyscf.hessian.thermo.thermo)
  t.qrrho_entropy = o.qrrho_entropy, t.qrrho_enthalpy = o.qrrho_enthalpy;
  const bool qrrho = o.qrrho_entropy || o.qrrho_enthalpy;
  double bav = o.qrrho_bav;
  if (bav == 0)  // one third of the trace of the inertia tensor: (2/3) sum m r^2, kg m^2
    bav = (in.moments[0] + in.moments[1] + in.moments[2]) / 3 * kAmu * kBohr * kBohr;
  if (qrrho) t.qrrho_freq0 = o.qrrho_freq0;
  if (o.qrrho_entropy) t.qrrho_bav = bav;
  // vibrations: the real frequencies
  for (double nu : f.frequencies) {
    if (!(nu > 0)) continue;
    const double theta = nu * 100 * kLight * kPlanck / kBoltzmann;  // vibrational temperature, K
    const double rt = theta / T, e = std::exp(-rt);
    const double s_ho = R * (rt * e / (1 - e) - std::log(1 - e)), e_ho = R * theta * (0.5 + e / (1 - e));
    const double wq = qrrho ? 1 / (1 + std::pow(o.qrrho_freq0 / nu, 4)) : 1.0;
    t.zpe += 0.5 * R * theta;
    if (o.qrrho_entropy) {  // the free rotor of the same frequency, its moment damped towards B_av
      double mu = kPlanck / (8 * kPi * kPi * nu * 100 * kLight);
      mu = mu * bav / (mu + bav);
      const double s_fr = R * (0.5 + 0.5 * std::log(8 * kPi * kPi * kPi * mu * kBoltzmann * T / (kPlanck * kPlanck)));
      t.s_vib += wq * s_ho + (1 - wq) * s_fr;
    } else {
      t.s_vib += s_ho;
    }
    t.e_vib += o.qrrho_enthalpy ? wq * e_ho + (1 - wq) * 0.5 * R * T : e_ho;
    t.cv += R * e * rt * rt / ((1 - e) * (1 - e));
  }
  t.u = energy + t.e_trans + t.e_rot + t.e_vib;
  t.h = t.u + R * T;
  t.s = t.s_elec + t.s_trans + t.s_rot + t.s_vib;
  t.g = t.h - T * t.s;
  return t;
}

Thermo thermo(const Molecule& m, const Frequencies& f, double energy, double T, double p, int symmetry_number) {
  ThermoOptions o;
  o.temperature = T, o.pressure = p, o.symmetry_number = symmetry_number;
  return thermo(m, f, energy, o);
}

}  // namespace dusk
