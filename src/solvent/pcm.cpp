// Polarisable continuum models (C-PCM, IEF-PCM, COSMO) with the switching/Gaussian (SWIG) surface of Lange and Herbert,
// J. Chem. Phys. 133, 244111 (2010), following pyscf's solvent/pcm.py and solvent/grad/pcm.py (2.15.1) formula by formula,
// so that energies and gradients agree to rounding. Notation (docs/pcm.md):
//   surface point i of atom a(i): s_i = X_a + R_a u_i (u_i a Lebedev direction, also the normal n_i), weight w_i = 4 pi w_leb,
//   Gaussian exponent zeta_i = XI(n) / (R_a sqrt(w_i)), switching function F_i = prod_{J != a} h((|s_i - X_J| - R_in,J) / R_sw,J),
//   area A_i = w_i R_a^2 F_i; points with w_i F_i <= 1e-16 are dropped.
//   phi_z(r) = erf(z r) / r, the potential of a unit Gaussian charge of exponent z^2 (two of them: z_ij = z_i z_j / sqrt(z_i^2 + z_j^2)).
//   S_ij = phi_zij(|s_i - s_j|), S_ii = zeta_i sqrt(2/pi) / F_i;  D_ij = -n_j.(s_i - s_j) phi'_zij(r) / r, D_ii = -zeta_i sqrt(2/pi) / (2 R_i).
//   C-PCM / COSMO: K = S, R = -f I.  IEF-PCM: K = S - f/(2 pi) D A S, R = -f (I - D A / (2 pi)) (A diagonal).
//   V_i = sum_b Z_b phi_zi(|X_b - s_i|) - sum_mn D_mn (mn|g_i)  (g_i the unit Gaussian charge at s_i)
//   E = 1/2 V.M V, M = (K^-1 R + R^T K^-T) / 2;  q_sym = M V;  F = dE/dD = -sum_i q_sym,i (mn|g_i).
// The integrals (mn|g_i) are three-centre Coulomb integrals with an auxiliary basis of s Gaussians at the points (bite's
// contraction drivers; nothing is stored), the gradient their derivative (coulomb_3c_gradient, the point moves with its atom).
#include "solvent/pcm.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <bite/basis_io.hpp>
#include <bite/density_fitting.hpp>
#include <bite/derivatives.hpp>

#include "core/blas.hpp"
#include "core/linalg.hpp"
#include "dft/grid.hpp"

namespace dusk {
namespace {

constexpr double kPi = 3.14159265358979323846;

// pyscf.data.radii.VDW in angstrom (Bondi; 1.999999 where pyscf has no radius), H set to 1.1 as pyscf's modified_Bondi;
// index = atomic number, 0 (ghost) .. 103
constexpr double kBondi[] = {
    1.999999, 1.1,      1.4,      1.82,     1.53,     1.92,     1.7,      1.55,     1.52,     1.47,     1.54,     2.27,
    1.73,     1.84,     2.1,      1.8,      1.8,      1.75,     1.88,     2.75,     2.31,     1.999999, 1.999999, 1.999999,
    1.999999, 1.999999, 1.999999, 1.999999, 1.63,     1.4,      1.39,     1.87,     2.11,     1.85,     1.9,      1.85,
    2.02,     3.03,     2.49,     1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.63,     1.72,
    1.58,     1.93,     2.17,     2.06,     2.06,     1.98,     2.16,     3.43,     2.49,     1.999999, 1.999999, 1.999999,
    1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999,
    1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.75,     1.66,     1.55,     1.96,     2.02,
    2.07,     1.97,     2.02,     2.2,      3.48,     2.83,     1.999999, 1.999999, 1.999999, 1.86,     1.999999, 1.999999,
    1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999, 1.999999};
constexpr int kMaxZ = (int)(sizeof kBondi / sizeof kBondi[0]) - 1;

// pyscf.solvent.pcm.XI for the Lebedev rules DUSK has
double xi_constant(int n) {
  switch (n) {
    case 50: return 4.89250673295;
    case 110: return 4.90101060987;
    case 194: return 4.90337644248;
    case 302: return 4.90498088169;
    case 434: return 4.90567349080;
    case 1454: return 4.90721023869;
    default:
      throw std::invalid_argument("Solvent::lebedev_points = " + std::to_string(n) + ": use 50, 110, 194, 302, 434 or 1454");
  }
}

// static dielectric constants of pyscf.solvent._solvent_data.solvent_db (the Minnesota solvent descriptors)
struct SolventEntry {
  const char* name;
  double eps;
};
constexpr SolventEntry kSolvents[] = {
    {"1,2-dichloroethane", 10.125}, {"1,4-dioxane", 2.2099},     {"1-butanol", 17.332},          {"1-octanol", 9.8629},
    {"2-propanol", 19.264},         {"acetone", 20.493},         {"acetonitrile", 35.688},       {"aniline", 6.8882},
    {"benzene", 2.2706},            {"carbon disulfide", 2.6105}, {"carbon tetrachloride", 2.228}, {"chlorobenzene", 5.6968},
    {"chloroform", 4.7113},         {"cyclohexane", 2.0165},     {"dichloromethane", 8.93},      {"diethylether", 4.24},
    {"dimethylsulfoxide", 46.826},  {"ethanol", 24.852},         {"ethyl acetate", 5.9867},      {"formamide", 108.94},
    {"methanol", 32.613},           {"n,n-dimethylformamide", 37.219}, {"n-heptane", 1.9113},    {"n-hexane", 1.8819},
    {"nitrobenzene", 34.809},       {"nitromethane", 36.562},    {"pyridine", 12.978},           {"tetrahydrofuran", 7.4257},
    {"toluene", 2.3741},            {"water", 78.3553}};
// abbreviations and other spellings (normalised) -> table name
constexpr std::pair<const char*, const char*> kAliases[] = {
    {"dmso", "dimethylsulfoxide"},     {"dmf", "n,n-dimethylformamide"}, {"dimethylformamide", "n,n-dimethylformamide"},
    {"thf", "tetrahydrofuran"},        {"dcm", "dichloromethane"},       {"mecn", "acetonitrile"},
    {"meoh", "methanol"},              {"etoh", "ethanol"},              {"hexane", "n-hexane"},
    {"heptane", "n-heptane"},          {"octanol", "1-octanol"},         {"butanol", "1-butanol"},
    {"isopropanol", "2-propanol"},     {"dioxane", "1,4-dioxane"},       {"ether", "diethylether"},
    {"ccl4", "carbon tetrachloride"},  {"cs2", "carbon disulfide"},      {"ethylethanoate", "ethyl acetate"},
    {"chcl3", "chloroform"},           {"h2o", "water"}};

std::string normalised(const std::string& s) {
  std::string out;
  for (char c : s)
    if (c != ' ' && c != '-' && c != ',' && c != '_') out += (char)std::tolower((unsigned char)c);
  return out;
}

// switching function h(x) of pyscf (Lange-Herbert eq. 3.19 as corrected there) and its derivative
double h_switch(double x) { return x < 0 ? 0.0 : x > 1 ? 1.0 : x * x * x * (10.0 - 15.0 * x + 6.0 * x * x); }
double dh_switch(double x) { return (x < 0 || x > 1) ? 0.0 : 30.0 * x * x - 60.0 * x * x * x + 30.0 * x * x * x * x; }

// phi_z(r) = erf(z r) / r and its first two derivatives in r
double phi(double z, double r) { return std::erf(z * r) / r; }
double dphi(double z, double r) {
  const double x = z * r;
  return 2.0 * z / std::sqrt(kPi) * std::exp(-x * x) / r - std::erf(x) / (r * r);
}
double d2phi(double z, double r) {
  const double x = z * r, e = std::exp(-x * x), c = 4.0 * z / std::sqrt(kPi);
  return -c * z * z * e - c * e / (r * r) + 2.0 * std::erf(x) / (r * r * r);
}

struct Surface {
  std::size_t n = 0;
  std::vector<std::array<double, 3>> p, nrm;
  std::vector<int> atom;
  std::vector<double> zeta, F, R, A;
  // d ln F_i / d X_atom = sum of the entries [off[i], off[i + 1]) of (datom, dvec)
  std::vector<std::size_t> off{0};
  std::vector<int> datom;
  std::vector<std::array<double, 3>> dvec;
};

double radius_bohr(int Z, const Solvent& s) {
  if (Z < 0 || Z > kMaxZ) throw std::invalid_argument("PCM: no cavity radius for Z = " + std::to_string(Z));
  return (s.radii_scale * kBondi[Z] + s.probe_radius) * bite::bohr_per_angstrom;
}

Surface build_surface(const Molecule& mol, const Solvent& s) {
  const int ng = s.lebedev_points;
  const double XI = xi_constant(ng);
  if (!(s.radii_scale > 0) || !std::isfinite(s.radii_scale)) throw std::invalid_argument("Solvent::radii_scale must be > 0");
  if (!(s.probe_radius >= 0) || !std::isfinite(s.probe_radius)) throw std::invalid_argument("Solvent::probe_radius must be >= 0");
  const std::vector<double> leb = dft::lebedev(ng);  // x y z w, sum w = 1
  const std::size_t nat = mol.atoms.size();
  std::vector<double> R(nat), Rsw(nat), Rin(nat);
  for (std::size_t a = 0; a < nat; ++a) {
    R[a] = radius_bohr(mol.atoms[a].Z, s);
    Rsw[a] = R[a] * std::sqrt(14.0 / ng);
    const double alpha = 0.5 + R[a] / Rsw[a] - std::sqrt((R[a] / Rsw[a]) * (R[a] / Rsw[a]) - 1.0 / 28);
    Rin[a] = R[a] - alpha * Rsw[a];
  }
  Surface S;
  std::vector<std::pair<int, std::array<double, 3>>> ent;
  for (std::size_t a = 0; a < nat; ++a) {
    const auto& X = mol.atoms[a].position;
    for (int k = 0; k < ng; ++k) {
      const std::array<double, 3> u = {leb[4 * k], leb[4 * k + 1], leb[4 * k + 2]};
      const double w = leb[4 * k + 3] * 4.0 * kPi;
      std::array<double, 3> pt;
      for (int c = 0; c < 3; ++c) pt[c] = R[a] * u[c] + X[c];
      double F = 1.0;
      std::array<double, 3> sum = {0, 0, 0};
      ent.clear();
      for (std::size_t J = 0; J < nat; ++J) {
        if (J == a) continue;
        const auto& Y = mol.atoms[J].position;
        const std::array<double, 3> d = {pt[0] - Y[0], pt[1] - Y[1], pt[2] - Y[2]};
        const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        double x = (r - Rin[J]) / Rsw[J];
        if (x < 1e-8) x = 0.0;
        const double f = h_switch(x);
        F *= f;
        if (f > 0 && x > 0 && x < 1) {  // d ln f_iJ / d s_i = h'(x) / (f r R_sw) (s_i - X_J); X_J gets the opposite
          const double c = dh_switch(x) / (f * r * Rsw[J]);
          std::array<double, 3> t;
          for (int m = 0; m < 3; ++m) t[m] = c * d[m], sum[m] += t[m];
          ent.push_back({(int)J, {-t[0], -t[1], -t[2]}});
        }
      }
      if (!(w * F > 1e-16)) continue;
      S.p.push_back(pt);
      S.nrm.push_back(u);
      S.atom.push_back((int)a);
      S.zeta.push_back(XI / (R[a] * std::sqrt(w)));
      S.F.push_back(F);
      S.R.push_back(R[a]);
      S.A.push_back(w * R[a] * R[a] * F);
      ent.push_back({(int)a, sum});  // the point moves with its own atom
      for (const auto& [J, v] : ent) S.datom.push_back(J), S.dvec.push_back(v);
      S.off.push_back(S.datom.size());
    }
  }
  S.n = S.p.size();
  return S;
}

double dist(const std::array<double, 3>& a, const std::array<double, 3>& b, std::array<double, 3>& d) {
  for (int c = 0; c < 3; ++c) d[c] = a[c] - b[c];
  return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}

class PCMTerm final : public Perturbation {
 public:
  PCMTerm(const Molecule& mol, const bite::Basis& basis, const Options& opt, const Solvent& s)
      : mol_(&mol), basis_(&basis), opt_(&opt), model_(s.model), eps_(solvent_eps(s)), surf_(build_surface(mol, s)),
        aux_(make_aux(surf_, basis.angular())) {
    if (surf_.n == 0) throw std::invalid_argument("PCM: the cavity surface has no points");
    const bool inf = std::isinf(eps_);
    f_ = model_ == SolventModel::CPCM ? (inf ? 1.0 : (eps_ - 1) / eps_)
       : model_ == SolventModel::COSMO ? (inf ? 1.0 : (eps_ - 1) / (eps_ + 0.5))
                                       : (inf ? 1.0 : (eps_ - 1) / (eps_ + 1));
    Matrix S, Dm, K, Rm;
    matrices(S, Dm, K, Rm);
    const Matrix X = la::gemm(inverse(K), false, Rm, false);  // K^-1 R
    const std::size_t n = surf_.n;
    M_ = Matrix(n, n);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) M_(i, j) = 0.5 * (X(i, j) + X(j, i));
  }

  double evaluate(const Matrix& D, Matrix& F) override {
    std::vector<double> v = nuclear_potential(), ve = electron_potential(D);
    for (std::size_t i = 0; i < surf_.n; ++i) v[i] -= ve[i];
    const std::vector<double> qs = times_M(v);
    double e = 0;
    for (std::size_t i = 0; i < surf_.n; ++i) e += qs[i] * v[i];
    fock(qs, F);
    return 0.5 * e;
  }

  bool response(const Matrix&, const Matrix& dD, Matrix& F1) override {
    std::vector<double> v = electron_potential(dD);
    for (double& x : v) x = -x;
    fock(times_M(v), F1);
    return true;
  }

  // dE = q_sym.dV + 1/2 [y^T dR V - y^T dK q], y = K^-T V, q = K^-1 R V (pyscf grad_nuc + grad_qv + grad_solver)
  bool nuclear_gradient(const Matrix& D, Matrix& g) override {
    const std::size_t n = surf_.n, nat = mol_->atoms.size();
    std::vector<double> v = nuclear_potential(), ve = electron_potential(D);
    for (std::size_t i = 0; i < n; ++i) v[i] -= ve[i];
    const std::vector<double> qs = times_M(v);
    Matrix S, Dm, K, Rm;
    matrices(S, Dm, K, Rm);
    const Matrix Ki = inverse(K);
    std::vector<double> Rv(n, 0.0), q(n, 0.0), y(n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) Rv[i] += Rm(i, j) * v[j];
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) q[i] += Ki(i, j) * Rv[j], y[j] += Ki(i, j) * v[i];

    // the electrons: -q_sym . dV_e, with the AO centres and the points (moving with their atoms)
    {
      std::vector<double> c(n), t(3 * nat, 0.0);
      for (std::size_t i = 0; i < n; ++i) c[i] = -qs[i];
      bite::coulomb_3c_gradient(*basis_, aux_, D.a.data(), c.data(), (int)nat, t.data(), exec());
      for (std::size_t k = 0; k < t.size(); ++k) g.a[k] += t[k];
    }
    // the nuclei: q_sym . dV_n
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t b = 0; b < nat; ++b) {
        std::array<double, 3> d;
        const double r = dist(mol_->atoms[b].position, surf_.p[i], d);
        const double s = qs[i] * mol_->z_eff(b) * dphi(surf_.zeta[i], r) / r;
        for (int c = 0; c < 3; ++c) g(b, c) += s * d[c], g(surf_.atom[i], c) -= s * d[c];
      }
    // the surface: 1/2 y^T dR V - 1/2 y^T dK q
    contract_dS(y, q, S, -0.5, g);
    if (model_ == SolventModel::IEFPCM) {
      const double c = f_ / (4 * kPi);
      std::vector<double> Dty(n, 0.0), Sq(n, 0.0), Av(n), ASq(n), w1(n), w2(n), ADty(n);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) Dty[j] += Dm(i, j) * y[i], Sq[i] += S(i, j) * q[j];
      for (std::size_t j = 0; j < n; ++j) {
        Av[j] = surf_.A[j] * v[j], ASq[j] = surf_.A[j] * Sq[j], ADty[j] = surf_.A[j] * Dty[j];
        w1[j] = Dty[j] * v[j], w2[j] = Dty[j] * Sq[j];
      }
      contract_dD(y, Av, c, g);   // dR = f/(2 pi) d(D A)
      contract_dA(w1, c, g);
      contract_dD(y, ASq, c, g);  // dK = dS - f/(2 pi) [d(D A) S + D A dS]
      contract_dA(w2, c, g);
      contract_dS(ADty, q, S, c, g);
    }
    return true;
  }

 private:
  static bite::Basis make_aux(const Surface& s, bite::Angular ang) {
    std::vector<bite::Shell> sh(s.n);
    for (std::size_t i = 0; i < s.n; ++i) {
      const double a = s.zeta[i] * s.zeta[i];
      // unit charge: (a/pi)^(3/2) exp(-a r^2); Raw spherical s functions carry Y_00 = 1/sqrt(4 pi)
      const double c = std::pow(a / kPi, 1.5) * (ang == bite::Angular::Spherical ? std::sqrt(4 * kPi) : 1.0);
      sh[i].l = 0;
      sh[i].center = s.p[i];
      sh[i].exponents = {a};
      sh[i].coefficients = {c};
      sh[i].atom = s.atom[i];
    }
    return bite::Basis(std::move(sh), ang, bite::Normalization::Raw);
  }

  bite::ExecOptions exec() const {
    bite::ExecOptions e;
    e.nthreads = opt_->threads;
    return e;
  }

  // S, D (IEF-PCM only), K and R of the model
  void matrices(Matrix& S, Matrix& Dm, Matrix& K, Matrix& Rm) const {
    const std::size_t n = surf_.n;
    const double s2p = std::sqrt(2.0 / kPi);
    const bool ief = model_ == SolventModel::IEFPCM;
    S = Matrix(n, n);
    if (ief) Dm = Matrix(n, n);
    for (std::size_t i = 0; i < n; ++i) {
      const double zi = surf_.zeta[i];
      S(i, i) = zi * s2p / surf_.F[i];
      if (ief) Dm(i, i) = -zi * s2p / (2.0 * surf_.R[i]);
      for (std::size_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double zj = surf_.zeta[j], z = zi * zj / std::sqrt(zi * zi + zj * zj);
        std::array<double, 3> d;
        const double r = dist(surf_.p[i], surf_.p[j], d);
        S(i, j) = phi(z, r);
        if (ief) {
          const auto& nj = surf_.nrm[j];
          Dm(i, j) = -(nj[0] * d[0] + nj[1] * d[1] + nj[2] * d[2]) * dphi(z, r) / r;
        }
      }
    }
    Rm = Matrix(n, n);
    if (!ief) {
      K = S;
      for (std::size_t i = 0; i < n; ++i) Rm(i, i) = -f_;
      return;
    }
    Matrix DA = Dm;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) DA(i, j) *= surf_.A[j];
    K = la::gemm(DA, false, S, false);
    for (std::size_t k = 0; k < n * n; ++k) K.a[k] = S.a[k] - f_ / (2 * kPi) * K.a[k];
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) Rm(i, j) = -f_ * ((i == j ? 1.0 : 0.0) - DA(i, j) / (2 * kPi));
  }

  static Matrix inverse(const Matrix& K) {
    const std::size_t n = K.rows;
    Matrix I(n, n);
    for (std::size_t i = 0; i < n; ++i) I(i, i) = 1.0;
    if (blas::gesv((int)n, K.a.data(), I.a.data()) != 0) throw std::runtime_error("PCM: the surface matrix K is singular");
    return I;
  }

  std::vector<double> times_M(const std::vector<double>& v) const {
    const std::size_t n = surf_.n;
    std::vector<double> out(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      double s = 0;
      for (std::size_t j = 0; j < n; ++j) s += M_(i, j) * v[j];
      out[i] = s;
    }
    return out;
  }

  std::vector<double> nuclear_potential() const {
    std::vector<double> v(surf_.n, 0.0);
    for (std::size_t i = 0; i < surf_.n; ++i)
      for (std::size_t b = 0; b < mol_->atoms.size(); ++b) {
        std::array<double, 3> d;
        v[i] += mol_->z_eff(b) * phi(surf_.zeta[i], dist(mol_->atoms[b].position, surf_.p[i], d));
      }
    return v;
  }

  std::vector<double> electron_potential(const Matrix& D) const {  // sum_mn D_mn (mn|g_i), positive
    std::vector<double> ve(surf_.n);
    bite::contract_3c_density(*basis_, aux_, bite::FitMetric::Coulomb, 1, D.a.data(), ve.data(), exec());
    return ve;
  }

  void fock(const std::vector<double>& qs, Matrix& F) const {  // F = -sum_i q_i (mn|g_i)
    const std::size_t nbf = basis_->nbf();
    std::vector<double> c(qs.size());
    for (std::size_t i = 0; i < qs.size(); ++i) c[i] = -qs[i];
    F = Matrix(nbf, nbf);
    bite::contract_3c_coefficients(*basis_, aux_, bite::FitMetric::Coulomb, 1, c.data(), F.a.data(), exec());
  }

  // g += c * d ln F_j / dX (F_j: switching function of point j)
  void add_dlnF(std::size_t j, double c, Matrix& g) const {
    for (std::size_t k = surf_.off[j]; k < surf_.off[j + 1]; ++k)
      for (int x = 0; x < 3; ++x) g(surf_.datom[k], x) += c * surf_.dvec[k][x];
  }
  // g += scale * sum_ij a_i b_j dS_ij
  void contract_dS(const std::vector<double>& a, const std::vector<double>& b, const Matrix& S, double scale, Matrix& g) const {
    const std::size_t n = surf_.n;
    for (std::size_t i = 0; i < n; ++i) {
      const double zi = surf_.zeta[i];
      std::array<double, 3> gi = {0, 0, 0};
      for (std::size_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double zj = surf_.zeta[j], z = zi * zj / std::sqrt(zi * zi + zj * zj);
        std::array<double, 3> d;
        const double r = dist(surf_.p[i], surf_.p[j], d), s = scale * a[i] * b[j] * dphi(z, r) / r;
        for (int c = 0; c < 3; ++c) gi[c] += s * d[c], g(surf_.atom[j], c) -= s * d[c];
      }
      for (int c = 0; c < 3; ++c) g(surf_.atom[i], c) += gi[c];
      add_dlnF(i, -scale * a[i] * b[i] * S(i, i), g);  // dS_ii = -S_ii d ln F_i
    }
  }
  // g += scale * sum_{i != j} a_i b_j dD_ij;  D_ij = -(n_j.d) G(r), G = phi'/r, d = s_i - s_j
  void contract_dD(const std::vector<double>& a, const std::vector<double>& b, double scale, Matrix& g) const {
    const std::size_t n = surf_.n;
    for (std::size_t i = 0; i < n; ++i) {
      const double zi = surf_.zeta[i];
      for (std::size_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double zj = surf_.zeta[j], z = zi * zj / std::sqrt(zi * zi + zj * zj);
        std::array<double, 3> d;
        const double r = dist(surf_.p[i], surf_.p[j], d);
        const auto& nj = surf_.nrm[j];
        const double nd = nj[0] * d[0] + nj[1] * d[1] + nj[2] * d[2];
        const double G = dphi(z, r) / r, Gp = d2phi(z, r) / r - dphi(z, r) / (r * r);
        const double s = scale * a[i] * b[j];
        for (int c = 0; c < 3; ++c) {
          const double t = -s * (nj[c] * G + nd * Gp * d[c] / r);
          g(surf_.atom[i], c) += t, g(surf_.atom[j], c) -= t;
        }
      }
    }
  }
  // g += scale * sum_j c_j dA_j, dA_j = A_j d ln F_j
  void contract_dA(const std::vector<double>& c, double scale, Matrix& g) const {
    for (std::size_t j = 0; j < surf_.n; ++j) add_dlnF(j, scale * c[j] * surf_.A[j], g);
  }

  const Molecule* mol_;
  const bite::Basis* basis_;
  const Options* opt_;
  SolventModel model_;
  double eps_, f_ = 0;
  Surface surf_;
  bite::Basis aux_;
  Matrix M_;
};

}  // namespace

double solvent_epsilon(const std::string& name) {
  std::string key = normalised(name);
  for (const auto& [alias, canon] : kAliases)
    if (key == alias) key = normalised(canon);
  for (const auto& e : kSolvents)
    if (normalised(e.name) == key) return e.eps;
  std::string known;
  for (const auto& e : kSolvents) known += std::string(known.empty() ? "" : ", ") + e.name;
  throw std::invalid_argument("unknown solvent '" + name + "' (known: " + known + "; or give Solvent::eps)");
}

std::vector<std::string> solvent_names() {
  std::vector<std::string> out;
  for (const auto& e : kSolvents) out.push_back(e.name);
  std::sort(out.begin(), out.end());
  return out;
}

double solvent_eps(const Solvent& s) {
  if (!s.active()) throw std::invalid_argument("Solvent: no name and no eps (no solvent)");
  const double eps = s.eps != 0.0 ? s.eps : solvent_epsilon(s.name);
  if (!(eps > 1)) throw std::invalid_argument("Solvent::eps must be > 1 (or infinite), got " + std::to_string(eps));
  if (!s.name.empty()) solvent_epsilon(s.name);  // a misspelt name is an error even when eps is given
  return eps;
}

PCMSurface pcm_surface(const Molecule& mol, const Solvent& s) {
  const Surface S = build_surface(mol, s);
  PCMSurface out;
  out.points = S.p;
  out.normals = S.nrm;
  out.atom = S.atom;
  out.area = S.A;
  return out;
}

std::shared_ptr<Perturbation> make_pcm(const Molecule& mol, const bite::Basis& basis, const Options& opt, const Solvent& s) {
  return std::make_shared<PCMTerm>(mol, basis, opt, s);
}

std::shared_ptr<Perturbation> pcm(const SCF& scf, const Solvent& s) {
  return make_pcm(scf.molecule(), scf.basis(), scf.options(), s);
}

}  // namespace dusk
