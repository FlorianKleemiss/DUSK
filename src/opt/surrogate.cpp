// Gaussian process on energies and gradients in inverse distances. With d = phi - phi', J = d phi / d x, s = d.d / l^2 and the
// kernel f(s):
//   cov(E, E')   = f
//   cov(E, g')   = -2 f' J'^T d / l^2
//   cov(g, g')   = -2 f' J^T J' / l^2 - 4 f'' (J^T d)(J'^T d)^T / l^4
// all times one variance, which has a closed form at the maximum of the likelihood.
#include "opt/surrogate.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "core/blas.hpp"
#include "opt/internals.hpp"

namespace dusk::opt {
namespace {
using Vec = std::vector<double>;
// noise of energies and gradients in units of the variance (about 0.1 hartree^2): 3e-6 hartree, 1e-5 hartree/bohr
constexpr double kNoiseE = 1e-10, kNoiseG = 1e-9;
// hartree^2: points around minima alone tell nothing about the barrier between them, but their likelihood is that of a flat
// surface
constexpr double kVarianceMin = 0.1;
constexpr double kMean = 100;           // variance of the unknown mean energy
constexpr double kLength = 1.5;
constexpr std::size_t kRows = 2500, kPoints = 40;  // size of the model: energies and gradient components, at least so many points

/// The Matern 5/2 kernel: f, -2 f' and 4 f'' at s
struct Kernel {
  double f, a, b;
  explicit Kernel(double s) {
    const double t = std::sqrt(5 * s), e = std::exp(-t);
    f = (1 + t + t * t / 3) * e, a = 5.0 / 3 * (1 + t) * e, b = 25.0 / 3 * e;
  }
};
double dotv(const double* a, const double* b, std::size_t n) {
  double s = 0;
  for (std::size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
/// Cholesky factor in the lower triangle (row-major); false: not positive definite
bool cholesky(Matrix& A) {
  const int n = (int)A.rows;
  int info = 0;
  DUSK_LAPACK(dpotrf)("U", &n, A.data(), &n, &info);
  return info == 0;
}
/// L^-1 b and, if both, L^-T of that
void solve(const Matrix& L, Vec& b, bool both) {
  const int n = (int)L.rows;
  cblas_dtrsv(CblasRowMajor, CblasLower, CblasNoTrans, CblasNonUnit, n, L.data(), n, b.data(), 1);
  if (both) cblas_dtrsv(CblasRowMajor, CblasLower, CblasTrans, CblasNonUnit, n, L.data(), n, b.data(), 1);
}
}  // namespace

Surrogate::Surrogate(const std::vector<int>& Z) : n3_(3 * Z.size()) {
  if (Z.size() < 2) throw std::invalid_argument("a reaction path needs at least two atoms");
  for (int i = 0; i < (int)Z.size(); ++i)
    for (int j = 0; j < i; ++j) pairs_.push_back({i, j, covalent_radius(Z[i]) + covalent_radius(Z[j])});
}

Vec Surrogate::phi(const Vec& x) const {
  Vec p(pairs_.size());
  for (std::size_t k = 0; k < p.size(); ++k) {
    const double *a = &x[3 * pairs_[k].i], *b = &x[3 * pairs_[k].j];
    const double u[3] = {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    p[k] = pairs_[k].r0 / std::max(std::sqrt(dotv(u, u, 3)), 1e-3);
  }
  return p;
}

static void derivative(const std::vector<double>& x, int i, int j, double phi, double r0, double* v) {
  const double f = -phi * phi * phi / (r0 * r0);  // d(r0 / r) / dx_i = -r0 u / r^3
  for (int k = 0; k < 3; ++k) v[k] = f * (x[3 * i + k] - x[3 * j + k]);
}

void Surrogate::add(const Vec& x, double energy, const Vec& g) {
  Vec p = phi(x), dp(3 * pairs_.size());
  for (std::size_t k = 0; k < pairs_.size(); ++k) derivative(x, pairs_[k].i, pairs_[k].j, p[k], pairs_[k].r0, &dp[3 * k]);
  x_.push_back(x), g_.push_back(g), e_.push_back(energy), phi_.push_back(std::move(p)), dphi_.push_back(std::move(dp));
}

void Surrogate::jt(std::size_t a, const double* d, double* v) const {
  std::fill_n(v, n3_, 0.0);
  const double* q = dphi_[a].data();
  for (std::size_t k = 0; k < pairs_.size(); ++k)
    for (int c = 0; c < 3; ++c) v[3 * pairs_[k].i + c] += d[k] * q[3 * k + c], v[3 * pairs_[k].j + c] -= d[k] * q[3 * k + c];
}

// order: the energies, then the gradients point by point
Matrix Surrogate::covariance(const std::vector<std::size_t>& use_) const {
  const std::size_t m = use_.size(), n = m * (1 + n3_), np = pairs_.size();
  Matrix K(n, n);
  constexpr double l2 = kLength * kLength;
#pragma omp parallel for schedule(dynamic, 1)
  for (std::ptrdiff_t aa = 0; aa < (std::ptrdiff_t)m; ++aa) {
    const std::size_t a = (std::size_t)aa, ia = use_[a];
    Vec d(np), va(n3_), vb(n3_), S(n3_ * n3_);
    for (std::size_t b = 0; b <= a; ++b) {
      const std::size_t ib = use_[b];
      double s = 0;
      for (std::size_t k = 0; k < np; ++k) d[k] = phi_[ia][k] - phi_[ib][k], s += d[k] * d[k];
      const Kernel q(s / l2);
      jt(ia, d.data(), va.data()), jt(ib, d.data(), vb.data());
      K(a, b) = q.f + kMean;
      for (std::size_t c = 0; c < n3_; ++c) {
        K(m + b * n3_ + c, a) = q.a * vb[c] / l2;   // cov(g_b, E_a)
        K(m + a * n3_ + c, b) = -q.a * va[c] / l2;  // cov(g_a, E_b)
      }
      std::fill(S.begin(), S.end(), 0.0);
      const double *qa = dphi_[ia].data(), *qb = dphi_[ib].data();
      for (std::size_t k = 0; k < np; ++k) {
        const std::size_t i = 3 * (std::size_t)pairs_[k].i, j = 3 * (std::size_t)pairs_[k].j;
        for (int c = 0; c < 3; ++c)
          for (int e = 0; e < 3; ++e) {
            const double t = qa[3 * k + c] * qb[3 * k + e];
            S[(i + c) * n3_ + i + e] += t, S[(j + c) * n3_ + j + e] += t, S[(i + c) * n3_ + j + e] -= t, S[(j + c) * n3_ + i + e] -= t;
          }
      }
      for (std::size_t c = 0; c < n3_; ++c) {
        double* row = &K(m + a * n3_ + c, m + b * n3_);
        for (std::size_t e = 0; e < n3_; ++e) row[e] = (q.a * S[c * n3_ + e] - q.b * va[c] * vb[e] / l2) / l2;
      }
    }
  }
  for (std::size_t a = 0; a < n; ++a) K(a, a) += a < m ? kNoiseE : kNoiseG;
  return K;
}

void Surrogate::fit(const std::vector<Vec>& focus) {
  if (x_.empty()) throw std::logic_error("Surrogate::fit: no data");
  State& t = state_[(std::size_t)slot_];
  t.use.resize(x_.size());
  for (std::size_t a = 0; a < x_.size(); ++a) t.use[a] = a;
  const std::size_t most = std::max({kRows / (1 + n3_), kPoints, focus.size() + 10});
  if (x_.size() > most && !focus.empty()) {
    Vec far(x_.size(), std::numeric_limits<double>::infinity());
    for (const Vec& f : focus) {
      const Vec p = phi(f);
      for (std::size_t a = 0; a < x_.size(); ++a) {
        double d = 0;
        for (std::size_t k = 0; k < p.size(); ++k) d += (p[k] - phi_[a][k]) * (p[k] - phi_[a][k]);
        far[a] = std::min(far[a], d);
      }
    }
    std::stable_sort(t.use.begin(), t.use.end(), [&](std::size_t a, std::size_t b) { return far[a] < far[b]; });
    t.use.resize(most);
    std::sort(t.use.begin(), t.use.end());
  }
  const std::size_t m = t.use.size();
  t.L = covariance(t.use);
  if (!cholesky(t.L)) throw std::runtime_error("reaction path: the covariance of the model is not positive definite");
  Vec c(m * (1 + n3_));
  for (std::size_t a = 0; a < m; ++a) {
    c[a] = e_[t.use[a]] - e_[0];
    std::copy(g_[t.use[a]].begin(), g_[t.use[a]].end(), &c[m + a * n3_]);
  }
  Vec z = c;
  solve(t.L, z, false);
  t.variance = std::max(dotv(z.data(), z.data(), z.size()) / (double)z.size(), kVarianceMin);
  solve(t.L, c, true);
  t.alpha.assign(c.begin(), c.begin() + (std::ptrdiff_t)m);
  t.w.assign(m, Vec(pairs_.size()));
  for (std::size_t a = 0; a < m; ++a) {
    const double *b = &c[m + a * n3_], *q = dphi_[t.use[a]].data();
    for (std::size_t k = 0; k < pairs_.size(); ++k) {
      double s = 0;
      for (int e = 0; e < 3; ++e) s += q[3 * k + e] * (b[3 * pairs_[k].i + e] - b[3 * pairs_[k].j + e]);
      t.w[a][k] = s;
    }
  }
}

double Surrogate::energy(const Vec& x, Vec* g, double* sd) const {
  const State& t = state_[(std::size_t)slot_];
  const std::size_t m = t.alpha.size(), np = pairs_.size();
  constexpr double l2 = kLength * kLength;
  const Vec p = phi(x);
  Vec dg(g ? np : 0, 0.0), v(sd ? m * (1 + n3_) : 0), d(np);
  double E = e_[0];
  for (std::size_t a = 0; a < m; ++a) {
    double s = 0, u = 0;
    for (std::size_t k = 0; k < np; ++k) d[k] = p[k] - phi_[t.use[a]][k], s += d[k] * d[k], u += d[k] * t.w[a][k];
    const Kernel q(s / l2);
    const double c = q.a * t.alpha[a] + q.b * u / l2;
    E += (q.f + kMean) * t.alpha[a] + q.a * u / l2;
    if (g)
      for (std::size_t k = 0; k < np; ++k) dg[k] += (q.a * t.w[a][k] - d[k] * c) / l2;
    if (sd) {
      v[a] = q.f + kMean;
      jt(t.use[a], d.data(), &v[m + a * n3_]);
      for (std::size_t c3 = 0; c3 < n3_; ++c3) v[m + a * n3_ + c3] *= q.a / l2;
    }
  }
  if (g) {
    g->assign(n3_, 0.0);
    double q[3];
    for (std::size_t k = 0; k < np; ++k) {
      derivative(x, pairs_[k].i, pairs_[k].j, p[k], pairs_[k].r0, q);
      for (int c = 0; c < 3; ++c) (*g)[3 * pairs_[k].i + c] += dg[k] * q[c], (*g)[3 * pairs_[k].j + c] -= dg[k] * q[c];
    }
  }
  if (sd) {
    solve(t.L, v, false);
    *sd = std::sqrt(t.variance * std::max(1 + kMean - dotv(v.data(), v.data(), v.size()), 0.0));
  }
  return E;
}

double Surrogate::correlation(const Vec& x, const Vec& y) const {
  const Vec p = phi(x), q = phi(y);
  double s = 0;
  for (std::size_t k = 0; k < p.size(); ++k) s += (p[k] - q[k]) * (p[k] - q[k]);
  return Kernel(s / (kLength * kLength)).f;
}

double Surrogate::difference(const Vec& x, const Vec& y) const {
  const Vec p = phi(x), q = phi(y);
  double m = 0;
  for (std::size_t k = 0; k < p.size(); ++k) m = std::max(m, std::abs(p[k] - q[k]));
  return m;
}

}  // namespace dusk::opt
