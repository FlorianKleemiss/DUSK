#include "core/symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

#include <omp.h>

#include <bite/grid.hpp>

namespace dusk {
namespace {

using V3 = std::array<double, 3>;
using M3 = std::array<double, 9>;

double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
V3 mul(const M3& R, const V3& v) {
  V3 r{};
  for (int i = 0; i < 3; ++i) r[i] = R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2];
  return r;
}

// rows: the orthonormal frame of a and b
M3 frame(const V3& a, const V3& b, double sign) {
  const double la = std::sqrt(dot(a, a));
  const V3 e1{a[0] / la, a[1] / la, a[2] / la};
  const double p = dot(e1, b);
  V3 e2{b[0] - p * e1[0], b[1] - p * e1[1], b[2] - p * e1[2]};
  const double lb = std::sqrt(dot(e2, e2));
  for (double& x : e2) x /= lb;
  const V3 e3 = cross(e1, e2);
  return {e1[0], e1[1], e1[2], e2[0], e2[1], e2[2], sign * e3[0], sign * e3[1], sign * e3[2]};
}

// inverse transpose of a 3 x 3 matrix
M3 inverse_transpose(const M3& m) {
  const V3 a{m[0], m[1], m[2]}, b{m[3], m[4], m[5]}, c{m[6], m[7], m[8]};
  const V3 x = cross(b, c), y = cross(c, a), z = cross(a, b);
  const double d = dot(a, x);
  M3 r;
  for (int k = 0; k < 3; ++k) r[k] = x[k] / d, r[3 + k] = y[k] / d, r[6 + k] = z[k] / d;
  return r;
}

// the nearest orthogonal matrix (Newton iteration for the polar factor)
M3 orthogonal(M3 m) {
  for (int it = 0; it < 50; ++it) {
    const M3 t = inverse_transpose(m);
    double d = 0;
    for (int k = 0; k < 9; ++k) {
      const double v = 0.5 * (m[k] + t[k]);
      d = std::max(d, std::abs(v - m[k])), m[k] = v;
    }
    if (d < 1e-15) break;
  }
  return m;
}

}  // namespace

std::shared_ptr<const Symmetry> find_symmetry(const Molecule& mol, double tol) {
  const std::size_t na = mol.atoms.size();
  if (na < 3) return nullptr;
  V3 o{};
  for (const auto& a : mol.atoms)
    for (int x = 0; x < 3; ++x) o[x] += a.position[x] / (double)na;
  std::vector<V3> c(na);
  std::vector<double> r(na);
  for (std::size_t i = 0; i < na; ++i) {
    for (int x = 0; x < 3; ++x) c[i][x] = mol.atoms[i].position[x] - o[x];
    r[i] = std::sqrt(dot(c[i], c[i]));
  }
  const auto kind = [&](std::size_t i) { return std::pair<int, int>(mol.atoms[i].Z, i < mol.ncore.size() ? mol.ncore[i] : 0); };
  const auto like = [&](std::size_t i, std::size_t j) { return kind(i) == kind(j) && std::abs(r[i] - r[j]) < 2 * tol; };
  // two atoms fix an operation (and its product with the reflection in their plane): of the smallest classes, far from
  // the centre and from each other's direction
  std::vector<std::size_t> cls(na, 0);
  for (std::size_t i = 0; i < na; ++i)
    for (std::size_t j = 0; j < na; ++j) cls[i] += like(i, j);
  std::size_t a = na, b = na;
  for (std::size_t i = 0; i < na; ++i)
    if (r[i] > 1.0 && (a == na || cls[i] < cls[a] || (cls[i] == cls[a] && r[i] > r[a]))) a = i;
  if (a == na) return nullptr;
  for (std::size_t i = 0; i < na; ++i) {
    const V3 x = cross(c[a], c[i]);
    if (std::sqrt(dot(x, x)) > 0.5 * r[a] && (b == na || cls[i] < cls[b])) b = i;
  }
  if (b == na) return nullptr;  // linear
  auto S = std::make_shared<Symmetry>();
  const auto try_op = [&](M3 R) {
    std::vector<int> im(na);
    for (int pass = 0; pass < 2; ++pass) {
      const double t = pass ? tol : 10 * tol;
      std::vector<char> used(na, 0);
      for (std::size_t i = 0; i < na; ++i) {
        const V3 p = mul(R, c[i]);
        std::size_t best = na;
        double db = t * t;
        for (std::size_t j = 0; j < na; ++j) {
          const double d2 = (p[0] - c[j][0]) * (p[0] - c[j][0]) + (p[1] - c[j][1]) * (p[1] - c[j][1]) + (p[2] - c[j][2]) * (p[2] - c[j][2]);
          if (d2 < db && kind(i) == kind(j)) db = d2, best = j;
        }
        if (best == na || used[best]) return;
        used[best] = 1, im[i] = (int)best;
      }
      if (pass) break;
      // best fit over all atoms: the polar factor of (sum c' c^T + e R) (sum c c^T + e 1)^-1, e for planar molecules
      M3 H{}, M{};
      for (std::size_t i = 0; i < na; ++i)
        for (int x = 0; x < 3; ++x)
          for (int y = 0; y < 3; ++y) H[3 * x + y] += c[(std::size_t)im[i]][x] * c[i][y], M[3 * x + y] += c[i][x] * c[i][y];
      const double e = 1e-3 * (M[0] + M[4] + M[8]);
      for (int k = 0; k < 9; ++k) H[k] += e * R[k];
      for (int k = 0; k < 9; k += 4) M[k] += e;
      const M3 Mi = inverse_transpose(M);  // symmetric
      M3 A{};
      for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y)
          for (int z = 0; z < 3; ++z) A[3 * x + y] += H[3 * x + z] * Mi[3 * z + y];
      R = orthogonal(A);
      // Only operations that map the octahedral angular grids onto themselves, made exact (coordinates of a crystal carry
      // their rounding): the energy is then that of the run without symmetry. With the others it is that of a grid
      // turned with each atom, and its error is that of fewer independent points: benzene def2-SVP in seven
      // orientations, D6h in full: HF with COSX spreads over 3.3e-4 Eh instead of 1.6e-4, PBE 1.2e-5 instead of 3.6e-6.
      // ponytail: a threefold or a tilted axis is lost; turn the grid of all atoms with the group's axes to keep it
      for (int k = 0; k < 9; ++k) {
        const double q = std::round(R[k]);
        if (std::abs(R[k] - q) > 1e-4) return;
        R[k] = q;
      }
    }
    for (const auto& q : S->image)
      if (q == im) {  // the same permutation: the same operation, but for the reflection in the plane of a planar molecule
        const M3& Q = S->rot[(std::size_t)(&q - S->image.data())];
        double d = 0;
        for (int k = 0; k < 9; ++k) d = std::max(d, std::abs(Q[k] - R[k]));
        if (d < 1e-2) return;
      }
    S->rot.push_back(R), S->image.push_back(im);
  };
  try_op({1, 0, 0, 0, 1, 0, 0, 0, 1});
  const double ab = dot(c[a], c[b]);
  for (std::size_t i = 0; i < na; ++i) {
    if (!like(a, i)) continue;
    for (std::size_t j = 0; j < na; ++j) {
      if (j == i || !like(b, j) || std::abs(dot(c[i], c[j]) - ab) > 4 * tol * (r[a] + r[b])) continue;
      for (double s : {1.0, -1.0}) {
        const M3 F = frame(c[a], c[b], 1.0), G = frame(c[i], c[j], s);
        M3 R{};
        for (int x = 0; x < 3; ++x)
          for (int y = 0; y < 3; ++y)
            for (int k = 0; k < 3; ++k) R[3 * x + y] += G[3 * k + x] * F[3 * k + y];
        try_op(R);
      }
    }
  }
  const std::size_t h = S->order();
  if (h < 2) return nullptr;
  // closed under multiplication
  for (std::size_t g = 0; g < h; ++g)
    for (std::size_t k = 0; k < h; ++k) {
      M3 P{};
      for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y)
          for (int z = 0; z < 3; ++z) P[3 * x + y] += S->rot[g][3 * x + z] * S->rot[k][3 * z + y];
      bool found = false;
      for (std::size_t q = 0; q < h && !found; ++q) {
        double d = 0;
        for (int x = 0; x < 9; ++x) d = std::max(d, std::abs(P[x] - S->rot[q][x]));
        found = d < 1e-2;
      }
      if (!found) return nullptr;
    }
  // one atom per orbit, each the one nearest to those chosen before: a compact part of the molecule
  S->orbit.assign(na, 0);
  std::vector<char> done(na, 0);
  std::vector<double> dist(na, 1e300);
  std::size_t next = 0;
  while (next < na) {
    std::vector<int> orb;
    for (std::size_t g = 0; g < h; ++g) orb.push_back(S->image[g][next]);
    std::sort(orb.begin(), orb.end());
    orb.erase(std::unique(orb.begin(), orb.end()), orb.end());
    for (int i : orb) done[(std::size_t)i] = 1;
    S->orbit[next] = (int)orb.size();
    std::size_t best = na;
    for (std::size_t i = 0; i < na; ++i) {
      if (done[i]) continue;
      const V3 d{c[i][0] - c[next][0], c[i][1] - c[next][1], c[i][2] - c[next][2]};
      dist[i] = std::min(dist[i], dot(d, d));
      if (best == na || dist[i] < dist[best]) best = i;
    }
    next = best;
  }
  return S;
}

bool symmetrise(Molecule& mol) {
  const auto s = find_symmetry(mol);
  if (!s) return false;
  const std::size_t na = mol.atoms.size(), h = s->order();
  V3 o{};
  for (const auto& a : mol.atoms)
    for (int x = 0; x < 3; ++x) o[x] += a.position[x] / (double)na;
  std::vector<V3> p(na, o);
  bool moved = false;
  for (std::size_t i = 0; i < na; ++i) {
    for (std::size_t g = 0; g < h; ++g)
      for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y) p[i][x] += s->rot[g][3 * y + x] * (mol.atoms[(std::size_t)s->image[g][i]].position[y] - o[y]) / (double)h;
    for (int x = 0; x < 3; ++x) moved |= std::abs(p[i][x] - mol.atoms[i].position[x]) > 1e-13;
  }
  for (std::size_t i = 0; moved && i < na; ++i) mol.atoms[i].position = p[i];
  return moved;
}

SymmetryMap::SymmetryMap(const bite::Basis& basis, std::shared_ptr<const Symmetry> group) : group_(std::move(group)), n_(basis.nbf()) {
  const std::size_t ns = basis.nshell(), h = group_->order(), na = group_->orbit.size();
  std::vector<std::vector<std::size_t>> of(na);
  int lmax = 0;
  for (std::size_t s = 0; s < ns; ++s) {
    const bite::ShellView v = basis.shell(s);
    if (v.atom < 0 || (std::size_t)v.atom >= na) throw std::invalid_argument("SymmetryMap: shell without an atom");
    of[(std::size_t)v.atom].push_back(s);
    sh_.push_back({v.offset, v.l, v.ncontr, v.nfunc_per_contr});
    lmax = std::max(lmax, v.l);
  }
  to_.assign(h, std::vector<std::size_t>(ns)), from_ = to_;
  for (std::size_t g = 0; g < h; ++g)
    for (std::size_t A = 0; A < na; ++A) {
      const auto &p = of[A], &q = of[(std::size_t)group_->image[g][A]];
      bool same = p.size() == q.size();
      for (std::size_t k = 0; same && k < p.size(); ++k) {
        const bite::ShellView x = basis.shell(p[k]), y = basis.shell(q[k]);
        same = x.l == y.l && x.nprim == y.nprim && x.ncontr == y.ncontr && std::equal(x.exps, x.exps + x.nprim, y.exps) &&
               std::equal(x.coefs, x.coefs + x.nprim * x.ncontr, y.coefs);
        to_[g][p[k]] = q[k], from_[g][q[k]] = p[k];
      }
      if (!same) throw std::invalid_argument("SymmetryMap: atoms " + std::to_string(A) + " and " +
                                             std::to_string(group_->image[g][A]) + " are equivalent but carry different shells");
    }
  // D from the functions themselves, in whatever order and normalisation the basis has: (g chi_m)(r) = chi_m(R^T r) at
  // more points than functions, least squares
  rep_.assign(h, std::vector<std::vector<double>>((std::size_t)lmax + 1));
  for (int l = 0; l <= lmax; ++l) {
    bite::Shell sh;
    sh.l = l, sh.exponents = {0.5}, sh.coefficients = {1.0};
    const bite::Basis one({sh}, basis.angular());
    const std::size_t m = one.nbf(), np = 4 * m + 8;
    std::vector<double> pts(3 * np), rp(3 * np), X(np * m), Y(np * m);
    for (std::size_t k = 0; k < np; ++k) {  // Fibonacci sphere
      const double z = 1 - (2.0 * (double)k + 1) / (double)np, p = 2.399963229728653 * (double)k, s = std::sqrt(1 - z * z);
      pts[3 * k] = s * std::cos(p), pts[3 * k + 1] = s * std::sin(p), pts[3 * k + 2] = z;
    }
    bite::ao_values(one, np, pts.data(), 0, X.data());
    for (std::size_t g = 0; g < h; ++g) {
      const M3& R = group_->rot[g];
      for (std::size_t k = 0; k < np; ++k)
        for (int x = 0; x < 3; ++x) rp[3 * k + x] = R[x] * pts[3 * k] + R[3 + x] * pts[3 * k + 1] + R[6 + x] * pts[3 * k + 2];
      bite::ao_values(one, np, rp.data(), 0, Y.data());
      // (X^T X) D = X^T Y, Gauss-Jordan with pivots
      std::vector<double> A(m * 2 * m, 0.0);
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < m; ++j)
          for (std::size_t k = 0; k < np; ++k) A[i * 2 * m + j] += X[k * m + i] * X[k * m + j], A[i * 2 * m + m + j] += X[k * m + i] * Y[k * m + j];
      for (std::size_t i = 0; i < m; ++i) {
        std::size_t p = i;
        for (std::size_t j = i + 1; j < m; ++j)
          if (std::abs(A[j * 2 * m + i]) > std::abs(A[p * 2 * m + i])) p = j;
        if (p != i) std::swap_ranges(&A[p * 2 * m], &A[p * 2 * m] + 2 * m, &A[i * 2 * m]);
        const double f = 1 / A[i * 2 * m + i];
        for (std::size_t j = 0; j < 2 * m; ++j) A[i * 2 * m + j] *= f;
        for (std::size_t q = 0; q < m; ++q) {
          const double e = A[q * 2 * m + i];
          if (q != i && e != 0)
            for (std::size_t j = 0; j < 2 * m; ++j) A[q * 2 * m + j] -= e * A[i * 2 * m + j];
        }
      }
      std::vector<double>& D = rep_[g][(std::size_t)l];
      D.resize(m * m);
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < m; ++j) {
          const double v = A[i * 2 * m + m + j], q = std::round(v);
          D[i * m + j] = std::abs(v - q) < 1e-13 ? q : v;
        }
    }
  }
}

void SymmetryMap::average(Matrix& m, int threads) const {
  const std::size_t ns = sh_.size(), h = order();
  if (m.rows != n_ || m.cols != n_) throw std::invalid_argument("SymmetryMap::average: matrix of another basis");
  Matrix out(n_, n_);
#pragma omp parallel num_threads(threads > 0 ? threads : omp_get_max_threads())
  {
    std::vector<double> t;
#pragma omp for schedule(dynamic, 8)
    for (std::ptrdiff_t ii = 0; ii < (std::ptrdiff_t)ns; ++ii) {
      const Sh& si = sh_[(std::size_t)ii];
      const std::size_t ni = (std::size_t)si.nf;
      for (std::size_t g = 0; g < h; ++g) {
        const std::size_t oi = sh_[from_[g][(std::size_t)ii]].offset;
        const double* Di = rep(g, si.l);
        for (int k = 0; k < si.nc; ++k) {
          t.assign(ni * n_, 0.0);
          for (std::size_t x = 0; x < ni; ++x)
            for (std::size_t y = 0; y < ni; ++y) {
              const double d = Di[x * ni + y], *s = &m.a[(oi + (std::size_t)k * ni + y) * n_];
              if (d != 0)
                for (std::size_t q = 0; q < n_; ++q) t[x * n_ + q] += d * s[q];
            }
          for (std::size_t j = 0; j < ns; ++j) {
            const Sh& sj = sh_[j];
            const std::size_t nj = (std::size_t)sj.nf, oj = sh_[from_[g][j]].offset;
            const double* Dj = rep(g, sj.l);
            for (int q = 0; q < sj.nc; ++q)
              for (std::size_t x = 0; x < ni; ++x) {
                double* o = &out.a[(si.offset + (std::size_t)k * ni + x) * n_ + sj.offset + (std::size_t)q * nj];
                const double* s = &t[x * n_ + oj + (std::size_t)q * nj];
                for (std::size_t u = 0; u < nj; ++u) {
                  double v = 0;
                  for (std::size_t w = 0; w < nj; ++w) v += Dj[u * nj + w] * s[w];
                  o[u] += v;
                }
              }
          }
        }
      }
      for (std::size_t x = si.offset * n_; x < (si.offset + ni * (std::size_t)si.nc) * n_; ++x) out.a[x] /= (double)h;
    }
  }
  m = std::move(out);
}

void SymmetryMap::average(double* v) const {
  std::vector<double> out(n_, 0.0);
  for (std::size_t g = 0; g < order(); ++g)
    for (std::size_t s = 0; s < sh_.size(); ++s) {
      const Sh& t = sh_[to_[g][s]];
      const std::size_t m = (std::size_t)t.nf;
      const double* D = rep(g, t.l);
      for (std::size_t k = 0; k < (std::size_t)t.nc; ++k)
        for (std::size_t x = 0; x < m; ++x)
          for (std::size_t y = 0; y < m; ++y) out[t.offset + k * m + x] += D[x * m + y] * v[sh_[s].offset + k * m + y];
    }
  for (std::size_t i = 0; i < n_; ++i) v[i] = out[i] / (double)order();
}

std::vector<int> SymmetryMap::pair_orbits() const {
  const std::size_t ns = sh_.size();
  std::vector<int> w(ns * (ns + 1) / 2, -1);
  const auto at = [](std::size_t i, std::size_t j) { return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i; };
  std::vector<std::size_t> orb;
  for (std::size_t i = 0; i < ns; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      if (w[at(i, j)] >= 0) continue;
      orb.clear();
      for (std::size_t g = 0; g < order(); ++g) orb.push_back(at(to_[g][i], to_[g][j]));
      std::sort(orb.begin(), orb.end());
      orb.erase(std::unique(orb.begin(), orb.end()), orb.end());
      for (std::size_t p : orb) w[p] = 0;
      w[at(i, j)] = (int)orb.size();
    }
  return w;
}

}  // namespace dusk
