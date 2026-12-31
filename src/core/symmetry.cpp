#include "core/symmetry.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include <bite/grid.hpp>

#include "core/linalg.hpp"
#include "core/omp_exceptions.hpp"
#include "dft/grid.hpp"

namespace dusk {
namespace {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<double, 9>;
constexpr Mat3 kUnit{1, 0, 0, 0, 1, 0, 0, 0, 1};
// bohr, an atom and the image it stands for: larger misfits put the overlap matrix above the limit of SCF::run (1e-10)
constexpr double kMisfit = 1e-10;

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }
Vec3 unit(const Vec3& a) {
  const double n = norm(a);
  return {a[0] / n, a[1] / n, a[2] / n};
}
Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
Vec3 mv(const Mat3& W, const Vec3& r) {
  return {W[0] * r[0] + W[1] * r[1] + W[2] * r[2], W[3] * r[0] + W[4] * r[1] + W[5] * r[2],
          W[6] * r[0] + W[7] * r[1] + W[8] * r[2]};
}
Mat3 mm(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) C[3 * i + j] += A[3 * i + k] * B[3 * k + j];
  return C;
}
Mat3 transpose(const Mat3& A) { return {A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]}; }
Vec3 moved_by(const SymmetryOperation& op, const Vec3& r) {
  const Vec3 x = mv(op.W, r);
  return {x[0] + op.t[0], x[1] + op.t[1], x[2] + op.t[2]};
}
double det(const Mat3& A) {
  return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
}
double max_diff(const Mat3& A, const Mat3& B) {
  double m = 0;
  for (int i = 0; i < 9; ++i) m = std::max(m, std::abs(A[i] - B[i]));
  return m;
}
/// The orthogonal matrix nearest to A (polar factor), by Newton's iteration X <- (X + X^-T) / 2
Mat3 polar(Mat3 X) {
  for (int it = 0; it < 30; ++it) {
    const double d = det(X);
    const Mat3 cof{X[4] * X[8] - X[5] * X[7], X[5] * X[6] - X[3] * X[8], X[3] * X[7] - X[4] * X[6],
                   X[2] * X[7] - X[1] * X[8], X[0] * X[8] - X[2] * X[6], X[1] * X[6] - X[0] * X[7],
                   X[1] * X[5] - X[2] * X[4], X[2] * X[3] - X[0] * X[5], X[0] * X[4] - X[1] * X[3]};
    Mat3 Y;
    for (int i = 0; i < 9; ++i) Y[i] = 0.5 * (X[i] + cof[i] / d);
    const double step = max_diff(X, Y);
    X = Y;
    if (step < 1e-15) break;
  }
  return X;
}

int core_of(const Molecule& m, std::size_t i) { return i < m.ncore.size() ? m.ncore[i] : 0; }
bool same_kind(const Molecule& m, std::size_t i, std::size_t j) {
  return m.atoms[i].Z == m.atoms[j].Z && core_of(m, i) == core_of(m, j);
}
/// The nearest atom (at r) of the kind of atom i within `limit` of x, or r.size(); `dist` receives the distance
std::size_t nearest(const Molecule& m, const std::vector<Vec3>& r, std::size_t i, const Vec3& x, double limit,
                    double* dist = nullptr) {
  std::size_t best = r.size();
  double dbest = limit;
  for (std::size_t j = 0; j < r.size(); ++j) {
    if (!same_kind(m, i, j)) continue;
    const double d = norm(sub(x, r[j]));
    if (d <= dbest) dbest = d, best = j;
  }
  if (dist) *dist = dbest;
  return best;
}
std::vector<Vec3> positions_of(const Molecule& m) {
  std::vector<Vec3> r;
  for (const auto& a : m.atoms) r.push_back(a.position);
  return r;
}
/// A symmetry-invariant centre: weights that depend on the element only (Z + 1, so that ghost atoms count too)
Vec3 centre_of(const Molecule& m) {
  Vec3 c{};
  double sum = 0;
  for (const auto& a : m.atoms) {
    for (int k = 0; k < 3; ++k) c[k] += (a.Z + 1) * a.position[k];
    sum += a.Z + 1;
  }
  for (int k = 0; k < 3; ++k) c[k] /= sum;
  return c;
}

/// The orthogonal matrix with determinant s that best maps x onto y; x must not all lie on one line. Horn's quaternion fit
/// (as best_rotation in hessian.cpp; an improper one is minus the rotation onto -y): linear in the covariance, so nearly
/// linear molecules keep the rotation about their axis
Mat3 fit(const std::vector<Vec3>& x, const std::vector<Vec3>& y, double s) {
  Mat3 M{};
  for (std::size_t a = 0; a < x.size(); ++a)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) M[3 * i + j] += x[a][i] * s * y[a][j];
  Matrix N(4, 4);
  N(0, 0) = M[0] + M[4] + M[8], N(1, 1) = M[0] - M[4] - M[8], N(2, 2) = M[4] - M[0] - M[8], N(3, 3) = M[8] - M[0] - M[4];
  N(0, 1) = N(1, 0) = M[5] - M[7], N(0, 2) = N(2, 0) = M[6] - M[2], N(0, 3) = N(3, 0) = M[1] - M[3];
  N(1, 2) = N(2, 1) = M[1] + M[3], N(1, 3) = N(3, 1) = M[2] + M[6], N(2, 3) = N(3, 2) = M[5] + M[7];
  std::vector<double> w;
  const Matrix V = la::eigh(N, w);
  const double q = V(0, 3), a = V(1, 3), b = V(2, 3), c = V(3, 3);
  Mat3 W{q * q + a * a - b * b - c * c, 2 * (a * b - q * c), 2 * (a * c + q * b),
         2 * (a * b + q * c), q * q - a * a + b * b - c * c, 2 * (b * c - q * a),
         2 * (a * c - q * b), 2 * (b * c + q * a), q * q - a * a - b * b + c * c};
  for (double& v : W) v *= s;
  return polar(W);
}

std::string sci(double v) {
  char b[32];
  std::snprintf(b, sizeof b, "%.2e", v);
  return b;
}

}  // namespace

std::vector<SymmetryOperation> detect_symmetry(const Molecule& m, double tolerance) {
  if (m.atoms.empty()) throw std::invalid_argument("detect_symmetry: no atoms");
  if (!(tolerance > 0) || !std::isfinite(tolerance))
    throw std::invalid_argument("detect_symmetry: the tolerance must be positive");
  const std::size_t n = m.atoms.size();
  const Vec3 c = centre_of(m);
  std::vector<Vec3> r = positions_of(m);
  for (auto& x : r) x = sub(x, c);
  std::vector<SymmetryOperation> ops;
  auto add = [&](const Mat3& W) { ops.push_back({W, sub(c, mv(W, c))}); };

  if (n == 1) {  // Oh: the signed permutation matrices, identity first
    std::array<int, 3> p{0, 1, 2};
    do {
      for (int signs = 0; signs < 8; ++signs) {
        Mat3 W{};
        for (int i = 0; i < 3; ++i) W[3 * i + p[i]] = (signs >> i) & 1 ? -1.0 : 1.0;
        add(W);
      }
    } while (std::next_permutation(p.begin(), p.end()));
    return ops;
  }

  Matrix S(3, 3);
  for (const auto& x : r)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) S(i, j) += x[i] * x[j];
  std::vector<double> ew;
  const Matrix V = la::eigh(S, ew);
  const Vec3 axis{V(0, 2), V(1, 2), V(2, 2)};
  if (std::all_of(r.begin(), r.end(), [&](const Vec3& x) { return norm(cross(x, axis)) <= tolerance; })) {
    const Vec3 e1 = unit(cross(axis, std::abs(axis[0]) < 0.6 ? Vec3{1, 0, 0} : Vec3{0, 1, 0})), e2 = cross(axis, e1);
    std::vector<int> hit(n, 0);
    bool inversion = true;
    for (std::size_t i = 0; i < n && inversion; ++i) {
      const std::size_t j = nearest(m, r, i, {-r[i][0], -r[i][1], -r[i][2]}, 2 * tolerance);
      inversion = j != n && !hit[j]++;
    }
    for (double inv : {1.0, -1.0}) {
      if (inv < 0 && !inversion) break;
      for (double mirror : {1.0, -1.0})
        for (int k = 0; k < 4; ++k) {
          const double cs = k == 0 ? 1 : k == 2 ? -1 : 0, sn = k == 1 ? 1 : k == 3 ? -1 : 0;
          const double R[2][2] = {{cs, -mirror * sn}, {sn, mirror * cs}};
          Mat3 W;
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
              W[3 * i + j] = inv * (axis[i] * axis[j] + e1[i] * (R[0][0] * e1[j] + R[0][1] * e2[j]) +
                                    e2[i] * (R[1][0] * e1[j] + R[1][1] * e2[j]));
          add(W);
        }
    }
    ops[0] = {kUnit, {0, 0, 0}};  // exact, not the rounded sum of the axis projectors
    return ops;
  }

  // As rotational_symmetry_number (src/hessian/hessian.cpp): every operation is fixed by the images of two atoms a, b
  // that are not collinear with the centre, and by its determinant.
  auto candidates = [&](std::size_t i) {
    std::vector<std::size_t> k;
    for (std::size_t j = 0; j < n; ++j)
      if (same_kind(m, i, j) && std::abs(norm(r[j]) - norm(r[i])) <= 2 * tolerance) k.push_back(j);
    return k;
  };
  double rmax = 0;
  for (const auto& x : r) rmax = std::max(rmax, norm(x));
  std::size_t a = n, b = n;
  std::vector<std::size_t> ca, cb;
  for (std::size_t i = 0; i < n; ++i) {
    if (norm(r[i]) < 0.5 * rmax) continue;
    auto k = candidates(i);
    if (a == n || k.size() < ca.size() || (k.size() == ca.size() && norm(r[i]) > norm(r[a]))) a = i, ca = std::move(k);
  }
  const Vec3 ua = unit(r[a]);
  auto off = [](const Vec3& x, const Vec3& u) { return norm(cross(x, u)); };
  double dmax = 0;
  for (const auto& x : r) dmax = std::max(dmax, off(x, ua));
  for (std::size_t i = 0; i < n; ++i) {
    if (off(r[i], ua) < 0.5 * dmax) continue;
    auto k = candidates(i);
    if (b == n || k.size() < cb.size() || (k.size() == cb.size() && off(r[i], ua) > off(r[b], ua)))
      b = i, cb = std::move(k);
  }
  const double ra = norm(r[a]), db = off(r[b], ua);
  auto frame = [](const Vec3& p, const Vec3& q) {  // columns: p, the part of q orthogonal to p, their cross product
    const Vec3 u = unit(p);
    const double d = dot(q, u);
    const Vec3 v = unit({q[0] - d * u[0], q[1] - d * u[1], q[2] - d * u[2]}), w = cross(u, v);
    return Mat3{u[0], v[0], w[0], u[1], v[1], w[1], u[2], v[2], w[2]};
  };
  const Mat3 Ft = transpose(frame(r[a], r[b]));
  // a planar molecule has two operations per permutation (they differ by the mirror in its plane)
  std::set<std::pair<std::vector<std::size_t>, int>> found;
  std::vector<std::size_t> perm(n);
  std::vector<Vec3> y(n);
  for (std::size_t a2 : ca)
    for (std::size_t b2 : cb) {
      if (a2 == b2) continue;
      const Vec3 ua2 = unit(r[a2]);
      if (std::abs(off(r[b2], ua2) - db) > 4 * tolerance) continue;
      if (std::abs(dot(r[b2], ua2) - dot(r[b], ua)) > 4 * tolerance) continue;
      for (int s : {1, -1}) {
        Mat3 G = frame(r[a2], r[b2]);
        for (int i = 0; i < 3; ++i) G[3 * i + 2] *= s;
        const Mat3 R = mm(G, Ft);
        std::vector<int> hit(n, 0);
        bool ok = true;
        for (std::size_t i = 0; i < n && ok; ++i) {
          const double limit = 2 * tolerance + 4 * tolerance * norm(r[i]) * (1 / ra + 1 / db);
          perm[i] = nearest(m, r, i, mv(R, r[i]), limit);
          ok = perm[i] != n && !hit[perm[i]]++;
        }
        if (!ok || found.count({perm, s})) continue;
        for (std::size_t i = 0; i < n; ++i) y[i] = r[perm[i]];
        const Mat3 W = fit(r, y, s);
        for (std::size_t i = 0; i < n && ok; ++i) ok = norm(sub(mv(W, r[i]), y[i])) <= tolerance;
        if (!ok) continue;
        found.insert({perm, s});
        add(W);
      }
    }
  if (ops.empty()) throw std::invalid_argument("detect_symmetry: two atoms coincide");
  for (std::size_t k = 0; k < ops.size(); ++k)
    if (det(ops[k].W) > 0 && max_diff(ops[k].W, kUnit) < max_diff(ops[0].W, kUnit)) std::swap(ops[0], ops[k]);
  ops[0] = {kUnit, {0, 0, 0}};
  return ops;
}

double symmetrise(Molecule& m, std::vector<SymmetryOperation>& ops) {
  const std::size_t h = ops.size(), n = m.atoms.size();
  auto fail = [](const std::string& what) { throw std::invalid_argument("symmetrise: " + what); };
  if (h == 0 || n == 0) fail("no operations or no atoms");
  const std::vector<Vec3> r = positions_of(m);
  // far above the noise of rounded cell parameters, far below any interatomic distance
  constexpr double kNear = 0.1;
  std::vector<std::vector<std::size_t>> image(h, std::vector<std::size_t>(n));
  for (std::size_t g = 0; g < h; ++g) {
    if (!(max_diff(mm(transpose(ops[g].W), ops[g].W), kUnit) <= kNear))
      fail("operation " + std::to_string(g) + " is not orthogonal");
    std::vector<int> hit(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t j = nearest(m, r, i, moved_by(ops[g], r[i]), kNear);
      if (j == n || hit[j]++)
        fail("operation " + std::to_string(g) + " does not permute the atoms (atom " + std::to_string(i) + ")");
      image[g][i] = j;
    }
  }
  const Vec3 c = centre_of(m);
  std::vector<std::vector<std::size_t>> table(h, std::vector<std::size_t>(h));  // table[g][a] = g a
  bool identity = false;
  for (std::size_t g = 0; g < h; ++g) {
    std::vector<int> hit(h, 0);
    for (std::size_t a = 0; a < h; ++a) {
      const Mat3 P = mm(ops[g].W, ops[a].W);
      const Vec3 gac = moved_by(ops[g], moved_by(ops[a], c));
      std::size_t k = 0;
      for (std::size_t j = 1; j < h; ++j)
        if (max_diff(ops[j].W, P) < max_diff(ops[k].W, P)) k = j;
      if (!(max_diff(ops[k].W, P) <= kNear && norm(sub(moved_by(ops[k], c), gac)) <= kNear) || hit[k]++)
        fail("the operations do not form a group (product of " + std::to_string(g) + " and " + std::to_string(a) + ")");
      for (std::size_t i = 0; i < n; ++i)
        if (image[g][image[a][i]] != image[k][i]) fail("the atom permutations do not form a group");
      table[g][a] = k;
    }
    identity = identity || max_diff(ops[g].W, kUnit) <= kNear;
  }
  if (!identity) fail("the identity is missing");

  std::vector<Mat3> W(h), next(h);
  for (std::size_t g = 0; g < h; ++g) W[g] = polar(ops[g].W);
  double closure = 0;
  for (int it = 0;; ++it) {
    closure = 0;
    for (std::size_t g = 0; g < h; ++g)
      for (std::size_t a = 0; a < h; ++a) closure = std::max(closure, max_diff(mm(W[g], W[a]), W[table[g][a]]));
    if (closure < 1e-14 || it == 30) break;
    for (std::size_t g = 0; g < h; ++g) {
      Mat3 sum{};
      for (std::size_t a = 0; a < h; ++a) {
        const Mat3 P = mm(W[table[g][a]], transpose(W[a]));
        for (int k = 0; k < 9; ++k) sum[k] += P[k] / static_cast<double>(h);
      }
      next[g] = polar(sum);
    }
    W = next;
  }
  if (!(closure <= 1e-12)) fail("the rotation matrices do not converge to a group, closure " + sci(closure));

  // the common fixed point: the group average of the images of the (invariant) centre
  Vec3 p{};
  for (std::size_t g = 0; g < h; ++g) {
    const Vec3 x = moved_by(ops[g], c);
    for (int k = 0; k < 3; ++k) p[k] += x[k] / static_cast<double>(h);
  }
  for (std::size_t g = 0; g < h; ++g) {
    if (max_diff(W[g], kUnit) < 1e-8) W[g] = kUnit;
    ops[g] = {W[g], sub(p, mv(W[g], p))};
  }
  double moved = 0;
  for (std::size_t i = 0; i < n; ++i) {
    Vec3 x{};  // average of g^-1 applied to the atom at g i
    for (std::size_t g = 0; g < h; ++g) {
      const Vec3 y = mv(transpose(W[g]), sub(r[image[g][i]], p));
      for (int k = 0; k < 3; ++k) x[k] += y[k] / static_cast<double>(h);
    }
    for (int k = 0; k < 3; ++k) x[k] += p[k];
    moved = std::max(moved, norm(sub(x, r[i])));
    m.atoms[i].position = x;
  }
  return moved;
}

std::vector<SymmetryOperation> find_symmetry(Molecule& m, double tolerance, double* shift) {
  if (shift) *shift = 0;
  for (double factor : {1.0, 2.0, 4.0, 8.0}) {
    auto ops = detect_symmetry(m, factor * tolerance);
    if (ops.size() == 1) break;  // a larger tolerance is for a set that is no group, not for finding more
    Molecule moved = m;
    try {
      const double d = symmetrise(moved, ops);
      m = std::move(moved);
      if (shift) *shift = d;
      return ops;
    } catch (const std::invalid_argument&) {}  // no group at this tolerance
  }
  return {{kUnit, {0, 0, 0}}};
}

SymmetryGroup::SymmetryGroup(std::vector<SymmetryOperation> ops, const Molecule& mol)
    : ops_(std::move(ops)), pos_(positions_of(mol)) {
  const std::size_t h = ops_.size(), n = pos_.size();
  auto fail = [](std::size_t g, const std::string& what, double residual) {
    throw std::invalid_argument("symmetry operation " + std::to_string(g) + ": " + what +
                                ", residual " + sci(residual));
  };
  bool identity = false;
  for (std::size_t g = 0; g < h; ++g) {
    const double e = max_diff(mm(transpose(ops_[g].W), ops_[g].W), kUnit);
    if (!(e <= 1e-10)) fail(g, "W is not orthogonal", e);
    identity = identity || (max_diff(ops_[g].W, kUnit) <= 1e-9 && norm(ops_[g].t) <= 1e-8);
  }
  if (!identity) throw std::invalid_argument("symmetry operations: the identity is missing");
  // the index of the operation (W, t), or h; `residual` receives the best miss
  auto find = [&](const Mat3& W, const Vec3& t, std::size_t from, double* residual) {
    double best = 1e300;
    for (std::size_t k = from; k < h; ++k) {
      const double dw = max_diff(ops_[k].W, W), dt = norm(sub(ops_[k].t, t));
      if (dw <= 1e-9 && dt <= 1e-8) return k;
      best = std::min(best, std::max(dw, dt));
    }
    if (residual) *residual = best;
    return h;
  };
  for (std::size_t g = 0; g < h; ++g) {
    if (find(ops_[g].W, ops_[g].t, g + 1, nullptr) != h) fail(g, "listed twice", 0);
    for (std::size_t a = 0; a < h; ++a) {
      double e = 0;
      if (find(mm(ops_[g].W, ops_[a].W), moved_by(ops_[g], ops_[a].t), 0, &e) == h)
        fail(g, "not closed, its product with operation " + std::to_string(a) + " is missing", e);
    }
  }
  image_.assign(h, std::vector<std::size_t>(n));
  for (std::size_t g = 0; g < h; ++g) {
    std::vector<int> hit(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      const Vec3 x = moved_by(ops_[g], pos_[i]);
      double d = 0;
      const std::size_t j = nearest(mol, pos_, i, x, kMisfit, &d);
      if (j == n) {
        nearest(mol, pos_, i, x, 1e300, &d);
        fail(g, "atom " + std::to_string(i) + " is not mapped onto an atom of its kind (symmetrise the coordinates first)", d);
      }
      if (hit[j]++) fail(g, "two atoms are mapped onto atom " + std::to_string(j), d);
      image_[g][i] = j;
    }
  }
  for (std::size_t i = 0; i < n; ++i) {
    std::set<std::size_t> orbit;
    for (std::size_t g = 0; g < h; ++g) orbit.insert(image_[g][i]);
    if (*orbit.begin() != i) continue;
    unique_.push_back(i);
    sizes_.push_back(orbit.size());
  }
}

bool same_operations(const SymmetryGroup& a, const SymmetryGroup& b) {
  return std::equal(a.ops().begin(), a.ops().end(), b.ops().begin(), b.ops().end(),
                    [](const SymmetryOperation& x, const SymmetryOperation& y) { return x.W == y.W && x.t == y.t; });
}

Matrix SymmetryGroup::project_gradient(const Matrix& g) const {
  const std::size_t h = ops_.size(), n = pos_.size();
  if (g.rows != n || g.cols != 3) throw std::invalid_argument("symmetry: the gradient does not fit the molecule");
  Matrix out(n, 3);
  for (std::size_t k = 0; k < h; ++k)
    for (std::size_t a = 0; a < n; ++a)
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) out(a, i) += ops_[k].W[3 * j + i] * g(image_[k][a], j) / static_cast<double>(h);
  return out;
}

std::vector<double> rotation_block(int l, const Mat3& W) {
  if (l < 0 || l > bite::max_angular_momentum) throw std::invalid_argument("rotation_block: l out of range");
  // (g f)(r) = f(W^-1 r), so D_nm = <S_n, S_m o W^-1> / <S_n, S_n> on the unit sphere; exact for degree 2 l <= 29
  const bite::Basis shell({bite::Shell{l, {0, 0, 0}, {1.0}, {1.0}, 1, -1}}, bite::Angular::Spherical);
  const std::vector<double> leb = dft::lebedev(302);
  const std::size_t np = leb.size() / 4, nf = 2 * static_cast<std::size_t>(l) + 1;
  std::vector<double> u(3 * np), v(3 * np), Su(np * nf), Sv(np * nf), D(nf * nf);
  const Mat3 Wt = transpose(W);
  for (std::size_t i = 0; i < np; ++i) {
    const Vec3 x{leb[4 * i], leb[4 * i + 1], leb[4 * i + 2]}, y = mv(Wt, x);
    for (int k = 0; k < 3; ++k) u[3 * i + k] = x[k], v[3 * i + k] = y[k];
  }
  bite::ao_values(shell, np, u.data(), 0, Su.data());
  bite::ao_values(shell, np, v.data(), 0, Sv.data());
  for (std::size_t n = 0; n < nf; ++n) {
    double norm2 = 0;
    for (std::size_t i = 0; i < np; ++i) norm2 += leb[4 * i + 3] * Su[i * nf + n] * Su[i * nf + n];
    for (std::size_t m = 0; m < nf; ++m) {
      double s = 0;
      for (std::size_t i = 0; i < np; ++i) s += leb[4 * i + 3] * Su[i * nf + n] * Sv[i * nf + m];
      D[n * nf + m] = s / norm2;
    }
  }
  return D;
}

BasisSymmetry::BasisSymmetry(const SymmetryGroup& group, const bite::Basis& basis) : nbf_(basis.nbf()) {
  if (basis.angular() != bite::Angular::Spherical)
    throw std::invalid_argument("symmetry: Cartesian basis sets are not supported");
  const std::size_t h = group.order(), ns = basis.nshell(), natom = group.positions().size();
  const auto in = basis.input_shells();
  std::vector<std::vector<std::size_t>> on_atom(natom);
  std::vector<std::size_t> place(ns);  // position within the atom's shells
  for (std::size_t s = 0; s < ns; ++s) {
    const int a = in[s].atom;
    if (a < 0 || static_cast<std::size_t>(a) >= natom)
      throw std::invalid_argument("symmetry: shell " + std::to_string(s) + " has no owner atom");
    if (!(norm(sub(in[s].center, group.positions()[a])) <= 1e-8))
      throw std::invalid_argument("symmetry: shell " + std::to_string(s) + " is not centred on atom " +
                                  std::to_string(a));
    place[s] = on_atom[a].size();
    on_atom[a].push_back(s);
    shells_.push_back({in[s].l, in[s].ncontr, basis.offset(s)});
  }
  image_.assign(h, std::vector<std::size_t>(ns));
  D_.assign(h, std::vector<std::vector<double>>(basis.max_l() + 1));
  for (std::size_t g = 0; g < h; ++g)
    for (std::size_t s = 0; s < ns; ++s) {
      const std::size_t a = in[s].atom, b = group.atom_image()[g][a];
      bool ok = on_atom[b].size() == on_atom[a].size();
      if (ok) {
        const std::size_t t = on_atom[b][place[s]];
        ok = in[t].l == in[s].l && in[t].ncontr == in[s].ncontr && in[t].exponents == in[s].exponents &&
             in[t].coefficients == in[s].coefficients;
        image_[g][s] = t;
      }
      if (!ok)
        throw std::invalid_argument("symmetry: atoms " + std::to_string(a) + " and " + std::to_string(b) +
                                    " are equivalent but carry different basis functions");
      auto& D = D_[g][in[s].l];
      if (D.empty()) D = rotation_block(in[s].l, group.ops()[g].W);
    }
  for (std::size_t s = 0; s < ns; ++s) {
    std::set<std::size_t> orbit;
    for (std::size_t g = 0; g < h; ++g) orbit.insert(image_[g][s]);
    if (*orbit.begin() != s) continue;
    unique_.push_back(s);
    sizes_.push_back(orbit.size());
  }
}

std::vector<std::size_t> BasisSymmetry::pair_orbits() const {
  const std::size_t ns = shells_.size();
  const auto at = [](std::size_t i, std::size_t j) { return i >= j ? i * (i + 1) / 2 + j : j * (j + 1) / 2 + i; };
  std::vector<std::size_t> w(ns * (ns + 1) / 2, 0);
  std::vector<bool> done(w.size(), false);
  for (std::size_t i = 0; i < ns; ++i)
    for (std::size_t j = 0; j <= i; ++j) {
      if (done[at(i, j)]) continue;
      for (const auto& g : image_) {
        const std::size_t p = at(g[i], g[j]);
        if (!done[p]) done[p] = true, ++w[at(i, j)];
      }
    }
  return w;
}

Matrix BasisSymmetry::average(const Matrix& X, int threads) const {
  if (X.rows != nbf_ || X.cols != nbf_) throw std::invalid_argument("symmetry: matrix does not fit the basis");
  bool symmetric = true;
  for (std::size_t i = 0; i < nbf_ && symmetric; ++i)
    for (std::size_t j = 0; j < i && symmetric; ++j) symmetric = X(i, j) == X(j, i);
  const std::size_t h = image_.size();
  const long ns = static_cast<long>(shells_.size());
  // The average is invariant, so its block row of shell s follows from that of the unique shell of its orbit by one
  // operation: only those rows A are averaged over the group. Every element of X enters A (a NaN reaches the output), and
  // every block of A and Y is written by one iteration only and summed in the same order (no thread dependence)
  std::vector<std::size_t> from(ns), by(ns);
  for (long s = 0; s < ns; ++s) {
    from[s] = s;
    for (std::size_t g = 0; g < h; ++g)
      if (image_[g][s] < from[s]) from[s] = image_[g][s];
    for (std::size_t g = h; g-- > 0;)
      if (image_[g][from[s]] == (std::size_t)s) by[s] = g;
  }
  std::vector<std::vector<std::size_t>> back(h, std::vector<std::size_t>(ns));
  for (std::size_t g = 0; g < h; ++g)
    for (long s = 0; s < ns; ++s) back[g][image_[g][s]] = s;
  Matrix A(nbf_, nbf_), Y(nbf_, nbf_);
  auto sandwich = [&](const Matrix& M, std::size_t i0, std::size_t j0, const Shell& P, const Shell& Q, std::size_t g, bool out,
                      std::vector<double>& tmp, std::vector<double>& acc) {  // D1^T M D2, out: D1 M D2^T
    const std::size_t f1 = 2 * P.l + 1, n1 = P.ncontr * f1, f2 = 2 * Q.l + 1, n2 = Q.ncontr * f2;
    const double *D1 = D_[g][P.l].data(), *D2 = D_[g][Q.l].data();
    tmp.assign(n1 * n2, 0.0);
    for (std::size_t i = 0; i < n1; ++i)
      for (std::size_t c = 0; c < n2; c += f2)
        for (std::size_t n = 0; n < f2; ++n) {
          const double x = M(i0 + i, j0 + c + n);
          for (std::size_t m = 0; m < f2; ++m) tmp[i * n2 + c + m] += x * (out ? D2[m * f2 + n] : D2[n * f2 + m]);
        }
    for (std::size_t c = 0; c < n1; c += f1)
      for (std::size_t n = 0; n < f1; ++n)
        for (std::size_t m = 0; m < f1; ++m) {
          const double d = out ? D1[m * f1 + n] : D1[n * f1 + m];
          for (std::size_t j = 0; j < n2; ++j) acc[(c + m) * n2 + j] += d * tmp[(c + n) * n2 + j];
        }
  };
  OmpExceptions guard;
  const int nt = threads > 0 ? threads : omp_get_max_threads();
  const long nu = static_cast<long>(unique_.size());
#pragma omp parallel for collapse(2) schedule(dynamic, 8) num_threads(nt)
  for (long u = 0; u < nu; ++u)
    for (long q = 0; q < ns; ++q)
      guard.run([&] {
        const Shell &P = shells_[unique_[u]], &Q = shells_[q];
        const std::size_t n1 = P.ncontr * (2 * P.l + 1), n2 = Q.ncontr * (2 * Q.l + 1);
        std::vector<double> acc(n1 * n2, 0.0), tmp;
        for (std::size_t g = 0; g < h; ++g)
          sandwich(X, shells_[image_[g][unique_[u]]].offset, shells_[image_[g][q]].offset, P, Q, g, false, tmp, acc);
        for (std::size_t i = 0; i < n1; ++i)
          for (std::size_t j = 0; j < n2; ++j) A(P.offset + i, Q.offset + j) = acc[i * n2 + j] / static_cast<double>(h);
      });
  guard.rethrow();
#pragma omp parallel for schedule(dynamic) num_threads(nt)
  for (long s = 0; s < ns; ++s)
    guard.run([&] {
      const Shell& P = shells_[s];
      const std::size_t n1 = P.ncontr * (2 * P.l + 1);
      std::vector<double> acc, tmp;
      for (long q = 0; q < (symmetric ? s + 1 : ns); ++q) {
        const Shell& Q = shells_[q];
        const std::size_t n2 = Q.ncontr * (2 * Q.l + 1);
        acc.assign(n1 * n2, 0.0);
        sandwich(A, shells_[from[s]].offset, shells_[back[by[s]][q]].offset, P, Q, by[s], true, tmp, acc);
        for (std::size_t i = 0; i < n1; ++i)
          for (std::size_t j = 0; j < n2; ++j) {
            double v = acc[i * n2 + j];
            if (symmetric && q == s) v = 0.5 * (v + acc[j * n2 + i]);
            Y(P.offset + i, Q.offset + j) = v;
            if (symmetric) Y(Q.offset + j, P.offset + i) = v;
          }
      }
    });
  guard.rethrow();
  return Y;
}

void BasisSymmetry::expand(double* v) const {
  std::vector<bool> done(shells_.size(), false);
  for (std::size_t u : unique_) {
    done[u] = true;
    const Shell& P = shells_[u];
    const std::size_t nf = 2 * P.l + 1;
    for (std::size_t g = 0; g < image_.size(); ++g) {
      const std::size_t s = image_[g][u];
      if (done[s]) continue;
      done[s] = true;
      const double* D = D_[g][P.l].data();
      for (std::size_t c = 0; c < P.ncontr * nf; c += nf)
        for (std::size_t n = 0; n < nf; ++n) {
          double x = 0;
          for (std::size_t m = 0; m < nf; ++m) x += D[n * nf + m] * v[P.offset + c + m];
          v[shells_[s].offset + c + n] = x;
        }
    }
  }
}

void BasisSymmetry::average_unique(double* v) const {
  std::vector<double> acc;
  for (std::size_t u : unique_) {
    const Shell& P = shells_[u];
    const std::size_t nf = 2 * P.l + 1;
    acc.assign(P.ncontr * nf, 0.0);
    for (std::size_t g = 0; g < image_.size(); ++g) {
      const double *D = D_[g][P.l].data(), *x = v + shells_[image_[g][u]].offset;
      for (std::size_t c = 0; c < acc.size(); c += nf)
        for (std::size_t n = 0; n < nf; ++n)
          for (std::size_t m = 0; m < nf; ++m) acc[c + m] += D[n * nf + m] * x[c + n];
    }
    for (std::size_t i = 0; i < acc.size(); ++i) v[P.offset + i] = acc[i] / static_cast<double>(image_.size());
  }
}

double BasisSymmetry::asymmetry(const Matrix& X, int threads) const {
  // maxabs skips NaN, which would pass as invariant
  for (double v : X.a)
    if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();
  Matrix d = average(X, threads);
  la::axpy(d, -1.0, X);
  return la::maxabs(d);
}

double BasisSymmetry::residual(std::size_t g, const Matrix& X) const {
  double worst = 0;
  std::vector<double> tmp;
  for (std::size_t s = 0; s < shells_.size(); ++s)
    for (std::size_t q = 0; q < shells_.size(); ++q) {
      const Shell &P = shells_[s], &Q = shells_[q];
      const std::size_t f1 = 2 * P.l + 1, f2 = 2 * Q.l + 1;
      const std::size_t i0 = shells_[image_.at(g)[s]].offset, j0 = shells_[image_[g][q]].offset;
      const double *D1 = D_[g][P.l].data(), *D2 = D_[g][Q.l].data();
      for (std::size_t c = 0; c < P.ncontr * f1; c += f1)
        for (std::size_t e = 0; e < Q.ncontr * f2; e += f2) {
          tmp.assign(f1 * f2, 0.0);  // X[g s, g q] D2
          for (std::size_t n = 0; n < f1; ++n)
            for (std::size_t k = 0; k < f2; ++k)
              for (std::size_t m = 0; m < f2; ++m) tmp[n * f2 + m] += X(i0 + c + n, j0 + e + k) * D2[k * f2 + m];
          for (std::size_t m = 0; m < f1; ++m)
            for (std::size_t j = 0; j < f2; ++j) {
              double v = -X(P.offset + c + m, Q.offset + e + j);
              for (std::size_t n = 0; n < f1; ++n) v += D1[n * f1 + m] * tmp[n * f2 + j];
              if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();  // std::max would skip it
              worst = std::max(worst, std::abs(v));
            }
        }
    }
  return worst;
}

Matrix BasisSymmetry::matrix(int g) const {
  Matrix T(nbf_, nbf_);
  for (std::size_t s = 0; s < shells_.size(); ++s) {
    const Shell& P = shells_[s];
    const std::size_t nf = 2 * P.l + 1, to = shells_[image_.at(g)[s]].offset;
    for (std::size_t c = 0; c < P.ncontr * nf; c += nf)
      for (std::size_t n = 0; n < nf; ++n)
        for (std::size_t m = 0; m < nf; ++m) T(to + c + n, P.offset + c + m) = D_[g][P.l][n * nf + m];
  }
  return T;
}

}  // namespace dusk
