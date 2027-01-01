// Geometry optimiser (dusk/opt.hpp): BFGS + RFO with a trust radius in redundant internal coordinates (Peng, Ayala,
// Schlegel, Frisch, J. Comput. Chem. 17, 49 (1996): projected Hessian, iterative back-transformation) or Cartesian
// coordinates. docs/geomopt.md has the details and the reasons for the thresholds.
#include "dusk/opt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>

#include "core/linalg.hpp"
#include "dusk/ecp.hpp"
#include "opt/internals.hpp"
#include "opt/warm_start.hpp"

namespace dusk {
namespace {

using Vec = std::vector<double>;
constexpr double kLinearRebuild = 175.0 * 3.14159265358979323846 / 180.0;
constexpr double kInvariance = 1e-4;  // rigid_gradient (Eh/bohr) above which the internals are not used; the threshold for gmax if lower
constexpr double kRigidCurvature = 0.01;  // model curvature of overall translations and rotations (Eh/bohr^2)

double dotv(const Vec& a, const Vec& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
double normv(const Vec& a) { return std::sqrt(dotv(a, a)); }
Vec matvec(const Matrix& A, const Vec& v, bool trans = false) {
  Vec r(trans ? A.cols : A.rows, 0.0);
  for (std::size_t i = 0; i < A.rows; ++i)
    for (std::size_t j = 0; j < A.cols; ++j) {
      if (trans) r[j] += A(i, j) * v[i];
      else r[i] += A(i, j) * v[j];
    }
  return r;
}

/// Pseudo-inverse of a symmetric matrix: eigenvalues below thr dropped; rank (optional).
Matrix pinv_sym(const Matrix& A, double thr, int* rank = nullptr) {
  std::vector<double> w;
  const Matrix V = la::eigh(A, w);
  const std::size_t n = A.rows;
  Matrix R(n, n);
  int r = 0;
  for (std::size_t k = 0; k < n; ++k) {
    if (w[k] < thr) continue;
    ++r;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) R(i, j) += V(i, k) * V(j, k) / w[k];
  }
  if (rank) *rank = r;
  return R;
}

Vec positions(const Molecule& m) {
  Vec x;
  for (const auto& a : m.atoms) x.insert(x.end(), a.position.begin(), a.position.end());
  return x;
}
Molecule at_positions(Molecule m, const Vec& x) {
  for (std::size_t i = 0; i < m.atoms.size(); ++i)
    for (int k = 0; k < 3; ++k) m.atoms[i].position[k] = x[3 * i + k];
  return m;
}

/// RMS and largest per-atom norm of a 3N vector
std::pair<double, double> per_atom(const Vec& v) {
  const std::size_t n = v.size() / 3;
  double s = 0, m = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const double a = std::sqrt(v[3 * i] * v[3 * i] + v[3 * i + 1] * v[3 * i + 1] + v[3 * i + 2] * v[3 * i + 2]);
    s += a * a, m = std::max(m, a);
  }
  return {std::sqrt(s / std::max<std::size_t>(n, 1)), m};
}

/// Largest part of an atom's gradient that belongs to an overall translation or rotation: what the internal coordinates
/// cannot follow. A DFT grid leaves a net torque that grows with the molecule but is little per atom (glycine trimer PBE: a
/// torque of 1e-4 hartree sent the run to Cartesian coordinates and twice the number of steps)
double rigid_gradient(const Vec& x, const Vec& g) {
  Vec r(g.size(), 0.0);
  for (const Vec& v : opt::rigid_motions(x)) {
    const double p = dotv(v, g);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] += p * v[i];
  }
  return per_atom(r).second;
}

/// Step that minimises the quadratic model g.s + s.H.s/2 by RFO, or on the sphere |s| = trust if the RFO step is
/// longer (level shift by bisection). pred: the model's energy change.
Vec trust_step(const Matrix& H, const Vec& g, double trust, double& pred) {
  const std::size_t n = g.size();
  std::vector<double> w;
  const Matrix V = la::eigh(H, w);
  const Vec gt = matvec(V, g, true);
  auto shifted = [&](double lambda) {
    Vec s(n, 0.0);
    for (std::size_t k = 0; k < n; ++k) {
      const double c = -gt[k] / (w[k] - lambda);
      for (std::size_t i = 0; i < n; ++i) s[i] += c * V(i, k);
    }
    return s;
  };
  // RFO: lowest root lambda of lambda = sum gt^2 / (lambda - w), below min(w, 0)
  Matrix A(n + 1, n + 1);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) A(i, j) = H(i, j);
    A(i, n) = A(n, i) = g[i];
  }
  std::vector<double> wa;
  la::eigh(A, wa);
  const double top = std::min(w[0], 0.0);
  Vec s = shifted(std::min(wa[0], top - 1e-12));
  if (normv(s) > trust) {
    double lo = top - normv(g) / trust - 1e-10, hi = top;
    for (int it = 0; it < 200 && hi - lo > 1e-15 * std::max(1.0, std::abs(lo)); ++it) {
      const double mid = 0.5 * (lo + hi);
      (normv(shifted(mid)) > trust ? hi : lo) = mid;
    }
    s = shifted(lo);
  }
  pred = dotv(g, s) + 0.5 * dotv(s, matvec(H, s));
  return s;
}

void bfgs(Matrix& H, const Vec& s, const Vec& y) {
  const double sy = dotv(s, y);
  const Vec Hs = matvec(H, s);
  const double sHs = dotv(s, Hs);
  if (sy <= 1e-12 * normv(s) * normv(y) || sHs <= 0) return;  // keeps H positive definite
  for (std::size_t i = 0; i < s.size(); ++i)
    for (std::size_t j = 0; j < s.size(); ++j) H(i, j) += y[i] * y[j] / sy - Hs[i] * Hs[j] / sHs;
}

/// The optimisation coordinates at one geometry: internal values, B, G^-, the internal gradient.
struct Frame {
  Vec q, gq;
  Matrix B, Ginv, P;
};

struct Coordinates {
  bool cartesian = true;
  std::vector<opt::Ic> ics;
  std::optional<opt::Ic> held;  // OptOptions::hold; the last of `ics` in internal coordinates
  double value = 0;             // that it keeps
  Vec direction;                // OptOptions::hold_direction, normalised
  std::vector<int> Z;

  bool holds() const { return held || !direction.empty(); }
  /// The Cartesian direction that is held at x, normalised; empty: none
  Vec along(const Vec& x) const {
    if (!held) return direction;
    Vec t(x.size(), 0.0);
    opt::ic_derivative(*held, x, t.data());
    const double n = normv(t);
    for (double& v : t) v /= n;
    return t;
  }
  /// The gradient without its part along that direction, for the convergence criteria
  Vec free(const Vec& x, Vec g) const {
    if (!cartesian)  // nor without what an internal step cannot remove: the rest of a torque below `invariance`
      for (const Vec& v : opt::rigid_motions(x)) {
        const double p = dotv(v, g);
        for (std::size_t i = 0; i < g.size(); ++i) g[i] -= p * v[i];
      }
    if (!holds()) return g;
    const Vec t = along(x);
    const double p = dotv(t, g);
    for (std::size_t i = 0; i < g.size(); ++i) g[i] -= p * t[i];
    return g;
  }

  Frame frame(const Vec& x, const Vec& gx) const {
    Frame f;
    if (cartesian) {
      f.q = x, f.gq = gx;
      if (holds()) {
        const Vec t = along(x);
        f.P = Matrix(x.size(), x.size());
        for (std::size_t i = 0; i < x.size(); ++i)
          for (std::size_t j = 0; j < x.size(); ++j) f.P(i, j) = (i == j ? 1.0 : 0.0) - t[i] * t[j];
        if (!direction.empty()) {  // nor by turning as a whole: a molecule goes a long way along a direction that way, back to its minimum
          Matrix R(x.size(), x.size());
          for (std::size_t i = 0; i < x.size(); ++i) R(i, i) = 1;
          for (const Vec& v : opt::rigid_motions(x))
            for (std::size_t i = 0; i < x.size(); ++i)
              for (std::size_t j = 0; j < x.size(); ++j) R(i, j) -= v[i] * v[j];
          f.P = la::gemm(R, false, la::gemm(f.P, false, R, false), false);
        }
      }
      return f;
    }
    f.q = opt::values(ics, x);
    f.B = opt::wilson_b(ics, x);
    f.Ginv = pinv_sym(la::gemm(f.B, false, f.B, true), 1e-8);
    f.P = la::gemm(la::gemm(f.B, false, f.B, true), false, f.Ginv, false);
    f.gq = matvec(f.Ginv, matvec(f.B, gx));
    if (held) {  // no step along the last coordinate (Peng et al.: the projector with a constraint)
      const std::size_t n = f.P.rows, c = n - 1;
      const Vec p(f.P.a.begin() + (std::ptrdiff_t)(c * n), f.P.a.end());
      for (std::size_t i = 0; i < n && p[c] > 1e-10; ++i)
        for (std::size_t j = 0; j < n; ++j) f.P(i, j) -= p[i] * p[j] / p[c];
    }
    return f;
  }
  Vec diff(const Vec& q1, const Vec& q0) const {
    Vec d(q1.size());
    for (std::size_t k = 0; k < d.size(); ++k) d[k] = cartesian ? q1[k] - q0[k] : opt::ic_difference(ics[k], q1[k], q0[k]);
    return d;
  }
  /// Cartesian geometry whose internals are q0 + s, starting at x0. false: it could not be found (error above half the step).
  bool back_transform(const Vec& x0, const Frame& f0, const Vec& s, Vec& x_out) const {
    if (cartesian) {
      x_out = x0;
      for (std::size_t i = 0; i < x0.size(); ++i) x_out[i] += s[i];
      return true;
    }
    Vec target(s.size());
    for (std::size_t k = 0; k < s.size(); ++k) target[k] = f0.q[k] + s[k];
    Vec x = x0, best;
    double best_err = std::numeric_limits<double>::infinity();
    Matrix B = f0.B, Ginv = f0.Ginv;
    for (int it = 0; it < 50; ++it) {
      const Vec dq = diff(target, opt::values(ics, x));
      const double err = normv(dq);
      if (it > 0 && err < best_err) best_err = err, best = x;
      if (it > 0 && (err > 2 * best_err || err < 1e-10)) break;
      if (it > 0) {
        B = opt::wilson_b(ics, x);
        Ginv = pinv_sym(la::gemm(B, false, B, true), 1e-8);
      }
      const Vec dx = matvec(B, matvec(Ginv, dq), true);
      for (std::size_t i = 0; i < x.size(); ++i) x[i] += dx[i];
      if (normv(dx) < 1e-12 * std::sqrt(double(x.size()))) {
        const double e = normv(diff(target, opt::values(ics, x)));
        if (e < best_err) best_err = e, best = x;
        break;
      }
    }
    if (best.empty()) {
      best = x;
      best_err = normv(diff(target, opt::values(ics, x)));
    }
    x_out = best;
    return best_err <= std::max(0.5 * normv(s), 1e-8);
  }
};

/// Internals of x that span the molecule, or empty
std::vector<opt::Ic> spanning_internals(const std::vector<int>& Z, const Vec& x) {
  const int dof = opt::internal_dof(x);
  if (dof <= 0) return {};
  std::vector<opt::Ic> ics = opt::build_internals(Z, x);
  if (ics.empty()) return {};
  const Matrix B = opt::wilson_b(ics, x);
  int rank = 0;
  pinv_sym(la::gemm(B, false, B, true), 1e-8, &rank);
  return rank >= dof ? ics : std::vector<opt::Ic>{};
}

Matrix model_internal(const std::vector<opt::Ic>& ics, const std::vector<int>& Z, const Vec& x) {
  const Vec k = opt::lindh_constants(ics, Z, x);
  Matrix H(k.size(), k.size());
  for (std::size_t i = 0; i < k.size(); ++i) H(i, i) = k[i];
  return H;
}

/// Cartesian Hessian B^T H_q B from internal coordinates (any, spanning or not), a diagonal floor, and a curvature
/// for overall translations and rotations (they only cost energy with an external field or point charges, where the
/// orientation term is of the order of the dipole times the field)
Matrix to_cartesian(const Matrix& Hq, const Matrix& B, const Vec& x, double floor) {
  const std::size_t n3 = x.size();
  Matrix H(n3, n3);
  if (Hq.rows) H = la::gemm(B, true, la::gemm(Hq, false, B, false), false);
  for (std::size_t i = 0; i < n3; ++i) H(i, i) += floor;
  for (const Vec& v : opt::rigid_motions(x))
    for (std::size_t i = 0; i < n3; ++i)
      for (std::size_t j = 0; j < n3; ++j) H(i, j) += kRigidCurvature * v[i] * v[j];
  return H;
}

void check_options(const OptOptions& oo) {
  const OptConvergence& c = oo.convergence;
  if (oo.max_steps < 1) throw std::invalid_argument("optimize: max_steps must be at least 1");
  if (!(oo.trust > 0) || !(oo.trust_min > 0) || !(oo.trust_max >= oo.trust_min))
    throw std::invalid_argument("optimize: trust radii must be positive with trust_min <= trust_max");
  if (!(c.energy >= 0 && c.grms >= 0 && c.gmax >= 0 && c.drms >= 0 && c.dmax >= 0))
    throw std::invalid_argument("optimize: convergence criteria must not be negative");
}

}  // namespace

OptResult optimize(const Molecule& start, const EnergyGradientFunction& f, const OptOptions& oo) {
  check_options(oo);
  const std::size_t natom = start.atoms.size();
  if (natom == 0) throw std::invalid_argument("optimize: no atoms");
  if (!f) throw std::invalid_argument("optimize: no energy function");
  const std::size_t n3 = 3 * natom;
  if (!oo.hessian.a.empty()) {
    bool ok = oo.hessian.rows == n3 && oo.hessian.cols == n3;
    for (double v : oo.hessian.a) ok = ok && std::isfinite(v);
    if (!ok) throw std::invalid_argument("optimize: the initial Hessian is not 3N x 3N and finite");
  }
  std::vector<int> Z;
  for (const auto& a : start.atoms) Z.push_back(a.Z);
  const OptConvergence& conv = oo.convergence;

  OptResult res;
  auto evaluate = [&](const Vec& x, Vec& g) {
    const EnergyGradient eg = f(at_positions(start, x));
    if (!std::isfinite(eg.energy)) throw std::invalid_argument("optimize: the energy is not finite");
    if (eg.gradient.rows != natom || eg.gradient.cols != 3)
      throw std::invalid_argument("optimize: the gradient is not natom x 3");
    for (double v : eg.gradient.a)
      if (!std::isfinite(v)) throw std::invalid_argument("optimize: the gradient is not finite");
    g = eg.gradient.a;
    return eg;
  };
  Coordinates C;
  C.Z = Z;
  auto record = [&](const Vec& x, const EnergyGradient& eg, OptStep st) {
    st.step = static_cast<int>(res.trajectory.size());
    st.molecule = at_positions(start, x);
    st.energy = eg.energy;
    st.gradient = eg.gradient;
    std::tie(st.grms, st.gmax) = per_atom(C.free(x, eg.gradient.a));
    st.scf_iterations = eg.scf_iterations;
    if (oo.verbosity >= 1)
      std::printf("  opt %3d  E = %18.10f  dE = %10.3e  grms = %9.2e  gmax = %9.2e  drms = %9.2e  dmax = %9.2e  trust = %8.2e%s%s\n",
                  st.step, st.energy, st.energy_change, st.grms, st.gmax, st.drms, st.dmax, st.trust,
                  st.cartesian ? "  cart" : "", st.rejected ? "  rejected" : "");
    res.trajectory.push_back(st);
    res.evaluations = static_cast<int>(res.trajectory.size());
    if (oo.on_step) oo.on_step(res.trajectory.back());
  };
  auto note = [&](const std::string& m) {
    res.message += (res.message.empty() ? "" : "; ") + m;
    if (oo.verbosity >= 1) std::printf("  opt: %s\n", m.c_str());
  };

  Vec x = positions(start), g;
  EnergyGradient eg = evaluate(x, g);
  double E = eg.energy, trust = std::min(oo.trust, oo.trust_max);

  if (!oo.hold.empty()) C.held = opt::coordinate(oo.hold, x), C.value = opt::ic_value(*C.held, x);
  if (!oo.hold_direction.empty()) {
    const double n = oo.hold_direction.size() == n3 ? normv(oo.hold_direction) : 0;
    if (!(n > 0) || !std::isfinite(n) || C.held)
      throw std::invalid_argument("optimize: hold_direction needs 3N finite components, not all 0, and no `hold`");
    for (double v : oo.hold_direction) C.direction.push_back(v / n);
  }
  const double invariance = std::min(kInvariance, conv.gmax);
  // not made where nothing uses them: their number grows with the fourth power of the neighbours of an atom, and in a drawing with atoms
  // on top of each other all are neighbours
  const bool no_internals = oo.coordinates == OptCoordinates::Cartesian && !oo.hessian.a.empty();
  std::vector<opt::Ic> spanning = no_internals ? std::vector<opt::Ic>{} : spanning_internals(Z, x);
  if (C.held && !spanning.empty()) spanning.push_back(*C.held);
  Matrix H;
  auto go_cartesian = [&](const std::string& why) {  // keeps what the internal Hessian knows
    Matrix Hq = H, B;
    const bool spans = !C.cartesian || !spanning.empty();
    std::vector<opt::Ic> ics = !C.cartesian ? C.ics : spans || no_internals ? spanning : opt::build_internals(Z, x);
    if (C.cartesian) Hq = ics.empty() ? Matrix() : model_internal(ics, Z, x);
    if (!ics.empty()) B = opt::wilson_b(ics, x);
    H = to_cartesian(Hq, B, x, spans ? 1e-4 : 0.05);
    C.cartesian = true;
    C.ics.clear();
    res.cartesian = true;
    if (!why.empty()) note(why);
  };
  if (oo.coordinates == OptCoordinates::Redundant && C.direction.empty() && !spanning.empty() && rigid_gradient(x, g) <= invariance) {
    C.cartesian = false;
    C.ics = spanning;
    H = model_internal(C.ics, Z, x);
  } else {
    go_cartesian(oo.coordinates == OptCoordinates::Cartesian || !C.direction.empty() ? ""
                 : spanning.empty() ? (natom > 1 ? "internal coordinates do not span the molecule: Cartesian coordinates" : "")
                                    : "net force or torque: Cartesian coordinates");
  }
  if (!oo.hessian.a.empty()) {  // the given Cartesian Hessian replaces the model
    Matrix Hx(n3, n3);
    for (std::size_t i = 0; i < n3; ++i)
      for (std::size_t j = 0; j < n3; ++j) Hx(i, j) = 0.5 * (oo.hessian(i, j) + oo.hessian(j, i));
    if (C.cartesian) {
      // overall translations and rotations projected out and given the model's small curvature: away from a
      // stationary point the rotational block of an exact Hessian holds gradient terms (possibly negative), and steps
      // along rotations change nothing but the displacement criteria
      Matrix P(n3, n3);
      for (std::size_t i = 0; i < n3; ++i) P(i, i) = 1;
      const std::vector<Vec> rigid = opt::rigid_motions(x);
      for (const Vec& v : rigid)
        for (std::size_t i = 0; i < n3; ++i)
          for (std::size_t j = 0; j < n3; ++j) P(i, j) -= v[i] * v[j];
      H = la::gemm(P, false, la::gemm(Hx, false, P, false), false);
      for (const Vec& v : rigid)
        for (std::size_t i = 0; i < n3; ++i)
          for (std::size_t j = 0; j < n3; ++j) H(i, j) += kRigidCurvature * v[i] * v[j];
    } else {  // H_q = G^- B H_x B^T G^-, G = B B^T: the internal Hessian whose Cartesian image is H_x
      const Matrix B = opt::wilson_b(C.ics, x);
      const Matrix Gi = pinv_sym(la::gemm(B, false, B, true), 1e-8);
      const Matrix A = la::gemm(Gi, false, B, false);
      H = la::gemm(A, false, la::gemm(Hx, false, A, true), false);
    }
  }
  {
    OptStep st;
    st.trust = trust;
    st.cartesian = C.cartesian;
    record(x, eg, st);
  }
  if (res.trajectory[0].grms <= conv.grms && res.trajectory[0].gmax <= conv.gmax) res.converged = true;

  Frame fr = C.frame(x, g);
  while (!res.converged && res.evaluations < oo.max_steps) {
    // projected Hessian and gradient (Peng et al.): redundant directions get a large curvature
    Matrix Hp = H;
    Vec gp = fr.gq;
    if (fr.P.rows) {
      const std::size_t nq = fr.q.size();
      Hp = la::gemm(la::gemm(fr.P, false, H, false), false, fr.P, false);
      for (std::size_t i = 0; i < nq; ++i)
        for (std::size_t j = 0; j < nq; ++j) Hp(i, j) += 1000.0 * ((i == j ? 1.0 : 0.0) - fr.P(i, j));
      gp = matvec(fr.P, fr.gq);
    }
    double pred = 0;
    Vec s = trust_step(Hp, gp, trust, pred);
    if (C.held && !C.cartesian) s.back() = opt::ic_difference(*C.held, C.value, fr.q.back());
    Vec xn;
    if (!C.back_transform(x, fr, s, xn)) {
      go_cartesian("back-transformation of an internal step failed: Cartesian coordinates");
      fr = C.frame(x, g);
      continue;
    }
    if (C.held) xn = opt::with_value(*C.held, C.value, Z, std::move(xn));  // what the step left off the value
    Vec gn;
    const EnergyGradient egn = evaluate(xn, gn);
    const double dE = egn.energy - E, ratio = pred < 0 ? dE / pred : (dE <= 0 ? 1.0 : -1.0);
    Vec dx(n3);
    for (std::size_t i = 0; i < n3; ++i) dx[i] = xn[i] - x[i];
    OptStep st;
    st.energy_change = dE;
    std::tie(st.drms, st.dmax) = per_atom(dx);
    st.cartesian = C.cartesian;
    const double step = normv(s);
    if (dE > 0 && ratio < -0.5 && trust > oo.trust_min) {  // the energy rose: back to x with a smaller radius
      trust = std::max(oo.trust_min, 0.25 * std::min(step, trust));
      st.rejected = true;
      st.trust = trust;
      record(xn, egn, st);
      continue;
    }
    if (ratio < 0.25) trust = std::max(oo.trust_min, 0.25 * step);
    else if (ratio > 0.75 && step > 0.9 * trust) trust = std::min(oo.trust_max, 2 * trust);
    // BFGS in the current coordinates, with the actual step
    Frame fn = C.frame(xn, gn);
    Vec y(fn.gq.size());
    for (std::size_t k = 0; k < y.size(); ++k) y[k] = fn.gq[k] - fr.gq[k];
    bfgs(H, C.diff(fn.q, fr.q), y);
    x = xn, g = gn, E = egn.energy, eg = egn, fr = std::move(fn);
    st.trust = trust;
    record(x, eg, st);
    const OptStep& last = res.trajectory.back();
    res.converged = std::abs(dE) <= conv.energy && last.grms <= conv.grms && last.gmax <= conv.gmax &&
                    last.drms <= conv.drms && last.dmax <= conv.dmax;
    if (res.converged) break;
    if (!C.cartesian && rigid_gradient(x, g) > invariance) {
      go_cartesian("net force or torque: Cartesian coordinates");
      fr = C.frame(x, g);
    } else if (!C.cartesian && opt::largest_angle(C.ics, x) > kLinearRebuild) {  // an angle went (nearly) linear
      std::vector<opt::Ic> ics = spanning_internals(Z, x);
      if (C.held && !ics.empty()) ics.push_back(*C.held);
      if (ics.empty()) {
        go_cartesian("an angle became linear: Cartesian coordinates");
      } else {
        C.ics = ics;
        H = model_internal(ics, Z, x);
        note("an angle became linear: internal coordinates rebuilt");
      }
      fr = C.frame(x, g);
    }
  }
  res.molecule = at_positions(start, x);
  res.energy = E;
  res.gradient = eg.gradient;
  note(res.converged ? "converged" : "maximum number of steps reached");
  return res;
}

namespace opt {
bool reorthonormalise(Wavefunction& w, const Matrix& S) {
  for (int s = 0; s < (w.unrestricted ? 2 : 1); ++s) {
    Matrix& Cs = w.C[s];
    if (Cs.rows != S.rows) return false;
    const Matrix M = la::gemm(Cs, true, la::gemm(S, false, Cs, false), false);
    std::vector<double> ev;
    const Matrix U = la::eigh(M, ev);
    Matrix Mih(M.rows, M.cols);
    for (std::size_t k = 0; k < ev.size(); ++k)
      for (std::size_t i = 0; i < M.rows; ++i)
        for (std::size_t j = 0; j < M.cols; ++j) Mih(i, j) += U(i, k) * U(j, k) / std::sqrt(std::max(ev[k], 1e-14));
    Cs = la::gemm(Cs, false, Mih, false);
  }
  return true;
}

EnergyGradient evaluate_scf(const Molecule& m, const SCFFactory& make, std::optional<Wavefunction>& prev, bool grid_response,
                            const EnergyGradientFunction& add, Result* out) {
  SCF scf = make(m);
  if (prev) {
    Wavefunction w = *prev;
    if (reorthonormalise(w, scf.overlap())) scf.set_guess(w);
  }
  Result r = scf.run();
  EnergyGradient eg{r.energy, scf.gradient(r, grid_response), r.iterations};
  prev = r.wfn;
  if (add) {
    const EnergyGradient e = add(m);
    if (e.gradient.rows != eg.gradient.rows || e.gradient.cols != 3) throw std::invalid_argument("the added gradient is not natom x 3");
    eg.energy += e.energy;
    for (std::size_t k = 0; k < eg.gradient.a.size(); ++k) eg.gradient.a[k] += e.gradient.a[k];
  }
  if (out) *out = std::move(r);
  return eg;
}
}  // namespace opt

OptResult optimize_scf(const Molecule& start, const SCFFactory& make, const OptOptions& oo, const EnergyGradientFunction& add) {
  if (!make) throw std::invalid_argument("optimize_scf: no SCF factory");
  std::optional<Wavefunction> prev;
  std::deque<std::pair<Vec, Result>> recent;  // the results of the last evaluations, to return the final geometry's
  auto warm_start = [&](SCF& scf) {
    if (!prev) return;  // previous orbitals, orthonormal in this geometry's overlap
    Wavefunction w = *prev;
    if (opt::reorthonormalise(w, scf.overlap())) scf.set_guess(w);
  };
  auto f = [&](const Molecule& m) {
    // COSX level 1: its gradient error (1e-3 hartree/bohr, docs/cosx.md "Review") exceeds the default criteria and has led
    // alanine to another structure; the level is not raised (that would change the energy the run reports)
    const auto made = [&](const Molecule& at) {
      SCF scf = make(at);
      opt::check_factory_atoms(scf, at, "optimize_scf");
      if (!prev && oo.verbosity > 0 && scf.options().jk == JKMethod::COSX && scf.options().cosx_grid_level < 2)
        std::printf("opt: warning: COSX grid level 1: its gradient error (1e-3 hartree/bohr) can lead the optimisation to "
                    "another structure; use cosx_grid_level = 2 or higher (docs/cosx.md)\n");
      return scf;
    };
    Result r;
    EnergyGradient eg = opt::evaluate_scf(m, made, prev, oo.grid_response, add, &r);
    recent.emplace_back(positions(m), std::move(r));
    if (recent.size() > 4) recent.pop_front();
    return eg;
  };
  OptResult res = optimize(start, f, oo);
  const Vec xf = positions(res.molecule);
  for (auto it = recent.rbegin(); it != recent.rend(); ++it)
    if (it->first == xf) {
      res.scf = std::move(it->second);
      break;
    }
  if (!res.scf) {  // more rejected steps in a row than kept: run the final geometry again
    SCF scf = make(res.molecule);
    opt::check_factory_atoms(scf, res.molecule, "optimize_scf");
    warm_start(scf);  // prev is of another geometry (the last, rejected one)
    res.scf = scf.run();
  }
  return res;
}

OptResult optimize(const Molecule& start, const std::string& basis, const Options& o, const OptOptions& oo) {
  Molecule m0 = start;
  m0.ncore.clear();  // set_ecp sets it again
  return optimize_scf(m0, [&](const Molecule& m) {
    SCF scf(m, load_basis(m, basis), o);
    std::vector<bite::EcpCenter> ecp = load_ecp(m, basis);
    if (!ecp.empty()) scf.set_ecp(std::move(ecp));
    return scf;
  }, oo);
}

OptResult optimize(const Input& in, const OptOptions& oo) {
  if (!in.perturbations.empty())
    throw std::invalid_argument("optimize(Input): model terms hold data of one geometry; create them in an SCFFactory (optimize_scf)");
  const Molecule m0 = molecule(in);
  bool first = true;
  return optimize_scf(m0, [&](const Molecule& m) {
    Input g = in;
    for (std::size_t a = 0; a < m.atoms.size(); ++a) g.positions[a] = m.atoms[a].position;
    if (!first) g.start.reset();
    first = false;
    return make_scf(g);
  }, oo);
}

}  // namespace dusk
