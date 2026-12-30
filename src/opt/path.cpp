// Reaction paths and transition states between two structures (dusk/path.hpp, docs/reaction-path.md).
//
// Bands of images are relaxed on a Gaussian process of the energy (opt/surrogate.hpp). Every round asks for a batch of
// computed points: the model's transition state of each band and, for the other workers, the images it is least sure of.
#include "dusk/path.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

#include "core/linalg.hpp"
#include "dusk/ecp.hpp"
#include "opt/internals.hpp"
#include "opt/surrogate.hpp"
#include "opt/warm_start.hpp"

namespace dusk {
namespace {

using Vec = std::vector<double>;
constexpr double kTrust = 0.03;       // hartree: images do not move where the model is less sure than this
constexpr double kHigh = 0.1;         // hartree above its minimum: starts of a minimisation the model does not learn from
constexpr double kUnsure = 0.01;      // hartree: above this the model's transition state is not worth a computation yet
constexpr double kSameSaddle = 0.03, kSameMinimum = 0.06;  // Surrogate::difference
constexpr double kSameEnergy = 1e-3;  // hartree, for two minima
constexpr double kSameAtoms = 0.4;    // bohr, RMS after superposition: apart from the mirror image
constexpr double kPull = 0.02;        // of a starting path towards the middle of its neighbours in space, 1/bohr^2
constexpr int kRounds = 40;           // for one band
constexpr double kRise = 0.3;         // hartree above its start: a way uphill is given up
constexpr double kStride = 0.1;       // bohr per step uphill where the curvature is not negative yet
// bohr an atom may move in one climb on the model before a point is computed: inverse distances hardly change any more where atoms
// drift apart, and the model stays sure of itself there
constexpr double kFar = 0.8;
constexpr double kModeStep = 0.05;    // bohr, for the curvature along the reaction
constexpr double kBeside = 0.1;       // bohr along the reaction: points beside a transition state for workers without another task
constexpr double kProbe = 0.1;        // bohr along a soft mode of a new minimum: does the energy rise?
constexpr double kDownhill = 0.25;    // bohr, first step from a saddle to its two sides

double dotv(const Vec& a, const Vec& b) {
  double s = 0;
  for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}
double normv(const Vec& a) { return std::sqrt(dotv(a, a)); }
Vec moved(Vec x, double c, const Vec& d) {
  for (std::size_t i = 0; i < x.size(); ++i) x[i] += c * d[i];
  return x;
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
std::vector<int> charges(const Molecule& m) {
  std::vector<int> z;
  for (const auto& a : m.atoms) z.push_back(a.Z);
  return z;
}
/// RMS and largest per-atom norm, as OptConvergence measures a gradient
std::pair<double, double> per_atom(const Vec& v) {
  double s = 0, m = 0;
  for (std::size_t i = 0; i < v.size(); i += 3) {
    const double a = v[i] * v[i] + v[i + 1] * v[i + 1] + v[i + 2] * v[i + 2];
    s += a, m = std::max(m, a);
  }
  return {std::sqrt(3 * s / (double)v.size()), std::sqrt(m)};
}

/// fn(i, worker) for i < n on `workers` threads; the exception of the lowest i is rethrown when all are done
template <class F>
void parallel(int n, int workers, const F& fn) {
  std::vector<std::exception_ptr> err((std::size_t)n);
  std::atomic<int> next{0};
  const auto work = [&](int w) {
    for (int i; (i = next++) < n;) {
      try {
        fn(i, w);
      } catch (...) {
        err[(std::size_t)i] = std::current_exception();
      }
    }
  };
  std::vector<std::thread> pool;
  for (int w = 1; w < std::min(n, workers); ++w) pool.emplace_back(work, w);
  work(0);
  for (auto& t : pool) t.join();
  for (const auto& e : err)
    if (e) std::rethrow_exception(e);
}

// Starting paths: geodesics in q_ij = exp(-1.7 (r/R - 1)) + 0.01 R/r, X. Zhu, K. C. Thompson, T. J. Martinez, J. Chem. Phys.
// 150, 164103 (2019). Distances then change evenly along the path and no two atoms run into each other.
struct Geodesic {
  std::size_t n = 0;       // atoms
  std::vector<double> r0;  // per pair i > j

  explicit Geodesic(const std::vector<int>& Z) : n(Z.size()) {
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j) r0.push_back(opt::covalent_radius(Z[i]) + opt::covalent_radius(Z[j]));
  }
  /// q at x; with the last three arguments also J^T J and J^T (target - q), added
  Vec q(const Vec& x, Matrix* JtJ = nullptr, const Vec* target = nullptr, Vec* Jtd = nullptr) const {
    Vec v(r0.size());
    std::size_t k = 0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < i; ++j, ++k) {
        double u[3], r = 0;
        for (int c = 0; c < 3; ++c) u[c] = x[3 * i + c] - x[3 * j + c], r += u[c] * u[c];
        r = std::max(std::sqrt(r), 1e-2);
        const double e = std::exp(-1.7 * (r / r0[k] - 1));
        v[k] = e + 0.01 * r0[k] / r;
        if (!JtJ) continue;
        const double f = (-1.7 * e / r0[k] - 0.01 * r0[k] / (r * r)) / r, d = (*target)[k] - v[k];
        for (int c = 0; c < 3; ++c) {
          (*Jtd)[3 * i + c] += f * u[c] * d, (*Jtd)[3 * j + c] -= f * u[c] * d;
          for (int b = 0; b < 3; ++b) {
            const double t = f * f * u[c] * u[b];
            (*JtJ)(3 * i + c, 3 * i + b) += t, (*JtJ)(3 * j + c, 3 * j + b) += t;
            (*JtJ)(3 * i + c, 3 * j + b) -= t, (*JtJ)(3 * j + c, 3 * i + b) -= t;
          }
        }
      }
    return v;
  }
  /// Moves x to the structure closest to `target`, held loosely at `centre` (default: where it is); returns the largest move
  double towards(Vec& x, const Vec& target, const Vec* centre = nullptr) const {
    double most = 0;
    for (int it = 0; it < 8; ++it) {
      Matrix A(3 * n, 3 * n);
      Vec b(3 * n, 0.0);
      q(x, &A, &target, &b);
      for (std::size_t i = 0; i < 3 * n; ++i) {  // for the overall position and flat directions
        A(i, i) += centre ? kPull : 1e-4;
        if (centre) b[i] += kPull * ((*centre)[i] - x[i]);
      }
      const Vec d = la::lstsq(std::move(A), std::move(b));
      const double m = per_atom(d).second, c = std::min(1.0, 0.3 / std::max(m, 1e-12));
      x = moved(std::move(x), c, d);
      most = std::max(most, c * m);
      if (m < 1e-3) break;
    }
    return most;
  }
  /// a, `images` structures and b
  std::vector<Vec> path(const Vec& a, const Vec& b, int images) const {
    const auto between = [](const Vec& u, const Vec& v) {
      Vec m(u);
      for (std::size_t i = 0; i < m.size(); ++i) m[i] = 0.5 * (u[i] + v[i]);
      return m;
    };
    std::vector<Vec> x{a, opt::superimpose(a, b)}, p{q(x[0]), q(x[1])};
    // the middle of the neighbours, in the coordinates q and loosely in space: distances alone do not tell a structure from its
    // mirror image, and the path from one to the other (ammonia) would jump
    const auto settle = [&](std::size_t k) {
      const Vec c = between(x[k - 1], x[k + 1]);
      const double m = towards(x[k], between(p[k - 1], p[k + 1]), &c);
      p[k] = q(x[k]);
      return m;
    };
    std::mt19937 rng(7);
    while ((int)x.size() < images + 2) {
      std::size_t gap = 0;
      double most = -1;
      for (std::size_t k = 0; k + 1 < x.size(); ++k) {
        const double d = normv(moved(p[k + 1], -1, p[k])) + std::sqrt(kPull) * normv(moved(x[k + 1], -1, x[k]));
        if (d > most) most = d, gap = k;
      }
      Vec y = between(x[gap], x[gap + 1]);
      for (double& v : y) v += 0.02 * (rng() / 4294967296.0 - 0.5);  // off a plane or line that both ends share
      x.insert(x.begin() + (std::ptrdiff_t)gap + 1, y), p.insert(p.begin() + (std::ptrdiff_t)gap + 1, Vec());
      settle(gap + 1);
    }
    for (int sweep = 0; sweep < 60; ++sweep) {
      double most = 0;
      for (std::size_t s = 1; s + 1 < x.size(); ++s) {
        const std::size_t k = sweep % 2 ? x.size() - 1 - s : s;
        most = std::max(most, settle(k));
      }
      if (most < 5e-3) break;
    }
    for (std::size_t k = 1; k < x.size(); ++k) x[k] = opt::superimpose(x[k - 1], x[k]);
    return x;
  }
};

/// Energies and gradients for the search: f(molecule, worker); commit() after every batch, from one thread
struct Engine {
  std::function<EnergyGradient(const Molecule&, int)> f;
  std::function<void()> commit;
};

/// A starting path between two minima; without images a single point on its way uphill (find_saddles)
struct Band {
  int from = -1, to = -1;  // minima; -1 for the halves of a route, which end at a saddle
  std::vector<Vec> x;
  Vec E, sd;
  std::vector<Vec> wish;   // where images wanted to go when the model stopped being sure (empty: not stopped)
  Vec wish_sd;
  bool settled = false;    // relaxed without leaving the region the model knows
  bool has_saddle = false;
  Vec saddle, mode;        // the model's transition state
  double saddle_sd = 0;
  int rounds = 0;
  // the way uphill: along a coordinate (sign: which way) or a direction in space, until a negative curvature takes over
  std::optional<opt::Ic> along;
  double sign = 1, start_energy = 0;
  Vec direction;
  bool over = false;
  int tries = 0;           // stationary points computed for it that were no transition states
  bool done = false;
};

/// A point to compute; band: whose transition state it is, -1: only to learn from
struct Want {
  Vec x;
  int band;
};
using Unsure = std::vector<std::pair<double, const Vec*>>;  // error of the model, point

class Search {
 public:
  Search(const Molecule& a, const Molecule& b, Engine e, const PathOptions& po)
      : po_(po), engine_(std::move(e)), mol_(a), model_(charges(a)), geo_(charges(a)) {
    if (po.images < 3 || po.workers < 1 || po.explore < 1 || po.max_evaluations < 1 || po.max_minima < 2 || !(po.detour > 0) ||
        !(po.path_error > 0))
      throw std::invalid_argument("find_path: images >= 3, workers, explore, max_evaluations >= 1, max_minima >= 2, detour and path_error > 0");
    if (charges(a) != charges(b)) throw std::invalid_argument("find_path: the two structures need the same atoms in the same order");
    if (a.charge != b.charge || a.multiplicity != b.multiplicity)
      throw std::invalid_argument("find_path: the two structures need the same charge and multiplicity");
  }

  PathResult climb_from(const Vec& x0, const SaddleStart& s) {
    Vec x = x0;
    double E = 0;
    if (s.minimum) {
      const OptResult o = minimise({x}).front();
      if (!o.converged) throw std::runtime_error("find_saddles: the minimisation of the structure did not converge");
      res_.minima.push_back({o.molecule, o.energy});
      x = at(0), E = o.energy;
      say("path: minimised, E %.6f, %d evaluations\n", E, res_.evaluations);
    } else {
      E = compute({x}).front().energy;
    }
    const auto add = [&](std::optional<opt::Ic> ic, Vec d, double sign, bool over) {
      Band b;
      b.along = ic, b.direction = std::move(d), b.sign = sign, b.start_energy = E, b.saddle = x, b.mode = b.direction, b.over = over;
      bands_.push_back(std::move(b));
    };
    for (const auto& atoms : s.along)
      for (const double sign : {1.0, -1.0}) add(opt::coordinate(atoms, x), Vec(), sign, false);
    if (s.along.empty()) {
      const auto soft = softest(x, computed(x));
      const std::size_t n = std::min<std::size_t>(soft.size(), s.minimum ? (std::size_t)po_.explore : 1);
      for (std::size_t k = 0; k < n; ++k) {
        const bool over = soft[k].first < -5e-4;
        for (const double sign : {1.0, -1.0})
          if (!over || sign > 0) add({}, soft[k].second, sign, over);
      }
    }
    while (!full() && std::any_of(bands_.begin(), bands_.end(), [](const Band& b) { return !b.done; })) round();
    double low = std::numeric_limits<double>::infinity();
    for (const PathSaddle& t : res_.saddles)
      if (!s.minimum || (t.from == 0 && t.to != 0)) low = std::min(low, t.energy);
    res_.connected = std::isfinite(low);
    if (res_.connected && s.minimum) res_.barrier = low - res_.minima[0].energy;
    res_.message = full() ? "limit of evaluations or minima reached" : res_.connected ? "transition state found" : "no transition state found";
    return res_;
  }

  PathResult run(const Vec& a, const Vec& b) {
    ends(a, opt::superimpose(a, b));
    if (same(at(0), at(1), 1e-2)) {
      res_.message = "both structures are the same minimum";
      return res_;
    }
    first_bands();
    while (!full()) {
      if (std::all_of(bands_.begin(), bands_.end(), [](const Band& s) { return s.done; }) && !link()) break;
      round();
    }
    route();
    if (res_.connected && !full()) images();
    if (po_.relax_images) relax_images();
    res_.message = full() ? "limit of evaluations or minima reached" : res_.connected ? "connected" : "no further path found";
    return res_;
  }

 private:
  bool full() const { return res_.evaluations >= po_.max_evaluations || (int)res_.minima.size() > po_.max_minima; }
  bool same(const Vec& x, const Vec& y, double least) const {
    return model_.difference(x, y) < least && normv(moved(opt::superimpose(x, y), -1, x)) < kSameAtoms * std::sqrt((double)x.size() / 3);
  }
  Vec at(int minimum) const { return positions(res_.minima[(std::size_t)minimum].molecule); }
  template <class... A>
  void say(const char* fmt, A... a) const {
    if (po_.verbosity > 0) std::printf(fmt, a...), std::fflush(stdout);
  }

  EnergyGradient checked(const Molecule& m, int w) const {
    EnergyGradient e = engine_.f(m, w);
    bool ok = std::isfinite(e.energy) && e.gradient.rows == m.atoms.size() && e.gradient.cols == 3;
    for (double v : e.gradient.a) ok = ok && std::isfinite(v);
    if (!ok) throw std::invalid_argument("find_path: the energy or gradient is not finite, or the gradient not natom x 3");
    return e;
  }
  std::vector<EnergyGradient> compute(const std::vector<Vec>& x) {
    std::vector<EnergyGradient> r(x.size());
    parallel((int)x.size(), po_.workers, [&](int i, int w) { r[(std::size_t)i] = checked(at_positions(mol_, x[(std::size_t)i]), w); });
    if (engine_.commit) engine_.commit();
    res_.evaluations += (int)x.size();
    for (std::size_t i = 0; i < x.size(); ++i) {
      model_.add(x[i], r[i].energy, r[i].gradient.a);
      if (po_.on_point) po_.on_point(at_positions(mol_, x[i]), r[i]);
    }
    return r;
  }
  /// Minimises from every start at the same time; the model learns the points that are new to it
  std::vector<OptResult> minimise(const std::vector<Vec>& start, const std::vector<Matrix>& curvature = {}, int steps = 100) {
    std::vector<OptResult> r(start.size());
    parallel((int)start.size(), po_.workers, [&](int i, int w) {
      OptResult& o = r[(std::size_t)i];
      OptOptions oo;
      oo.convergence = po_.convergence, oo.max_steps = steps;
      if (!curvature.empty()) oo.hessian = curvature[(std::size_t)i];
      oo.on_step = [&](const OptStep& s) {
        const int k = minimum_at(positions(s.molecule), s.energy, 0.5 * kSameMinimum);
        o.trajectory.push_back(s);
        if (k >= 0) throw k;
      };
      try {
        o = optimize(at_positions(mol_, start[(std::size_t)i]), [&](const Molecule& m) { return checked(m, w); }, oo);
      } catch (int k) {  // a minimum that is known already: the rest of the way tells nothing new
        o.converged = true, o.gradient = o.trajectory.back().gradient, o.molecule = res_.minima[(std::size_t)k].molecule, o.energy = res_.minima[(std::size_t)k].energy;
        o.evaluations = (int)o.trajectory.size();
      }
    });
    if (engine_.commit) engine_.commit();
    for (const OptResult& o : r) {
      res_.evaluations += o.evaluations;
      if (po_.on_point)
        for (const OptStep& s : o.trajectory) po_.on_point(s.molecule, {s.energy, s.gradient, 0});
      for (auto s = o.trajectory.rbegin(); s != o.trajectory.rend(); ++s) {
        const Vec x = positions(s->molecule);
        bool known = s->energy > o.energy + kHigh;
        for (std::size_t a = 0; a < model_.size() && !known; ++a) known = model_.difference(x, model_.point(a)) < 0.02;
        if (!known) model_.add(x, s->energy, s->gradient.a);
      }
    }
    return r;
  }

  void ends(const Vec& a, const Vec& b) {
    if (!po_.optimize_ends) {
      const auto r = compute({a, b});
      res_.minima = {{at_positions(mol_, a), r[0].energy}, {at_positions(mol_, b), r[1].energy}};
      return;
    }
    for (const OptResult& o : minimise({a, b})) {
      if (!o.converged) throw std::runtime_error("find_path: the minimisation of one of the two structures did not converge");
      res_.minima.push_back({o.molecule, o.energy});
    }
    say("path: ends minimised, E %.6f and %.6f, %d evaluations\n", res_.minima[0].energy, res_.minima[1].energy, res_.evaluations);
  }

  void add_band(int from, int to, std::vector<Vec> x) {
    Band b;
    b.from = from, b.to = to, b.x = std::move(x);
    bands_.push_back(std::move(b));
  }
  void first_bands() {
    const Vec a = at(0), b = at(1);
    tried_.insert({0, 1});
    std::vector<Vec> direct;
    if (po_.start.size() > 2) {
      for (const Molecule& m : po_.start) {
        if (charges(m) != charges(mol_)) throw std::invalid_argument("find_path: PathOptions::start needs the atoms of the two structures in the same order");
        direct.push_back(opt::superimpose(direct.empty() ? a : direct.back(), positions(m)));
      }
      direct.front() = a, direct.back() = opt::superimpose(direct[direct.size() - 2], b);
      spread(direct, (std::size_t)po_.images + 2);
    } else {
      direct = geo_.path(a, b, po_.images);
    }
    const Vec& centre = direct[direct.size() / 2];
    std::mt19937 rng(po_.seed);
    const auto normal = [&] {  // Box-Muller: the same numbers with every library
      const double u = (rng() + 1.0) / 4294967297.0, v = rng() / 4294967296.0;
      return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v);
    };
    add_band(0, 1, direct);
    for (int k = 1; k < po_.explore; ++k) {
      Vec m = centre;
      for (double& v : m) v += po_.detour / std::sqrt(3.0) * normal();
      // back to distances atoms can have: halfway to the undisturbed structure, nothing closer than there or a bond
      const Vec q0 = geo_.q(centre), q1 = geo_.q(m);
      Vec t(q0);
      for (std::size_t i = 0; i < t.size(); ++i) t[i] = std::min(0.5 * (q0[i] + q1[i]), std::max(q0[i], 1.1));
      geo_.towards(m, t);
      const int half = (po_.images - 1) / 2;
      std::vector<Vec> p = geo_.path(a, m, half);
      const std::vector<Vec> r = geo_.path(p.back(), b, po_.images - 1 - half);
      p.insert(p.end(), r.begin() + 1, r.end());
      add_band(0, 1, std::move(p));
    }
  }

  // ---- on the model

  /// Images move against the part of the gradient across the path and are spread evenly along it again every few steps (a
  /// string: with springs a whole band slid to one side of the barrier). Its highest point is found between them later (summit)
  void relax(Band& b) const {
    spread(b.x);
    const std::size_t P = b.x.size(), n3 = b.x[0].size();
    const std::ptrdiff_t last = (std::ptrdiff_t)P - 1;
    b.E.assign(P, 0.0), b.sd.assign(P, 0.0);
    b.E[0] = model_.energy(b.x[0]), b.E[P - 1] = model_.energy(b.x[P - 1]);
    std::vector<Vec> g(P), v(P, Vec(n3, 0.0)), F(P, Vec(n3, 0.0));
    std::vector<char> held(P, 0);
    std::vector<Vec> good(b.x);  // the last place of every image where the model was sure enough
    b.wish.assign(P, Vec()), b.wish_sd.assign(P, 0.0);
    const auto check = [&] {
#pragma omp parallel for schedule(dynamic, 1)
      for (std::ptrdiff_t kk = 1; kk < last; ++kk) {
        const std::size_t k = (std::size_t)kk;
        if (held[k]) continue;
        double sd = 0;
        model_.energy(b.x[k], nullptr, &sd);
        if (sd < kTrust) {
          good[k] = b.x[k];
          continue;
        }
        // stopped at the last sure place, the wish just beyond the edge of the known region: data there let it go on
        const Vec step = moved(b.x[k], -1, good[k]);
        double lo = 0, hi = 1;
        for (int c = 0; c < 6 && sd > 2 * kTrust; ++c) {
          const double mid = 0.5 * (lo + hi);
          model_.energy(moved(good[k], mid, step), nullptr, &sd);
          (sd < kTrust ? lo : hi) = mid;
          if (sd < kTrust) sd = 1;
        }
        b.wish[k] = moved(good[k], hi, step);
        model_.energy(b.wish[k], nullptr, &b.wish_sd[k]);
        b.x[k] = good[k], held[k] = 1;
      }
    };
    check();
    double dt = 0.3, mix = 0.1;
    int up = 0;
    b.settled = false;
    for (int it = 0; it < 600; ++it) {
#pragma omp parallel for schedule(dynamic, 1)
      for (std::ptrdiff_t k = 1; k < last; ++k) b.E[(std::size_t)k] = model_.energy(b.x[(std::size_t)k], &g[(std::size_t)k]);
      double worst = 0, power = 0, vv = 0, ff = 0;
      for (std::size_t k = 1; k + 1 < P; ++k) {
        const Vec tau = tangent(b, k);
        const double gt = dotv(g[k], tau);
        for (std::size_t i = 0; i < n3; ++i) F[k][i] = -g[k][i] + gt * tau[i];
        if (!held[k]) worst = std::max(worst, per_atom(F[k]).second);
        if (held[k]) std::fill(F[k].begin(), F[k].end(), 0.0), std::fill(v[k].begin(), v[k].end(), 0.0);
        power += dotv(F[k], v[k]), vv += dotv(v[k], v[k]), ff += dotv(F[k], F[k]);
      }
      if (worst < 5e-4 && it > 60) {
        b.settled = true;
        break;
      }
      if (power > 0) {  // FIRE
        const double c = mix * std::sqrt(vv / std::max(ff, 1e-300));
        for (std::size_t k = 1; k + 1 < P; ++k)
          for (std::size_t i = 0; i < n3; ++i) v[k][i] = (1 - mix) * v[k][i] + c * F[k][i];
        if (++up > 5) dt = std::min(1.1 * dt, 1.2), mix *= 0.99;
      } else {
        for (Vec& w : v) std::fill(w.begin(), w.end(), 0.0);
        dt *= 0.5, mix = 0.1, up = 0;
      }
#pragma omp parallel for schedule(dynamic, 1)
      for (std::ptrdiff_t kk = 1; kk < last; ++kk) {
        const std::size_t k = (std::size_t)kk;
        if (held[k]) continue;
        for (std::size_t i = 0; i < n3; ++i) v[k][i] += dt * F[k][i];
        const double m = dt * per_atom(v[k]).second;
        b.x[k] = moved(std::move(b.x[k]), dt * std::min(1.0, 0.1 / std::max(m, 1e-12)), v[k]);
      }
      if (it % 5 == 4) spread(b.x);
      if (it % 10 == 9) check();
    }
    check();
    b.settled = b.settled && std::none_of(held.begin(), held.end(), [](char c) { return c != 0; });
#pragma omp parallel for schedule(dynamic, 1)
    for (std::ptrdiff_t k = 1; k < last; ++k) b.E[(std::size_t)k] = model_.energy(b.x[(std::size_t)k], nullptr, &b.sd[(std::size_t)k]);
  }
  /// The largest error of the images and of the places they were stopped on the way to
  static double most(const Band& b) {
    if (b.x.empty()) return 0;
    return std::max(*std::max_element(b.sd.begin(), b.sd.end()), *std::max_element(b.wish_sd.begin(), b.wish_sd.end()));
  }
  /// Moves the images to equal distances along the lines between them
  static void spread(std::vector<Vec>& x, std::size_t n = 0) {  // n: to so many, ends included
    Vec at(x.size(), 0.0);
    for (std::size_t k = 1; k < x.size(); ++k) at[k] = at[k - 1] + normv(moved(x[k], -1, x[k - 1]));
    const std::vector<Vec> old(x);
    if (n > 0) x.resize(n, old.back()), x.back() = old.back();
    for (std::size_t k = 1, seg = 1; k + 1 < x.size(); ++k) {
      const double s = at.back() * (double)k / (double)(x.size() - 1);
      while (seg + 1 < old.size() && at[seg] < s) ++seg;
      const double t = (s - at[seg - 1]) / std::max(at[seg] - at[seg - 1], 1e-300);
      x[k] = moved(old[seg - 1], t, moved(old[seg], -1, old[seg - 1]));
    }
  }
  /// The highest point of the model on the band, between the images too, and the direction of the path there
  double summit(const Band& b, Vec& x, Vec& along) const {
    double top = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 1; k < b.x.size(); ++k) {
      const Vec step = moved(b.x[k], -1, b.x[k - 1]);
      for (int m = 0; m < 4; ++m) {
        if (k == 1 && m == 0) continue;  // the end itself
        Vec y = moved(b.x[k - 1], 0.25 * m, step);
        const double e = model_.energy(y);
        if (e > top) top = e, x = std::move(y), along = moved(step, 1 / std::max(normv(step), 1e-300) - 1, step);
      }
    }
    return top;
  }
  /// The improved tangent, G. Henkelman, H. Jonsson, J. Chem. Phys. 113, 9978 (2000)
  static Vec tangent(const Band& b, std::size_t k) {
    const Vec p = moved(b.x[k + 1], -1, b.x[k]), m = moved(b.x[k], -1, b.x[k - 1]);
    const double up = b.E[k + 1] - b.E[k], dn = b.E[k] - b.E[k - 1];
    Vec t(p.size());
    if (up > 0 && dn > 0) t = p;
    else if (up < 0 && dn < 0) t = m;
    else {
      const double hi = std::max(std::abs(up), std::abs(dn)), lo = std::min(std::abs(up), std::abs(dn));
      const double cp = up + dn > 0 ? hi : lo, cm = up + dn > 0 ? lo : hi;
      for (std::size_t i = 0; i < t.size(); ++i) t[i] = cp * p[i] + cm * m[i];
    }
    const double n = normv(t);
    if (n < 1e-14) t = moved(p, 1, m);
    const double c = 1 / std::max(normv(t), 1e-300);
    for (double& e : t) e *= c;
    return t;
  }

  /// Hessian of the model at x, overall translations and rotations moved to a high curvature
  Matrix hessian(const Vec& x) const {
    const std::size_t n3 = x.size();
    Matrix H(n3, n3);
#pragma omp parallel for schedule(dynamic, 1)
    for (std::ptrdiff_t cc = 0; cc < (std::ptrdiff_t)n3; ++cc) {
      const std::size_t c = (std::size_t)cc;
      Vec p(x), m(x), gp, gm;
      p[c] += 2e-3, m[c] -= 2e-3;
      model_.energy(p, &gp), model_.energy(m, &gm);
      for (std::size_t i = 0; i < n3; ++i) H(i, c) = (gp[i] - gm[i]) / 4e-3;
    }
    for (std::size_t i = 0; i < n3; ++i)
      for (std::size_t j = 0; j < i; ++j) H(i, j) = H(j, i) = 0.5 * (H(i, j) + H(j, i));
    const std::vector<Vec> rigid = opt::rigid_motions(x);
    Matrix P(n3, n3);
    for (std::size_t i = 0; i < n3; ++i) {
      P(i, i) = 1;
      for (std::size_t j = 0; j < n3; ++j)
        for (const Vec& r : rigid) P(i, j) -= r[i] * r[j];
    }
    H = la::gemm(P, false, la::gemm(H, false, P, false), false);
    for (std::size_t i = 0; i < n3; ++i)
      for (std::size_t j = 0; j < n3; ++j)
        for (const Vec& r : rigid) H(i, j) += 1e3 * r[i] * r[j];
    return H;
  }

  /// Follows the mode closest to `mode` uphill and all others downhill (partitioned RFO). False: it left the known region or
  /// did not end where exactly one curvature is negative.
  bool find_saddle(Vec& x, Vec& mode) const {
    const std::size_t n3 = x.size();
    const Vec x0 = x;
    for (int it = 0; it < 60; ++it) {
      Vec g, w;
      model_.energy(x, &g);
      const Matrix V = la::eigh(hessian(x), w);
      const Vec o = columns(V, mode), gt = columns(V, g);
      std::size_t up = 0;  // of the negative curvatures: with all to choose from it climbed the wall of a bond
      for (std::size_t k = 1; k < n3 && w[k] < 0; ++k)
        if (std::abs(o[k]) > std::abs(o[up])) up = k;
      for (std::size_t i = 0; i < n3; ++i) mode[i] = V(i, up);
      if (po_.verbosity > 1)
        std::printf("path:   climb %d: E %.6f, gmax %.1e, curvatures %.4f %.4f %.4f, uphill %d\n", it, model_.energy(x), per_atom(g).second, w[0], w[1], w[2], (int)up);
      if (per_atom(g).second < 2e-5) return w[0] < -1e-4 && w[1] > -1e-4;
      // two level shifts: the highest root along `up`, the lowest one for the rest (w > 500: rigid motions)
      const double lup = 0.5 * (w[up] + std::sqrt(w[up] * w[up] + 4 * gt[up] * gt[up])), top = std::min(0.0, w[up == 0 ? 1 : 0]);
      const auto excess = [&](double l) {  // rises with l: sum gt^2 / (l - w) = l at the root
        double s = l;
        for (std::size_t k = 0; k < n3; ++k)
          if (k != up && w[k] < 500) s -= gt[k] * gt[k] / (l - w[k]);
        return s;
      };
      double lo = top - normv(gt) - 1e-6, hi = top - 1e-10;
      for (int r = 0; r < 80; ++r) {
        const double mid = 0.5 * (lo + hi);
        (excess(mid) < 0 ? lo : hi) = mid;
      }
      Vec s(n3, 0.0);
      for (std::size_t k = 0; k < n3; ++k) {
        const double den = w[k] - (k == up ? lup : lo);
        if (w[k] > 500 || std::abs(den) < 1e-12) continue;
        for (std::size_t i = 0; i < n3; ++i) s[i] -= gt[k] / den * V(i, k);
      }
      x = moved(std::move(x), std::min(1.0, 0.2 / std::max(normv(s), 1e-300)), s);
      double sd = 0;
      model_.energy(x, nullptr, &sd);
      if (sd > kTrust || per_atom(moved(x, -1, x0)).second > kFar) return false;
    }
    return false;
  }
  /// One point uphill: along its coordinate or direction, everything else downhill, until the curvature along the way is
  /// negative; then as find_saddle. False: it stopped where the model is not sure, or after 60 steps; b.saddle is where
  bool climb(Band& b) const {
    Vec& x = b.saddle;
    const std::size_t n3 = x.size();
    const Vec x0 = x;
    for (int it = 0; it < 60 && !b.over; ++it) {
      Vec t(b.direction), g, w;
      if (b.along) t.assign(n3, 0.0), opt::ic_derivative(*b.along, x, t.data());
      const double c = b.sign / normv(t);
      for (double& v : t) v *= c;
      model_.energy(x, &g);
      const Matrix H = hessian(x), V = la::eigh(H, w);
      const Vec o = columns(V, t);
      std::size_t up = 0;
      for (std::size_t k = 1; k < n3 && w[k] < 0; ++k)
        if (std::abs(o[k]) > std::abs(o[up])) up = k;
      if (w[up] < -1e-3 && std::abs(o[up]) > 0.4) {
        b.over = true, b.mode.assign(n3, 0.0);
        for (std::size_t i = 0; i < n3; ++i) b.mode[i] = V(i, up);
        break;
      }
      // downhill across t with positive curvatures, a fixed stride along it
      Vec s(n3, 0.0);
      const double gt = dotv(g, t);
      const Vec across = columns(V, moved(g, -gt, t));
      for (std::size_t k = 0; k < n3; ++k)
        if (w[k] < 500)
          for (std::size_t i = 0; i < n3; ++i) s[i] -= across[k] / std::max(std::abs(w[k]), 0.02) * V(i, k);
      s = moved(s, -dotv(s, t), t);
      x = moved(moved(std::move(x), std::min(1.0, 0.2 / std::max(normv(s), 1e-300)), s), kStride, t);
      double sd = 0;
      model_.energy(x, nullptr, &sd);
      if (sd > kTrust || per_atom(moved(x, -1, x0)).second > kFar) return false;
    }
    return b.over && find_saddle(x, b.mode);
  }
  static Vec columns(const Matrix& V, const Vec& a) {  // V^T a
    Vec r(V.cols, 0.0);
    for (std::size_t i = 0; i < V.rows; ++i)
      for (std::size_t k = 0; k < V.cols; ++k) r[k] += V(i, k) * a[i];
    return r;
  }

  // ---- one round

  void round() {
    ++res_.rounds;
    std::vector<Vec> focus;
    for (const Band& b : bands_)
      if (!b.done) b.x.empty() ? focus.push_back(b.saddle) : (void)focus.insert(focus.end(), b.x.begin(), b.x.end());
    model_.fit(focus);
    std::vector<Want> want;
    Unsure unsure;
    for (std::size_t i = 0; i < bands_.size(); ++i) {
      Band& b = bands_[i];
      if (b.done) continue;
      if (b.rounds >= kRounds) {
        say("path: band %d given up after %d rounds\n", (int)i, b.rounds);
        b.done = true;
        continue;
      }
      if (b.x.empty()) {
        if ((int)want.size() >= po_.workers) continue;  // its turn comes in the next round
        ++b.rounds;
        const Vec before = b.saddle;
        b.has_saddle = climb(b);
        const bool lost = model_.energy(b.saddle) > b.start_energy + kRise || (!b.has_saddle && normv(moved(b.saddle, -1, before)) < 1e-3);
        const bool asked = std::any_of(want.begin(), want.end(), [&](const Want& w) { return same(w.x, b.saddle, kSameSaddle); });
        if (lost) say("path: way uphill %d given up, E %.6f\n", (int)i, model_.energy(b.saddle));
        if (lost || (b.has_saddle && known_saddle(b.saddle))) b.done = true;
        else if (!asked) want.push_back({b.saddle, b.has_saddle ? (int)i : -1});
        continue;
      }
      relax(b);
      Vec x, along;
      const double top = summit(b, x, along);
      if (++b.rounds > 2 && b.settled && most(b) < kUnsure && top < std::max(b.E.front(), b.E.back()) + 1e-5) {
        edges_.push_back({b.from, b.to, -1});  // nothing to climb over between the two
        b.done = true;
        continue;
      }
      // from the last one if there was one: the band may lose a saddle that is all but found
      b.has_saddle = b.has_saddle && find_saddle(b.saddle, b.mode);
      if (!b.has_saddle) {
        b.saddle = std::move(x), b.mode = std::move(along);
        b.has_saddle = find_saddle(b.saddle, b.mode);
      }
      if (b.has_saddle && known_saddle(b.saddle)) {
        b.done = true;
        continue;
      }
      if (b.has_saddle) {
        model_.energy(b.saddle, nullptr, &b.saddle_sd);
        const bool asked = std::any_of(want.begin(), want.end(), [&](const Want& w) { return same(w.x, b.saddle, kSameSaddle); });
        if (b.saddle_sd < kUnsure && !asked && (int)want.size() < po_.workers) want.push_back({b.saddle, (int)i});
        else if (!asked) unsure.push_back({b.saddle_sd, &b.saddle});
      }
      // the search went where the model knows too little, or in circles: that point tells it the most
      if (!b.has_saddle && most(b) < kUnsure && (int)want.size() < po_.workers) want.push_back({b.saddle, -1});
      ask(b, unsure);
    }
    if (std::all_of(bands_.begin(), bands_.end(), [](const Band& b) { return b.done; })) return;
    std::vector<Vec> x;
    for (const Want& w : want) x.push_back(w.x);
    fill(x, unsure, 0.5 * po_.path_error);
    for (const Want& w : want)
      for (const double c : {kBeside, -kBeside})
        if (w.band >= 0 && (int)x.size() < po_.workers) x.push_back(moved(w.x, c, bands_[(std::size_t)w.band].mode));
    if (x.empty()) {  // nothing left to learn and no transition state
      for (Band& b : bands_) b.done = true;
      return;
    }
    const auto r = compute(x);
    std::string line;
    std::vector<std::size_t> hit;
    for (std::size_t k = 0; k < want.size(); ++k) {
      if (want[k].band < 0) continue;
      const auto [rms, max] = per_atom(r[k].gradient.a);
      char c[96];
      std::snprintf(c, sizeof c, "; saddle of band %d: E %.6f, gmax %.1e", want[k].band, r[k].energy, max);
      line += c;
      if (rms <= po_.convergence.grms && max <= po_.convergence.gmax) hit.push_back(k);
    }
    double error = 0;
    int left = 0;
    for (const Band& b : bands_)
      if (!b.done) error = std::max(error, most(b)), ++left;
    char sure[48] = "";
    if (error > 0) std::snprintf(sure, sizeof sure, ", model error %.1e", error);
    say("path: round %d, %d evaluations, %d open%s%s\n", res_.rounds, res_.evaluations, left, sure, line.c_str());
    if (!hit.empty()) confirm(want, r, hit);
  }

  static void ask(const Band& b, Unsure& unsure) {
    for (std::size_t k = 1; k + 1 < b.x.size(); ++k)
      if (b.wish[k].empty()) unsure.push_back({b.sd[k], &b.x[k]});
      else unsure.push_back({b.wish_sd[k], &b.wish[k]});
  }
  /// Adds the points of the largest error to x until every worker has one; none that a point of x already explains
  void fill(std::vector<Vec>& x, Unsure unsure, double least) const {
    const auto discount = [&](const Vec& y) {
      for (auto& [sd, p] : unsure) {
        const double c = model_.correlation(*p, y);
        sd *= std::sqrt(std::max(1 - c * c, 0.0));
      }
    };
    for (const Vec& y : x) discount(y);
    while ((int)x.size() < po_.workers && !unsure.empty()) {
      const auto b = std::max_element(unsure.begin(), unsure.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
      if (b->first < least) break;
      x.push_back(*b->second);
      discount(*b->second);
    }
  }

  bool known_saddle(const Vec& x) const {
    return std::any_of(res_.saddles.begin(), res_.saddles.end(),
                       [&](const PathSaddle& s) { return same(x, positions(s.molecule), kSameSaddle); });
  }

  /// The computed gradients vanish at the points `hit`: the curvature along the reaction, then both sides downhill
  void confirm(const std::vector<Want>& want, const std::vector<EnergyGradient>& r, const std::vector<std::size_t>& hit) {
    std::vector<Vec> focus;
    for (std::size_t k : hit) focus.push_back(want[k].x);
    model_.fit(focus);
    std::vector<Vec> x, mode;
    for (std::size_t k : hit) {
      Vec w;
      const Matrix V = la::eigh(hessian(want[k].x), w);
      Vec m(V.rows);
      for (std::size_t i = 0; i < V.rows; ++i) m[i] = V(i, 0);
      x.push_back(moved(want[k].x, kModeStep, m)), x.push_back(moved(want[k].x, -kModeStep, m));
      mode.push_back(std::move(m));
    }
    const auto side = compute(x);
    std::vector<Vec> start;
    std::vector<Matrix> curvature;
    std::vector<std::size_t> of;
    for (std::size_t h = 0; h < hit.size(); ++h) {
      const Want& w = want[hit[h]];
      Band& b = bands_[(std::size_t)w.band];
      const double c = (dotv(side[2 * h].gradient.a, mode[h]) - dotv(side[2 * h + 1].gradient.a, mode[h])) / (2 * kModeStep);
      if (!(c < 0)) {  // a minimum or a shoulder, which the model has learned now
        say("path: band %d: curvature %.1e at the stationary point, no transition state\n", w.band, c);
        b.done = ++b.tries >= 3;
        continue;
      }
      b.done = true;
      if (known_saddle(w.x)) continue;
      PathSaddle s;
      s.molecule = at_positions(mol_, w.x), s.energy = r[hit[h]].energy, s.gradient = r[hit[h]].gradient;
      s.mode = mode[h], s.curvature = c;
      of.push_back(res_.saddles.size());
      res_.saddles.push_back(std::move(s));
      start.push_back(moved(w.x, kDownhill, mode[h])), start.push_back(moved(w.x, -kDownhill, mode[h]));
      curvature.insert(curvature.end(), 2, positive(w.x));
    }
    const auto down = minimise(start, curvature, 60);
    for (std::size_t h = 0; h < of.size(); ++h) {
      PathSaddle& s = res_.saddles[of[h]];
      s.from = minimum(down[2 * h + 1]), s.to = minimum(down[2 * h]);
      if (s.from > s.to) {
        std::swap(s.from, s.to);
        for (double& v : s.mode) v = -v;
      }
      if (s.from >= 0 && s.from != s.to) edges_.push_back({s.from, s.to, (int)of[h]});
      say("path: transition state %d, E %.6f, curvature %.4f, between minima %d and %d, %d evaluations\n", (int)of[h], s.energy, s.curvature,
          s.from, s.to, res_.evaluations);
    }
  }
  /// A direction in which the energy falls from the stationary point x with the gradient g; empty if none is found
  Vec descent(const Vec& x, const Vec& g) {
    const auto soft = softest(x, g);
    return !soft.empty() && soft[0].first < -5e-4 ? soft[0].second : Vec();
  }
  /// The gradient computed at x
  Vec computed(const Vec& x) {
    model_.fit({x});
    Vec g;
    model_.energy(x, &g);
    return g;
  }
  /// Curvatures at x (gradient g) and their directions, the lowest first: the softest modes of the model are computed. Those it
  /// knows nothing about are soft for it, so that they come first. Ends with the first negative one
  std::vector<std::pair<double, Vec>> softest(const Vec& x, const Vec& g) {
    std::vector<std::pair<double, Vec>> found;
    std::vector<Vec> seen;
    for (int turn = 0; turn < 3; ++turn) {
      model_.fit({x});
      Vec w;
      const Matrix V = la::eigh(hessian(x), w);
      std::vector<Vec> v, y;
      for (std::size_t k = 0; k < V.cols && (int)v.size() < std::max(po_.workers, 2); ++k) {
        Vec m(V.rows);
        for (std::size_t i = 0; i < V.rows; ++i) m[i] = V(i, k);
        double known = 0;
        for (const Vec& s : seen) known += dotv(s, m) * dotv(s, m);
        if (known > 0.5 || w[k] > 0.1) continue;
        y.push_back(moved(x, kProbe, m)), v.push_back(std::move(m));
      }
      if (v.empty()) break;
      const auto r = compute(y);
      for (std::size_t k = 0; k < v.size(); ++k) {
        seen.push_back(v[k]);
        found.emplace_back((dotv(r[k].gradient.a, v[k]) - dotv(g, v[k])) / kProbe, v[k]);
      }
      std::stable_sort(found.begin(), found.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
      if (found[0].first < -5e-4) break;
    }
    return found;
  }
  /// The minimum known at x, -1: none
  int minimum_at(const Vec& x, double energy, double least) const {
    for (std::size_t k = 0; k < res_.minima.size(); ++k)
      if (std::abs(res_.minima[k].energy - energy) < kSameEnergy && same(x, at((int)k), least)) return (int)k;
    return -1;
  }
  /// Bonds of x, by the rule of the internal coordinates
  std::vector<char> bonds(const Vec& x) const {
    const Vec q = geo_.q(x);
    std::vector<char> b(q.size());
    for (std::size_t k = 0; k < q.size(); ++k) b[k] = q[k] > std::exp(-1.7 * 0.3);
    return b;
  }
  /// The end of a way downhill as a minimum: a known one or a new one
  int minimum(OptResult o) {
    Vec x = positions(o.molecule);
    int k = minimum_at(x, o.energy, kSameMinimum);
    if (k >= 0) return k;
    if (!o.converged) {  // molecules drifting apart: the known minimum with the same bonds, if there is one
      double best = std::numeric_limits<double>::infinity();
      for (std::size_t m = 0; m < res_.minima.size(); ++m) {
        const double d = model_.difference(x, at((int)m));
        if (bonds(x) == bonds(at((int)m)) && d < best) best = d, k = (int)m;
      }
      say("path: a way downhill did not converge, E %.6f: %s\n", o.energy, k >= 0 ? "taken as the minimum with the same bonds" : "kept as it is");
      if (k >= 0) return k;
    }
    // a way that keeps a symmetry can end on a ridge (the boat of cyclohexene)
    for (int turn = 0; turn < 3; ++turn) {
      const Vec off = descent(x, o.gradient.a);
      if (off.empty()) break;
      say("path: E %.6f is no minimum, on along a soft mode\n", o.energy);
      const auto r = minimise({moved(x, 3 * kProbe, off), moved(x, -3 * kProbe, off)});
      std::size_t side = 0;
      for (std::size_t m = 0; m < 2; ++m)
        if ((k = minimum_at(positions(r[m].molecule), r[m].energy, kSameMinimum)) >= 0) return k;
      if (r[1].energy < r[0].energy - 1e-6) side = 1;
      o = r[side], x = positions(o.molecule);
    }
    res_.minima.push_back({o.molecule, o.energy});
    say("path: new minimum %d, E %.6f\n", (int)res_.minima.size() - 1, o.energy);
    return (int)res_.minima.size() - 1;
  }

  // ---- the minima as a graph

  /// Per minimum the lowest one it is connected to
  std::vector<int> parts() const {
    std::vector<int> c(res_.minima.size());
    for (std::size_t i = 0; i < c.size(); ++i) c[i] = (int)i;
    for (bool again = true; again;) {
      again = false;
      for (const PathStep& e : edges_) {
        int &u = c[(std::size_t)e.from], &v = c[(std::size_t)e.to];
        if (u != v) u = v = std::min(u, v), again = true;
      }
    }
    return c;
  }
  /// New bands from what is reached from each end to the closest minimum outside. False: connected, or nothing left to try
  bool link() {
    const std::vector<int> c = parts();
    if (c[0] == c[1]) return false;
    bool any = false;
    for (const int end : {0, 1}) {
      double best = std::numeric_limits<double>::infinity();
      std::pair<int, int> p{-1, -1};
      for (int i = 0; i < (int)c.size(); ++i)
        for (int j = 0; j < (int)c.size(); ++j) {
          const std::pair<int, int> ij{std::min(i, j), std::max(i, j)};
          if (c[(std::size_t)i] != c[(std::size_t)end] || c[(std::size_t)j] == c[(std::size_t)end] || tried_.count(ij)) continue;
          const double d = normv(moved(geo_.q(at(i)), -1, geo_.q(at(j))));
          if (d < best) best = d, p = ij;
        }
      if (p.first < 0) continue;
      tried_.insert(p);
      add_band(p.first, p.second, geo_.path(at(p.first), at(p.second), po_.images));
      say("path: new band %d between minima %d and %d\n", (int)bands_.size() - 1, p.first, p.second);
      any = true;
    }
    return any;
  }
  double height(const PathStep& e) const {
    return e.saddle >= 0 ? res_.saddles[(std::size_t)e.saddle].energy
                         : std::max(res_.minima[(std::size_t)e.from].energy, res_.minima[(std::size_t)e.to].energy);
  }
  /// The way from minimum 0 to 1 whose highest point is lowest, of those the one with the fewest steps
  void route() {
    const std::size_t n = res_.minima.size();
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<std::pair<double, int>> cost(n, {inf, 0});
    std::vector<int> by(n, -1);
    cost[0] = {-inf, 0};
    const auto pass = [&](int u, int v, std::size_t e) {
      const auto& from = cost[(std::size_t)u];
      if (from.first == inf) return;
      const std::pair<double, int> c{std::max(from.first, height(edges_[e])), from.second + 1};
      if (c < cost[(std::size_t)v]) cost[(std::size_t)v] = c, by[(std::size_t)v] = (int)e;
    };
    for (std::size_t it = 0; it < n; ++it)
      for (std::size_t e = 0; e < edges_.size(); ++e) pass(edges_[e].from, edges_[e].to, e), pass(edges_[e].to, edges_[e].from, e);
    res_.connected = cost[1].first < inf;
    if (!res_.connected) return;
    for (int v = 1; v != 0;) {
      const PathStep& e = edges_[(std::size_t)by[(std::size_t)v]];
      const int u = e.from == v ? e.to : e.from;
      res_.route.insert(res_.route.begin(), PathStep{u, v, e.saddle});
      v = u;
    }
    res_.barrier = cost[1].first - res_.minima[0].energy;
  }

  /// The images along the route: bands between its minima and saddles, more points computed where the model is not sure
  void images() {
    bands_.clear();
    for (const PathStep& s : res_.route) {
      std::vector<Vec> stop{at(s.from)};
      if (s.saddle >= 0) stop.push_back(positions(res_.saddles[(std::size_t)s.saddle].molecule));
      stop.push_back(at(s.to));
      for (std::size_t k = 0; k + 1 < stop.size(); ++k) {
        add_band(-1, -1, geo_.path(stop[k], stop[k + 1], std::max(1, po_.images / (int)(stop.size() - 1))));
      }
    }
    for (;;) {
      std::vector<Vec> focus;
      for (const Band& b : bands_) focus.insert(focus.end(), b.x.begin(), b.x.end());
      model_.fit(focus);
      Unsure unsure;
      double error = 0;
      for (Band& b : bands_) {
        relax(b);
        ask(b, unsure), error = std::max(error, most(b));
      }
      if (error < po_.path_error || full()) break;
      std::vector<Vec> x;
      fill(x, unsure, 0.5 * po_.path_error);
      ++res_.rounds;
      compute(x);
      say("path: images, %d evaluations, model error %.1e\n", res_.evaluations, error);
    }
    double s = 0;
    for (const Band& b : bands_)
      for (std::size_t k = res_.images.empty() ? 0 : 1; k < b.x.size(); ++k) {
        Vec x = b.x[k];
        if (!res_.images.empty()) {
          const Vec before = positions(res_.images.back().molecule);
          x = opt::superimpose(before, x);
          s += normv(moved(x, -1, before));
        }
        res_.images.push_back({at_positions(mol_, x), b.E[k], b.sd[k], s});
      }
  }

  /// Every image between two stops of the route minimised across the path
  void relax_images() {
    std::vector<std::size_t> of;
    for (std::size_t k = 1; k + 1 < res_.images.size(); ++k)
      if (res_.images[k].error > 0) of.push_back(k);
    std::vector<Vec> x;
    for (const PathImage& i : res_.images) x.push_back(positions(i.molecule));
    std::vector<Matrix> curvature;
    for (std::size_t k : of) curvature.push_back(positive(x[k]));
    std::vector<OptResult> r(of.size());
    parallel((int)of.size(), po_.workers, [&](int i, int w) {
      const std::size_t k = of[(std::size_t)i];
      OptOptions oo;
      oo.convergence = po_.convergence, oo.hessian = curvature[(std::size_t)i], oo.max_steps = 40;
      oo.hold_direction = moved(x[k + 1], -1, x[k - 1]);
      r[(std::size_t)i] = optimize(at_positions(mol_, x[k]), [&](const Molecule& m) { return checked(m, w); }, oo);
    });
    if (engine_.commit) engine_.commit();
    int left = 0;
    for (std::size_t i = 0; i < of.size(); ++i) {
      PathImage& p = res_.images[of[i]];
      res_.evaluations += r[i].evaluations, left += !r[i].converged;
      p.molecule = r[i].molecule, p.energy = r[i].energy, p.error = 0;
    }
    for (std::size_t k = 1; k < res_.images.size(); ++k)
      res_.images[k].s = res_.images[k - 1].s + normv(moved(positions(res_.images[k].molecule), -1, positions(res_.images[k - 1].molecule)));
    say("path: %d images minimised across the path, %d not converged, %d evaluations\n", (int)of.size(), left, res_.evaluations);
  }
  /// The model's Hessian at x with every curvature positive, to start a minimisation
  Matrix positive(const Vec& x) const {
    Vec e;
    const Matrix V = la::eigh(hessian(x), e);
    Matrix A(V);
    for (std::size_t i = 0; i < V.rows; ++i)
      for (std::size_t k = 0; k < V.cols; ++k) A(i, k) *= std::min(std::max(std::abs(e[k]), 0.01), 10.0);
    return la::gemm(A, false, V, true);
  }

  PathOptions po_;
  Engine engine_;
  Molecule mol_;
  opt::Surrogate model_;
  Geodesic geo_;
  std::vector<Band> bands_;
  std::vector<PathStep> edges_;
  std::set<std::pair<int, int>> tried_;
  PathResult res_;
};

}  // namespace

PathResult find_path(const Molecule& a, const Molecule& b, const EnergyGradientFunction& f, const PathOptions& po) {
  if (!f) throw std::invalid_argument("find_path: no energy function");
  return Search(a, b, {[&](const Molecule& m, int) { return f(m); }, {}}, po).run(positions(a), positions(b));
}

namespace {
/// Energies and gradients of make(m) for a search
Engine scf_engine(const SCFFactory& make, const PathOptions& po, const EnergyGradientFunction& add) {
  if (!make) throw std::invalid_argument("reaction path: no SCF factory");
  // Orbitals to start from: those of finished batches and the worker's own of this one, not those of other workers, whose
  // order in time varies from run to run
  using Start = std::pair<Vec, Wavefunction>;
  constexpr std::size_t kKept = 60;
  struct Store {
    std::vector<Start> known;
    std::vector<std::vector<Start>> fresh;
  };
  const auto store = std::make_shared<Store>();
  store->fresh.resize((std::size_t)std::max(1, po.workers));
  Engine e;
  e.f = [store, make, add, response = po.grid_response](const Molecule& m, int w) {
    SCF scf = make(m);
    const Vec x = positions(m);
    std::vector<Start>& own = store->fresh[(std::size_t)w];
    const Start* best = nullptr;
    double least = std::sqrt((double)m.atoms.size());  // further away than an RMS of 1 bohr: a new guess
    for (const std::vector<Start>* v : {&store->known, &own})
      for (const Start& s : *v) {
        const double d = normv(moved(s.first, -1, x));
        if (d < least) least = d, best = &s;
      }
    if (best) {
      Wavefunction g = best->second;
      if (opt::reorthonormalise(g, scf.overlap())) scf.set_guess(g);
    }
    Result r = scf.run();
    EnergyGradient eg{r.energy, scf.gradient(r, response), r.iterations};
    if (add) {
      const EnergyGradient d = add(m);
      if (d.gradient.a.size() != eg.gradient.a.size()) throw std::invalid_argument("reaction path: the added gradient is not natom x 3");
      eg.energy += d.energy;
      for (std::size_t k = 0; k < d.gradient.a.size(); ++k) eg.gradient.a[k] += d.gradient.a[k];
    }
    if (own.size() >= 4) own.erase(own.begin());
    own.emplace_back(x, std::move(r.wfn));
    return eg;
  };
  e.commit = [store] {
    auto& [known, fresh] = *store;
    for (auto& v : fresh) {
      for (Start& s : v) known.push_back(std::move(s));
      v.clear();
    }
    if (known.size() > kKept) known.erase(known.begin(), known.end() - (std::ptrdiff_t)kKept);
  };
  return e;
}
/// The options and the factory of the overloads with a basis: threads and memory shared by the workers
SCFFactory shared(const std::string& basis, Options o, const PathOptions& po) {
  o.threads = std::max(1, (o.threads > 0 ? o.threads : omp_get_max_threads()) / std::max(1, po.workers));
  o.memory_mb /= std::max(1, po.workers);
  return [basis, o](const Molecule& m) {
    SCF scf(m, load_basis(m, basis), o);
    std::vector<bite::EcpCenter> ecp = load_ecp(m, basis);
    if (!ecp.empty()) scf.set_ecp(std::move(ecp));
    return scf;
  };
}
Molecule no_cores(Molecule m) {  // set_ecp sets them again
  m.ncore.clear();
  return m;
}
}  // namespace

PathResult find_path_scf(const Molecule& a, const Molecule& b, const SCFFactory& make, const PathOptions& po, const EnergyGradientFunction& add) {
  return Search(a, b, scf_engine(make, po, add), po).run(positions(a), positions(b));
}

PathResult find_path(const Molecule& a, const Molecule& b, const std::string& basis, const Options& o, const PathOptions& po) {
  return find_path_scf(no_cores(a), no_cores(b), shared(basis, o, po), po);
}

PathResult find_saddles(const Molecule& start, const EnergyGradientFunction& f, const SaddleStart& s, const PathOptions& po) {
  if (!f) throw std::invalid_argument("find_saddles: no energy function");
  return Search(start, start, {[&](const Molecule& m, int) { return f(m); }, {}}, po).climb_from(positions(start), s);
}

PathResult find_saddles_scf(const Molecule& start, const SCFFactory& make, const SaddleStart& s, const PathOptions& po, const EnergyGradientFunction& add) {
  return Search(start, start, scf_engine(make, po, add), po).climb_from(positions(start), s);
}

PathResult find_saddles(const Molecule& start, const std::string& basis, const Options& o, const SaddleStart& s, const PathOptions& po) {
  return find_saddles_scf(no_cores(start), shared(basis, o, po), s, po);
}

}  // namespace dusk
