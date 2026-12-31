// Internal: a Gaussian process of the energy trained on energies and gradients, the cheap model of the reaction path search
// (dusk/path.hpp, docs/reaction-path.md).
#pragma once

#include <vector>

#include "dusk/matrix.hpp"

namespace dusk::opt {

/// Matern 5/2 kernel in the scaled inverse distances phi_ij = (R_i + R_j) / r_ij (covalent radii): no change under translation
/// and rotation, and stiff where atoms come close. Inverse distances: Koistinen, Asgeirsson, Vehtari, Jonsson, J. Chem. Theory
/// Comput. 15, 6738 (2019). The length is fixed: maximum likelihood ran to 0.1 or 8 in searches of 10 to 16 atoms, and
/// 1.3 to 2 predicted points not yet seen best in all of them (docs/reaction-path.md).
class Surrogate {
 public:
  using Vec = std::vector<double>;
  explicit Surrogate(const std::vector<int>& Z);
  /// One computed geometry: x and g with 3N entries (bohr, hartree/bohr). fit() makes it count.
  void add(const Vec& x, double energy, const Vec& g);
  std::size_t size() const { return x_.size(); }
  const Vec& point(std::size_t a) const { return x_[a]; }
  /// The weights, from the points closest to those of `focus` where there are more than the model can take (all: empty; never
  /// fewer than those of focus and 10). Throws std::runtime_error when the
  /// covariance is not positive definite.
  void fit(const std::vector<Vec>& focus = {});
  /// Sets of weights beside each other, over the same data: fit() and energy() of a thread use the one it has chosen (0 at first), so that several
  /// paths have a model each. A parallel region inside has to choose again in its own threads
  void slots(int n) {
    if ((int)state_.size() < n) state_.resize((std::size_t)n);
  }
  static void use(int slot) { slot_ = slot; }
  static int slot() { return slot_; }
  /// Energy at x; its gradient if g is given; its standard deviation if sd is given (hartree).
  double energy(const Vec& x, Vec* g = nullptr, double* sd = nullptr) const;
  /// Largest |phi_ij - phi'_ij|: 0 for the same structure (or its mirror image), about 0.05 for bonds 5 % apart.
  double difference(const Vec& x, const Vec& y) const;
  /// Correlation of the energies at x and y without data: 1 for the same structure, towards 0 far apart
  double correlation(const Vec& x, const Vec& y) const;

 private:
  struct Pair {
    int i, j;
    double r0;
  };
  Vec phi(const Vec& x) const;
  /// v = J^T d with J = d phi / d x at data point a (v has 3N entries)
  void jt(std::size_t a, const double* d, double* v) const;
  /// Covariance of the data in units of the variance, lower triangle
  Matrix covariance(const std::vector<std::size_t>& use) const;

  std::vector<Pair> pairs_;
  std::size_t n3_;
  std::vector<Vec> x_, g_, phi_, dphi_;  // dphi_: 3 per pair, d phi_ij / d x_i = -d phi_ij / d x_j
  Vec e_;
  struct State {
    std::vector<std::size_t> use;  // the points of the last fit
    double variance = 1.0;
    Matrix L;            // Cholesky factor of the covariance (row-major lower)
    std::vector<Vec> w;  // per data point J beta (pairs)
    Vec alpha;
  };
  std::vector<State> state_{1};
  static inline thread_local int slot_ = 0;
};

}  // namespace dusk::opt
