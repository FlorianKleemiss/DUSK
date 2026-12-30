// Internal: the symmetry group of a molecule and its action on a basis set (docs/symmetry.md).
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <bite/basis.hpp>

#include "dusk/matrix.hpp"
#include "dusk/symmetry.hpp"

namespace dusk {

/// Operations that hold exactly (to rounding) for a molecule.
class SymmetryGroup {
 public:
  /// Throws std::invalid_argument (operation index and residual in the message) unless every W is orthogonal, the set
  /// is a group with the identity and every operation maps the atoms one to one onto atoms of the same Z and ncore.
  SymmetryGroup(std::vector<SymmetryOperation> ops, const Molecule& mol);
  std::size_t order() const { return ops_.size(); }
  const std::vector<SymmetryOperation>& ops() const { return ops_; }
  /// atom_image()[g][a]: the atom that operation g moves atom a to
  const std::vector<std::vector<std::size_t>>& atom_image() const { return image_; }
  /// lowest index of every orbit, and the size of that orbit
  const std::vector<std::size_t>& unique_atoms() const { return unique_; }
  const std::vector<std::size_t>& orbit_sizes() const { return sizes_; }
  const std::vector<std::array<double, 3>>& positions() const { return pos_; }
  /// per atom the size of its orbit if it is the unique one, else 0 (dft::make_grid's multiplicity)
  std::vector<double> atom_weights() const {
    std::vector<double> m(pos_.size(), 0.0);
    for (std::size_t i = 0; i < unique_.size(); ++i) m[unique_[i]] = static_cast<double>(sizes_[i]);
    return m;
  }
  /// natom x 3 gradient projected onto the invariant ones: g_a = (1/h) sum_g W_g^T g_(g a)
  Matrix project_gradient(const Matrix& g) const;

 private:
  std::vector<SymmetryOperation> ops_;
  std::vector<std::vector<std::size_t>> image_;
  std::vector<std::size_t> unique_, sizes_;
  std::vector<std::array<double, 3>> pos_;
};

/// The same operations (W and t bit for bit) in the same order
bool same_operations(const SymmetryGroup& a, const SymmetryGroup& b);

/// (2l+1) x (2l+1) row-major block D_l(W), l = 0..10, in BITE's order of the real solid harmonics.
std::vector<double> rotation_block(int l, const std::array<double, 9>& W);

/// The action of a group on a spherical basis: g chi_m = sum_n chi_n T(g)_nm.
class BasisSymmetry {
 public:
  /// Throws std::invalid_argument for a Cartesian basis, a shell that does not sit on its owner atom, or equivalent
  /// atoms that carry different shells.
  BasisSymmetry(const SymmetryGroup& group, const bite::Basis& basis);
  const std::vector<std::vector<std::size_t>>& shell_image() const { return image_; }  ///< [g][shell]
  const std::vector<std::size_t>& unique_shells() const { return unique_; }
  const std::vector<std::size_t>& orbit_sizes() const { return sizes_; }
  /// Per shell pair i >= j (index i (i + 1) / 2 + j): the size of its orbit for the pair that stands for it, else 0
  std::vector<std::size_t> pair_orbits() const;
  /// (1/h) sum_g T(g)^T X T(g); the same bits for every thread count, exactly symmetric for symmetric X.
  Matrix average(const Matrix& X, int threads) const;
  double asymmetry(const Matrix& X, int threads) const;  ///< max |X - average(X)|
  /// An invariant vector over the basis (v_(g s) = D_l(g) v_s, as gamma_P = sum D (mn|P) of an invariant D): the shells
  /// that are not unique are filled from their unique one
  void expand(double* v) const;
  /// The values on the unique shells of the group average of the vector v (in place; the other shells are left as they are)
  void average_unique(double* v) const;
  Matrix matrix(int g) const;                            ///< dense T(g), for tests
  /// max |T(g)^T X T(g) - X|, one operation alone; NaN for a non-finite element
  double residual(std::size_t g, const Matrix& X) const;

 private:
  struct Shell {
    int l, ncontr;
    std::size_t offset;
  };
  std::size_t nbf_ = 0;
  std::vector<Shell> shells_;
  std::vector<std::vector<std::size_t>> image_;
  std::vector<std::vector<std::vector<double>>> D_;  // [g][l], empty for an l the basis does not have
  std::vector<std::size_t> unique_, sizes_;
};

}  // namespace dusk
