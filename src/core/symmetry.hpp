// Internal: the point group of a molecule and its action on the basis functions (Options::symmetry). A matrix that
// belongs to a totally symmetric density is the average over the group of the part one atom per orbit contributes
// (grid points of that atom, shell pairs of one pair per orbit), so only that part is computed.
#pragma once

#include <array>
#include <memory>
#include <vector>

#include <bite/basis.hpp>

#include "dusk/scf.hpp"

namespace dusk {

struct Symmetry {
  std::vector<std::array<double, 9>> rot;  ///< orthogonal matrices about the centre of the atoms, row-major, the identity first
  std::vector<std::vector<int>> image;     ///< image[g][A]: the atom g puts atom A on
  std::vector<int> orbit;                  ///< per atom: the size of its orbit for the atom that stands for it, 0 for the others
  std::size_t order() const { return rot.size(); }
};

/// The operations that put every atom within tol (bohr) of an atom of the same kind and map the coordinate axes onto each
/// other (as every crystal system but the trigonal and hexagonal has them in its usual setting). Null when there is only the identity,
/// for linear molecules and when the operations found do not form a group (a structure at the edge of tol).
std::shared_ptr<const Symmetry> find_symmetry(const Molecule& mol, double tol = 1e-5);

/// Puts the atoms on exactly symmetric positions (the average over the operations of find_symmetry); false: nothing to move.
/// J of an orbit's shell pairs is made from one of them, so atoms off their images cost energy at once: 2e-10 bohr moved
/// 476 atoms by 2e-5 Eh, exact positions leave 2e-9 Eh.
bool symmetrise(Molecule& mol);

/// The group acting on the functions of one basis.
class SymmetryMap {
 public:
  /// Throws std::invalid_argument when atoms of one orbit carry different shells.
  SymmetryMap(const bite::Basis& basis, std::shared_ptr<const Symmetry> group);
  /// m <- (1/h) sum_g T_g m T_g^T
  void average(Matrix& m, int threads) const;
  /// v <- (1/h) sum_g T_g v
  void average(double* v) const;
  /// Per shell pair i >= j (index i (i + 1) / 2 + j): the size of its orbit for the pair that stands for it, else 0
  std::vector<int> pair_orbits() const;
  std::size_t order() const { return group_->order(); }

 private:
  struct Sh {
    std::size_t offset;
    int l, nc, nf;  // contractions, functions per contraction
  };
  const double* rep(std::size_t g, int l) const { return rep_[g][(std::size_t)l].data(); }
  std::shared_ptr<const Symmetry> group_;
  std::size_t n_ = 0;
  std::vector<Sh> sh_;
  std::vector<std::vector<std::size_t>> to_, from_;     // [g][shell]: where g puts it, what g puts there
  std::vector<std::vector<std::vector<double>>> rep_;   // [g][l]: D(m', m), g chi_m = sum_m' D(m', m) chi_m'
};

}  // namespace dusk
