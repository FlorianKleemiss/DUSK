// Point-group symmetry of a molecule: detection and exact symmetrisation. Conventions: docs/symmetry.md.
#pragma once

#include <array>
#include <vector>

#include "dusk/scf.hpp"

namespace dusk {

/// r -> W r + t (bohr); W row-major orthogonal, proper or improper.
struct SymmetryOperation {
  std::array<double, 9> W;
  std::array<double, 3> t;
};

/// Every operation that maps the molecule onto itself within `tolerance` (bohr), atoms of the same Z and ncore only;
/// identity first. Approximate: pass the result through symmetrise. Linear molecules give the finite subgroup C4v (D4h
/// with an inversion centre) about the axis, a single atom gives Oh. Throws std::invalid_argument for no atoms or a
/// tolerance that is not positive.
std::vector<SymmetryOperation> detect_symmetry(const Molecule& m, double tolerance = 1e-3);

/// Makes `ops` an exact group with a common fixed point and moves the atoms to exactly symmetric positions; returns the
/// largest displacement of an atom (bohr). Throws std::invalid_argument, and changes neither argument, if `ops` do not
/// form a group or do not permute the atoms.
double symmetrise(Molecule& m, std::vector<SymmetryOperation>& ops);

}  // namespace dusk
