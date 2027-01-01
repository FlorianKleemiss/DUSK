// dusk - the UFF force field as an energy for the geometry optimiser: a drawn molecule cleaned up before a quantum-chemical optimisation.
//
//   std::vector<dusk::Bond> bonds = dusk::parse_bonds("1-2:1, 2-3:1.5");       // or dusk::guess_bonds(mol)
//   dusk::OptResult r = dusk::optimize_uff(mol, bonds);                         // or dusk::optimize(mol, dusk::uff(mol, bonds), ...)
//
// Rappe, Casewit, Colwell, Goddard, Skiff, J. Am. Chem. Soc. 114, 10024 (1992), H to Lr: bond stretch, angle bend, torsion, inversion and van
// der Waals terms, no charges. The energy is relative to unstrained bonds and angles and means nothing between different molecules or bond
// lists. docs/geomopt.md, "UFF", lists the atom types, the corrections to the printed formulas and what differs from RDKit's UFF.
#pragma once

#include <string>
#include <vector>

#include "dusk/opt.hpp"

namespace dusk {

/// A bond between atoms a and b (from 0). order: 1, 2, 3, aromatic 1.5; other values > 0 are taken as they are (the paper has 1.41 for an amide C-N)
struct Bond {
  int a, b;
  double order = 1;
};

/// "1-2:1, 2-3:1.5" with atoms from 1; without ":order" a single bond. Throws std::invalid_argument for anything else.
std::vector<Bond> parse_bonds(const std::string& text);

/// Bonds between atoms closer than 1.3 times the sum of their covalent radii, as the optimiser finds them, and orders from the distance divided
/// by that sum: between C, N and O with a free valence (C and N with fewer than 4 neighbours, O with one) below 0.835 triple, below 0.90
/// double, below 0.955 1.5 (aromatic rings, amides, carboxylates); an O or S with one neighbour on P or S, or an S on C, below 0.95 double; all
/// others single. Good for a sensible structure; for a rough drawing give the bonds.
std::vector<Bond> guess_bonds(const Molecule& mol);

/// Parts of the energy, to be added
enum UffTerm { UffBond = 1, UffAngle = 2, UffTorsion = 4, UffInversion = 8, UffVdw = 16, UffAll = 31 };

/// The energy (hartree) and its analytic gradient for the atoms of `mol` in this order. The atom types follow from the elements and
/// bonds; the positions of `mol` only decide whether a metal with four or a centre with five neighbours is planar or tetrahedral, a pyramid or a
/// bipyramid. Throws std::invalid_argument for a bond that is no bond of the molecule and for an atom without parameters (it names the atom).
EnergyGradientFunction uff(const Molecule& mol, const std::vector<Bond>& bonds, int terms = UffAll);
/// The UFF type of every atom ("C_R", "Fe6+2", ...)
std::vector<std::string> uff_types(const Molecule& mol, const std::vector<Bond>& bonds);

/// Options that suit the force field: Cartesian coordinates (the internals cost a second per step for 100 atoms), looser criteria than for a
/// quantum-chemical minimum, up to 2000 evaluations
OptOptions uff_options();
/// dusk::optimize on uff(start, bonds) with the exact Hessian (absolute eigenvalues) every 5 evaluations, a trust radius that grows with the square root
/// of the number of atoms, and every coordinate of the start moved by up to 0.01 bohr, so that a flat drawing of a tetrahedral atom leaves its plane.
/// The start may have atoms on top of each other. `oo.hessian` is not used; the evaluations of the Hessian are not counted.
OptResult optimize_uff(const Molecule& start, const std::vector<Bond>& bonds, const OptOptions& oo = uff_options());

}  // namespace dusk
