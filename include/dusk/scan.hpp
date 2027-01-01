// dusk - relaxed scans: the energy along a bond length, an angle or a dihedral, everything else minimised at every point.
//
//   dusk::RelaxedScanOptions so;
//   so.atoms = {0, 1, 2, 3};                             // 2 atoms: a bond, 3: an angle, 4: a dihedral; from 0
//   so.from = 0, so.to = 3.14159265, so.points = 13;     // bohr or radian
//   dusk::RelaxedScan r = dusk::relaxed_scan(molecule, "def2-svp", options, so);
//   r.points[3].value; r.points[3].energy;
//
// The relaxed energies along a reaction path: PathOptions::relax_images (dusk/path.hpp). docs/reaction-path.md has both.
#pragma once

#include <string>
#include <vector>

#include "dusk/opt.hpp"

namespace dusk {

struct RelaxedScanOptions {
  std::vector<int> atoms;     ///< 2 (bond), 3 (angle, the vertex in the middle) or 4 (dihedral), numbered from 0
  double from = 0, to = 0;    ///< bohr or radian; a dihedral goes the way from `from` to `to`, also beyond pi
  int points = 11;            ///< the two ends included, >= 2
  /// false: nothing is minimised, one energy and gradient per point. The part of the molecule beyond the bond, angle or dihedral moves as a
  /// whole; where there is no such part (rings, the inversion of ammonia over H-N-H-H) all bond lengths of `start` are kept and the angles
  /// follow with the least motion
  bool relax = true;
  bool back = false;          ///< relax: scan back from `to` as well and keep the lower energy of each point (hysteresis)
  OptOptions optimization;    ///< of every point; `hold` is set by the scan. Without `relax` only on_step is used, once per point
};

struct RelaxedPoint {
  double value = 0;           ///< of the coordinate, bohr or radian
  Molecule molecule;          ///< minimised with `relax`
  double energy = 0;
  double force = 0;           ///< d energy / d value: 0 at a minimum and at the top of a barrier
  bool converged = false;
  int evaluations = 0;
};

struct RelaxedScan {
  bool converged = false;     ///< every point
  std::vector<RelaxedPoint> points;
  int evaluations = 0;
};

/// From the minimum of `start` at `from` on, every point from the structure of the one before. Throws what dusk::optimize
/// throws, and std::invalid_argument for points < 2, from == to, a bond length <= 0 and an angle not between 5 and 175 degrees.
RelaxedScan relaxed_scan(const Molecule& start, const EnergyGradientFunction& f, const RelaxedScanOptions& so);
/// The SCF energy, as dusk::optimize_scf.
RelaxedScan relaxed_scan_scf(const Molecule& start, const SCFFactory& make, const RelaxedScanOptions& so, const EnergyGradientFunction& add = {});
RelaxedScan relaxed_scan(const Molecule& start, const std::string& basis, const Options& o, const RelaxedScanOptions& so);

/// <stem>.scan.json (docs/reaction-path.md, "Files") and <stem>.scan.xyz; atoms: RelaxedScanOptions::atoms. Throws std::runtime_error for a file that
/// cannot be written
void write_scan_files(const std::string& stem, const RelaxedScan& r, const std::vector<int>& atoms);

}  // namespace dusk
