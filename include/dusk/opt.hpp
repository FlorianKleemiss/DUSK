// dusk - geometry optimisation (minima) on analytic nuclear gradients, or on any energy-and-gradient function.
//
//   dusk::Options o;
//   o.method = "pbe";
//   o.convergence = dusk::Convergence::tight();             // the gradient is as exact as the SCF is converged
//   dusk::OptResult r = dusk::optimize(dusk::read_xyz("water.xyz"), "def2-svp", o);
//   r.converged; r.energy; r.molecule.atoms[0].position;    // bohr
//
// Quasi-Newton (BFGS) with rational-function steps inside a trust radius, in redundant internal coordinates (bonds,
// angles, dihedrals, out-of-plane) with a Lindh model Hessian; Cartesian coordinates when the internals do not span
// the molecule, when the back-transformation of a step fails, when the energy is not invariant to overall
// translation and rotation (external fields, point charges), or when asked for. Convergence as geomeTRIC's defaults.
// One SCF object per geometry, each run() warm-started from the previous geometry's orbitals. docs/geomopt.md
// describes the algorithm and the tests.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "dusk/input.hpp"
#include "dusk/scf.hpp"

namespace dusk {

/// When an optimisation has converged: all five criteria at once (the default is geomeTRIC's "GAU" set). Gradients
/// and displacements are measured per atom (the norm of an atom's 3-vector), as geomeTRIC does.
struct OptConvergence {
  double energy = 1e-6;    ///< |E_k - E_k-1| of the last accepted step, hartree
  double grms = 3e-4;      ///< RMS over the atoms of |dE/dR_atom|, hartree/bohr
  double gmax = 4.5e-4;    ///< largest |dE/dR_atom|, hartree/bohr
  double drms = 2.2676713e-3;  ///< RMS over the atoms of the last step's |dR_atom|, bohr (1.2e-3 angstrom)
  double dmax = 3.4015070e-3;  ///< largest |dR_atom| of the last step, bohr (1.8e-3 angstrom)
  static OptConvergence normal() { return {}; }
  /// geomeTRIC GAU_TIGHT: 1e-6 Eh, 1e-5 and 1.5e-5 Eh/bohr, 4e-5 and 6e-5 angstrom
  static OptConvergence tight() { return {1e-6, 1e-5, 1.5e-5, 7.5589045e-5, 1.1338357e-4}; }
  /// geomeTRIC GAU_LOOSE: 1e-6 Eh, 1.7e-3 and 2.5e-3 Eh/bohr, 6.7e-3 and 1e-2 angstrom
  static OptConvergence loose() { return {1e-6, 1.7e-3, 2.5e-3, 1.2661165e-2, 1.8897261e-2}; }
};

enum class OptCoordinates {
  Redundant,  ///< redundant internal coordinates; Cartesian when they fail (default)
  Cartesian   ///< Cartesian coordinates throughout (model Hessian from the internals where they can be built)
};

struct OptStep;

struct OptOptions {
  OptConvergence convergence;
  OptCoordinates coordinates = OptCoordinates::Redundant;
  int max_steps = 100;        ///< energy+gradient evaluations, the start and rejected steps included, >= 1
  double trust = 0.3;         ///< initial trust radius: largest step norm in the optimisation coordinates (bohr, rad)
  double trust_max = 1.0;
  /// The smallest trust radius: an energy rise is not rejected below it (noise of the energy), the step is taken
  double trust_min = 1e-3;
  bool grid_response = true;  ///< SCF overloads: SCF::gradient(r, grid_response)
  /// Initial Hessian, 3N x 3N Cartesian, hartree/bohr^2 (e.g. dusk::hessian_fd's at the start, dusk/hessian.hpp);
  /// empty: the Lindh model. In internal coordinates it is transformed with the generalised inverse of the Wilson B
  /// matrix (the gradient term dropped); a later rebuild of the internals starts from the model again.
  Matrix hessian;
  /// The atoms of a bond (2), an angle (3, the vertex in the middle) or a dihedral (4) that keeps the value it has at the
  /// start; empty: none. The gradient criteria of `convergence` then leave out the force along it.
  std::vector<int> hold;
  /// 3N Cartesian components: no step along this direction, for the points of a path; empty: none. Cartesian coordinates.
  std::vector<double> hold_direction;
  int verbosity = 0;          ///< 1: one line per evaluation on stdout
  std::function<void(const OptStep&)> on_step;  ///< called after every evaluation (progress, a trajectory file)
};

/// One evaluated geometry.
struct OptStep {
  int step = 0;                ///< 0: the start
  Molecule molecule;           ///< positions in bohr
  double energy = 0;
  Matrix gradient;             ///< natom x 3, hartree/bohr
  double energy_change = 0;    ///< from the previous accepted geometry (0 at the start)
  double grms = 0, gmax = 0;   ///< as OptConvergence measures them
  double drms = 0, dmax = 0;   ///< displacement from the previous accepted geometry (0 at the start)
  double trust = 0;            ///< trust radius after this step
  bool cartesian = false;      ///< the step that led here was taken in Cartesian coordinates
  bool rejected = false;       ///< the energy rose: the optimiser went back to the previous geometry
  int scf_iterations = 0;      ///< SCF overloads: iterations of this geometry's run() (EnergyGradient::scf_iterations)
};

struct OptResult {
  bool converged = false;
  Molecule molecule;               ///< the last accepted geometry (the minimum when converged)
  double energy = 0;               ///< at `molecule`
  Matrix gradient;                 ///< at `molecule`
  std::vector<OptStep> trajectory; ///< every evaluation in order, rejected ones included
  int evaluations = 0;             ///< trajectory.size()
  bool cartesian = false;          ///< some step was taken in Cartesian coordinates
  std::string message;             ///< "converged", "maximum number of steps reached", the reason for a switch, ...
  std::optional<Result> scf;       ///< SCF overloads: the SCF result at `molecule` (its orbitals restart a later run)
};

/// What the optimiser minimises: the energy and its gradient (natom x 3, hartree/bohr) at a geometry.
struct EnergyGradient {
  double energy = 0;
  Matrix gradient;
  int scf_iterations = 0;  ///< optional, copied to OptStep
};
using EnergyGradientFunction = std::function<EnergyGradient(const Molecule&)>;
/// Builds the SCF of a geometry: basis on the atoms, auxiliary basis, ECP, perturbations, options. Called once per
/// geometry with the molecule of the start (charge, multiplicity, ncore) at the new positions.
using SCFFactory = std::function<SCF(const Molecule&)>;

/// Minimises f from `start`. Any energy works (an SCF plus dispersion, a solvent model, a force field); f must be
/// deterministic and its gradient consistent with its energy. Exceptions of f propagate unchanged (on_step has seen every
/// step before). Throws std::invalid_argument for no atoms, options out of range (max_steps < 1, trust <= 0,
/// trust_min > trust_max, a negative criterion, a non-empty hessian that is not 3N x 3N and finite, a `hold` that is no bond,
/// angle or dihedral of the molecule or is not defined at the start, both `hold` and `hold_direction`), and for an energy
/// that is not finite or a gradient that is not natom x 3 and finite.
OptResult optimize(const Molecule& start, const EnergyGradientFunction& f, const OptOptions& oo = {});
/// The SCF energy: one SCF object per geometry from `make`, its run() started from the previous geometry's orbitals
/// (Loewdin-orthonormalised in the new overlap metric, SCF::set_guess), then SCF::gradient(r, oo.grid_response).
/// Every case SCF::gradient refuses (ROHF, COSX with the overlap fit, a J/K callback, an unconverged SCF, ...) throws from here.
/// `add`, if given, is added to the SCF energy and gradient (a dispersion correction such as d3_dispersion); then
/// OptResult::energy includes it and OptResult::scf->energy does not.
OptResult optimize_scf(const Molecule& start, const SCFFactory& make, const OptOptions& oo = {},
                       const EnergyGradientFunction& add = {});
/// optimize_scf with SCF(mol, load_basis(mol, basis), o) and load_ecp(mol, basis) (empty for an all-electron basis).
OptResult optimize(const Molecule& start, const std::string& basis, const Options& o, const OptOptions& oo = {});
/// optimize_scf with make_scf(in) at every geometry (in.positions replaced); in.start, if set, starts the first
/// run. Model terms are refused (std::invalid_argument): a term holds data of one geometry; create them in an
/// SCFFactory instead.
OptResult optimize(const Input& in, const OptOptions& oo = {});

}  // namespace dusk
