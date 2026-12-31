// dusk - reaction paths and transition states between two known structures.
//
//   dusk::Options o;
//   o.method = "pbe", o.convergence = dusk::Convergence::tight();
//   dusk::PathOptions po;
//   po.workers = 4;                                      // four energies and gradients at a time
//   po.explore = 3;                                      // from three different starting paths
//   dusk::PathResult r = dusk::find_path(reactant, product, "def2-svp", o, po);
//   r.connected; r.barrier; r.route;                     // the transition states passed on the way, r.saddles[r.route[0].saddle]
//
// Both structures list the same atoms in the same order. A Gaussian process learns the energy surface from every energy and
// gradient computed; the paths are relaxed on it, and only the points it asks for are computed: its guess of each
// transition state and the places where it knows least. Every transition state is confirmed with computed gradients and
// followed downhill to both sides. Where that ends in another minimum than the two given, the search goes on from there.
//
// From one structure alone: dusk::find_saddles, from a guess of the transition state or from a minimum.
// docs/reaction-path.md describes the algorithm, its limits and the tests.
#pragma once

#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "dusk/hessian.hpp"
#include "dusk/opt.hpp"

namespace dusk {

struct PathOptions {
  int images = 11;           ///< points between the ends of a path, >= 3
  /// find_path: the first starting path, from structure to structure (a scan, the path of another method); empty: a geodesic
  std::vector<Molecule> start;
  int workers = 1;           ///< energies and gradients computed at the same time, >= 1
  int explore = 1;           ///< starting paths, >= 1: the shortest one, then detours over random structures
  double detour = 1.5;       ///< RMS displacement of the atoms of those structures, bohr
  unsigned seed = 1;         ///< of the detours
  int max_evaluations = 1500; ///< energies and gradients in all; the search stops within a round of it
  int max_minima = 8;        ///< the search stops when it has found more than this
  bool optimize_ends = true; ///< minimise the two structures first; off: they are taken as minima
  double path_error = 1e-3;  ///< hartree: points of the route are computed until the model is this sure of every image
  /// Minimise every image of the route across the path (no step along it): computed energies instead of the model's. The images
  /// do not depend on each other and are shared among the workers.
  bool relax_images = false;
  /// find_saddles: hartree above the start. A way uphill that goes further is given up, a higher transition state left out
  double max_barrier = 0.3;
  /// Frequencies and thermochemistry of the transition states in the result (`selection`, `routes`) and of the minima on their two sides
  bool frequencies = false;
  ThermoOptions thermo;
  /// SCF overloads: a cheaper calculation for the search, on a coarser grid for example (rough_options), with the same basis. The minima and transition
  /// states of the result (`selection`, `routes`, their minima) are then refined with `make`, energies, geometries and frequencies; of the
  /// others and of the images only the energies are moved by the difference of the two. Empty: everything with `make`. The overloads with a
  /// basis set it for a functional
  SCFFactory rough;
  /// SCF overloads: energies and gradients of anything else for the search (dusk/external.hpp: another program), called as `f` below; goes before
  /// `rough`, and the result is refined with `make` in the same way
  EnergyGradientFunction search;
  int routes = 6;            ///< find_path, explore: so many routes at most, PathResult::routes
  OptConvergence convergence;  ///< of the minima; its grms and gmax also hold for the transition states
  bool grid_response = true;   ///< SCF overloads: SCF::gradient(r, grid_response)
  int verbosity = 0;           ///< 1: the course of the search on stdout, 2: also every climb on the model
  /// Called for every computed point, from one thread, batch by batch in a fixed order
  std::function<void(const Molecule&, const EnergyGradient&)> on_point;
  /// Gets the lines of verbosity 1 (each with its line break) instead of stdout, whatever `verbosity` is; from one thread
  std::function<void(const std::string&)> log;
};

struct Vibrations {
  Frequencies frequencies;
  Thermo thermo;              ///< thermo.g: the free energy
};

struct PathMinimum {
  Molecule molecule;
  double energy = 0;
  bool converged = true;      ///< false: its minimisation ran out of steps
  std::optional<Vibrations> vibrations;  ///< PathOptions::frequencies
  bool refined = true;        ///< false: found with PathOptions::rough and only its energy moved
};

struct PathSaddle {
  Molecule molecule;
  double energy = 0;
  Matrix gradient;            ///< computed, below PathOptions::convergence
  std::vector<double> mode;   ///< direction of the reaction, 3N, normalised
  double curvature = 0;       ///< along `mode`, from two computed gradients, hartree/bohr^2 (negative)
  int from = -1, to = -1;     ///< PathResult::minima reached downhill on the two sides
  /// Bonds (pairs of atoms from 0, by covalent radii) of `to` that `from` does not have, and the other way round; both empty: another
  /// conformer
  std::vector<std::pair<int, int>> formed, broken;
  std::optional<Vibrations> vibrations;  ///< PathOptions::frequencies; more than one imaginary mode: no transition state
  bool refined = true;        ///< as PathMinimum::refined
};

/// One step of the route: from one minimum to the next
struct PathStep {
  int from = -1, to = -1;     ///< PathResult::minima
  int saddle = -1;            ///< PathResult::saddles; -1: none found, the model sees no barrier (PathResult::message says so)
};

struct PathRoute {
  double barrier = 0;         ///< its highest point above minimum 0, hartree
  std::vector<PathStep> steps;
};

struct PathImage {
  Molecule molecule;
  double energy = 0;          ///< of the model
  double error = 0;           ///< the model's standard deviation; 0 where the energy was computed (relax_images: everywhere)
  double s = 0;               ///< length of the path up to here, bohr
};

struct PathResult {
  bool connected = false;             ///< the route leads from the first structure to the second
  std::vector<PathMinimum> minima;    ///< 0 and 1: the two structures
  std::vector<PathSaddle> saddles;    ///< in the order they were found, also those not on the route
  std::vector<PathStep> route;        ///< the one whose highest point is lowest, every part of it as low as possible
  /// The route, then others from minimum 0 to 1: each the best one without the highest transition states of those before
  std::vector<PathRoute> routes;
  std::vector<PathImage> images;      ///< along the route
  /// find_saddles from a minimum: the saddles that lead out of it, the lowest first, below PathOptions::max_barrier, each kind once
  std::vector<int> selection;
  /// find_saddles from a minimum: minima behind the top of a scan uphill to which no transition state was found from the start. There is one
  std::vector<int> unconnected;
  int trivial = 0;                    ///< transition states left out of it as trivial (SaddleStart::trivial)
  double barrier = 0;                 ///< highest saddle of the route above minimum 0, hartree
  int evaluations = 0;                ///< energies and gradients computed, minimisations included
  int rounds = 0;                     ///< batches of them outside the minimisations
  std::string message;                ///< why it stopped
};

/// Options for PathOptions::rough: grid level 1 and the normal SCF thresholds, all else as in `o`. Three to four times faster for a GGA in def2-SVP
Options rough_options(Options o);

/// `f` is called from `workers` threads at a time and must allow that; otherwise as for dusk::optimize. Throws
/// std::invalid_argument for options out of range and for structures that do not have the same atoms in the same order.
/// Exceptions of f end the search and propagate.
PathResult find_path(const Molecule& a, const Molecule& b, const EnergyGradientFunction& f, const PathOptions& po = {});
/// The SCF energy: one SCF object per geometry from `make` (called from `workers` threads), started from the orbitals of the
/// closest geometry computed before. `make` sets the threads and the memory of one calculation (Options::threads,
/// memory_mb). `add` as for optimize_scf.
PathResult find_path_scf(const Molecule& a, const Molecule& b, const SCFFactory& make, const PathOptions& po = {},
                         const EnergyGradientFunction& add = {});
/// find_path_scf with SCF(mol, load_basis(mol, basis), o) and load_ecp(mol, basis), o.threads and o.memory_mb shared by the
/// workers.
PathResult find_path(const Molecule& a, const Molecule& b, const std::string& basis, const Options& o, const PathOptions& po = {});

/// Where find_saddles starts and climbs
struct SaddleStart {
  /// The structure is (near) a minimum: it is minimised first, then left uphill. Off: it is a guess of a transition state.
  bool minimum = false;
  /// Coordinates the reaction changes: 2 atoms (a bond that forms or breaks), 3 (an angle) or 4 (a dihedral), from 0. From a
  /// minimum every one is followed both ways. Empty: the softest directions, PathOptions::explore of them (at least one); they
  /// mostly lead to other conformers, reactions need their bonds named.
  std::vector<std::vector<int>> along;
  /// From a minimum, > 0: directions chosen by the program besides `along`. Every bond that parts of the molecule can turn about and the
  /// PathOptions::explore softest modes, both ways, and so many pairs of atoms that are not bonded and move together, the closest
  /// (relative to their radii) first and equivalent ones once
  int directions = 0;
  /// With `directions`: also trivial transitions, that is no bond changes, the product is the start with equivalent atoms exchanged and
  /// the barrier is below 10 kcal/mol. Off: groups like CH3 and CF3 are not turned, and what is found is left out of the selection
  bool trivial = false;
};

/// Transition states reached uphill from one structure, each confirmed and followed downhill to both sides as by find_path:
/// PathResult::saddles with the minima they connect, route and images stay empty. From a minimum, that is minima[0] and barrier
/// belongs to the lowest saddle leading out of it (connected: there is one). From a guess, connected: a saddle was found.
PathResult find_saddles(const Molecule& start, const EnergyGradientFunction& f, const SaddleStart& s = {}, const PathOptions& po = {});
PathResult find_saddles_scf(const Molecule& start, const SCFFactory& make, const SaddleStart& s = {}, const PathOptions& po = {},
                            const EnergyGradientFunction& add = {});
PathResult find_saddles(const Molecule& start, const std::string& basis, const Options& o, const SaddleStart& s = {}, const PathOptions& po = {});

/// Exploration of a whole network: transition states out of the start as by find_saddles with `directions`, then out of the minima reached,
/// and so on. With a second structure the path between the two is searched first, and `routes` lists the ways from one to the other.
struct Exploration {
  SaddleStart ways;           ///< directions (0: 16), trivial, along; `minimum` is always on
  /// Minima so many steps away from the structures given are left uphill too; separate molecules are not. 0: only the structures
  int depth = 1;
};
PathResult explore(const Molecule& a, const std::optional<Molecule>& b, const EnergyGradientFunction& f, const Exploration& e = {}, const PathOptions& po = {});
PathResult explore_scf(const Molecule& a, const std::optional<Molecule>& b, const SCFFactory& make, const Exploration& e = {}, const PathOptions& po = {},
                       const EnergyGradientFunction& add = {});

/// What a program that shows a search needs besides the result
struct PathLabels {
  std::string task, method, basis;
  double seconds = 0;
};
/// <stem>.path.json (docs/reaction-path.md, "Files"), <stem>.path.xyz (images), <stem>.ts.xyz (transition states) and a Molden file of the modes for
/// every structure with `vibrations`. Throws std::runtime_error for a file that cannot be written.
void write_path_files(const std::string& stem, const PathResult& r, const PathLabels& l);
/// The JSON alone; stem: for the names of the Molden files
std::string path_json(const std::string& stem, const PathResult& r, const PathLabels& l);

}  // namespace dusk
