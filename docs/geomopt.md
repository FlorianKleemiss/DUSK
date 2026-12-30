# Geometry optimisation

Minimisation of the energy with respect to the nuclear positions on DUSK's analytic gradients (`SCF::gradient`), or on
any other energy-and-gradient function. Quasi-Newton (BFGS update) with rational-function (RFO) steps inside a trust
radius, in redundant internal coordinates with a Lindh model Hessian, and in Cartesian coordinates when the internals
fail or are asked for. One bond, angle, dihedral or direction can be held (`OptOptions::hold`, `hold_direction`). Relaxed scans and
transition states: [reaction-path.md](reaction-path.md).

## API

`include/dusk/opt.hpp`:

```cpp
/// When an optimisation has converged: all five criteria at once (geomeTRIC's "GAU" set is the default).
struct OptConvergence {
  double energy = 1e-6;    ///< |E_k - E_k-1|, hartree
  double grms = 3e-4;      ///< RMS over the atoms of |dE/dR_atom|, hartree/bohr
  double gmax = 4.5e-4;    ///< largest |dE/dR_atom|, hartree/bohr
  double drms = 2.2676713e-3;  ///< RMS over the atoms of |R_atom,k - R_atom,k-1|, bohr (1.2e-3 angstrom)
  double dmax = 3.4015070e-3;  ///< largest |R_atom,k - R_atom,k-1|, bohr (1.8e-3 angstrom)
  static OptConvergence normal();  ///< the default above (geomeTRIC GAU)
  static OptConvergence tight();   ///< geomeTRIC GAU_TIGHT: 1e-6, 1e-5, 1.5e-5, 4e-5 A, 6e-5 A
  static OptConvergence loose();   ///< geomeTRIC GAU_LOOSE: 1e-6, 1.7e-3, 2.5e-3, 6.7e-3 A, 1e-2 A
};

enum class OptCoordinates {
  Redundant,  ///< redundant internals (bonds, angles, dihedrals, out-of-plane); Cartesian when they fail (default)
  Cartesian   ///< Cartesian coordinates throughout (model Hessian from the internals, if they can be built)
};

struct OptOptions {
  OptConvergence convergence;
  OptCoordinates coordinates = OptCoordinates::Redundant;
  int max_steps = 100;          ///< energy+gradient evaluations, the start included
  double trust = 0.3;           ///< initial trust radius: largest step norm in the optimisation coordinates (bohr, rad)
  double trust_max = 1.0;
  double trust_min = 1e-3;      ///< below this an uphill step is taken instead of being rejected
  bool grid_response = true;    ///< SCF overloads: SCF::gradient(r, grid_response)
  int verbosity = 0;            ///< 1: one line per step on stdout
  std::function<void(const OptStep&)> on_step;  ///< called after every evaluation (progress, a trajectory file)
};

/// One evaluated geometry.
struct OptStep {
  int step = 0;                 ///< 0: the start
  Molecule molecule;            ///< positions in bohr
  double energy = 0;
  Matrix gradient;              ///< natom x 3, hartree/bohr
  double energy_change = 0;     ///< from the previous accepted geometry (0 at the start)
  double grms = 0, gmax = 0, drms = 0, dmax = 0;   ///< as OptConvergence measures them (d*: 0 at the start)
  double trust = 0;             ///< trust radius after this step
  bool cartesian = false;       ///< the step that led here was taken in Cartesian coordinates
  bool rejected = false;        ///< energy rose: the optimiser went back to the previous geometry
  int scf_iterations = 0;       ///< SCF overloads: iterations of this geometry's run()
};

struct OptResult {
  bool converged = false;
  Molecule molecule;            ///< the last accepted geometry (the minimum when converged)
  double energy = 0;
  Matrix gradient;
  std::vector<OptStep> trajectory;   ///< every evaluation, rejected ones included
  int evaluations = 0;               ///< = trajectory.size()
  bool cartesian = false;            ///< some step was taken in Cartesian coordinates (fallback or requested)
  std::string message;               ///< why it stopped: "converged", "max_steps", ...
  std::optional<Result> scf;         ///< SCF overloads: the SCF result of the final geometry (orbitals for a restart)
};

/// What the optimiser minimises: energy and gradient (natom x 3, hartree/bohr) at a geometry.
struct EnergyGradient {
  double energy = 0;
  Matrix gradient;
  int scf_iterations = 0;       ///< reported in OptStep, optional
};
using EnergyGradientFunction = std::function<EnergyGradient(const Molecule&)>;
/// Builds the SCF of a geometry: basis on the atoms, auxiliary basis, ECP, perturbations, options.
using SCFFactory = std::function<SCF(const Molecule&)>;

/// Any energy: an SCF with dispersion added, a solvent model, a model potential. Exceptions of `f` propagate.
OptResult optimize(const Molecule& start, const EnergyGradientFunction& f, const OptOptions& oo = {});
/// One SCF object per geometry from `make`, run() warm-started from the previous geometry's orbitals (Loewdin-
/// orthonormalised in the new overlap metric, SCF::set_guess), then SCF::gradient(r, oo.grid_response).
/// `add` (optional) is added to the SCF energy and gradient: a dispersion correction (d3_dispersion).
OptResult optimize_scf(const Molecule& start, const SCFFactory& make, const OptOptions& oo = {},
                       const EnergyGradientFunction& add = {});
/// The same with load_basis(mol, basis) and, for a basis that has them, load_ecp(mol, basis) (as dusk_cli's ecp=auto).
OptResult optimize(const Molecule& start, const std::string& basis, const Options& o, const OptOptions& oo = {});
/// The same with make_scf(in) at every geometry (in.positions replaced; in.start, if set, starts the first run).
OptResult optimize(const Input& in, const OptOptions& oo = {});
```

Deviation from the backlog signature `optimize(const Input&, const Options&, const OptOptions&)`: `Input` already holds
an `Options` (`Input::options`); a second one would have to override it, so the `Input` overload takes none.

### What throws

- Whatever the energy function throws, unchanged: `SCF::gradient` for a method without gradients (ROHF, COSX with
  the overlap fit, a `set_jk_builder` run, an unconverged SCF, ...). The step it happened at is lost; `on_step`
  has seen every step before it.
- `std::invalid_argument`: no atoms; a gradient that is not natom x 3 or not finite; an energy that is not finite;
  options out of range (`max_steps < 1`, `trust <= 0`, `trust_min > trust_max`, a negative criterion);
  `optimize(Input)` with model terms (`Input::perturbations`: a term holds data of one geometry).

## Algorithm

1. **Coordinates.** Bonds between atoms closer than 1.3 x (sum of covalent radii, Pyykko-Atsumi as in `dusk::eeq`);
   fragments are joined by their shortest inter-fragment distance (as many times as needed); angles between every
   pair of bonds at an atom (below 175 degrees); proper dihedrals about every bond (both outer angles below 175 degrees);
   an out-of-plane coordinate (improper dihedral) at every atom with exactly three bonded neighbours. Wilson B matrix
   analytic. Generalised inverse of G = B B^T (eigenvalues below 1e-8 dropped). The set must span 3N-6 (3N-5 for a
   linear molecule) internal degrees of freedom; if not, or for one or two atoms, Cartesian coordinates are used.
2. **Model Hessian.** Lindh, Bernhardsson, Karlstrom, Malmqvist, Chem. Phys. Lett. 241, 423 (1995): force constants
   k_r = 0.45 rho_ij, k_phi = 0.15 rho_ij rho_jk, k_tau = 0.005 rho_ij rho_jk rho_kl with rho_ij = exp(alpha_ij
   (r_ref,ij^2 - r_ij^2)) and the row-dependent alpha, r_ref of the paper (rows beyond the third use the third),
   assigned to the redundant internals (diagonal); out-of-plane coordinates as dihedrals. In Cartesian coordinates
   H_x = B^T H_q B (plus 1e-4 on the diagonal) from the internals when they can be built, else 0.5 x unit matrix.
3. **Step.** Internal gradient g_q = G^- B g_x. The redundant directions are projected out (P = G G^-;
   H~ = P H P + 1000 (1 - P), Peng et al. J. Comput. Chem. 17, 49 (1996)). RFO step from the augmented Hessian; if
   longer than the trust radius, the step on the trust sphere that minimises the quadratic model (level shift found
   by bisection). Back-transformation to Cartesians iteratively (x += B^T G^- (q_target - q(x)), dihedral differences
   wrapped into (-pi, pi]) to 1e-10 or 50 iterations; if it diverges, the iterate closest to the target is kept; if
   that is still off by more than half the step, the optimiser switches to Cartesian coordinates for the rest of the run.
4. **Hessian update.** BFGS in the optimisation coordinates, skipped when s^T y <= 0 (keeps H positive definite).
5. **Trust radius.** ratio = actual / predicted energy change: < 0.25: trust = |step| / 4 (not below trust_min);
   > 0.75 with a step of at least 0.9 trust: trust = min(2 trust, trust_max). An energy rise larger than half the
   predicted decrease (dE > 0, ratio < -0.5) with trust above trust_min rejects the step: back to the previous geometry
   and its gradient, trust = |step| / 4, new step. Below trust_min rises are accepted (the energy's own noise).
6. **Invariance checks.** The internals cannot follow overall translations and rotations. If the part of the gradient that belongs to them
   (an external field, point charges) is above 1e-4 Eh/bohr at any atom, the optimiser switches to Cartesian coordinates. Until 2026-12-30 the
   net force and torque themselves were compared with 1e-4: the torque that a DFT grid leaves grows with the molecule, and glycine trimer,
   sucrose and larger molecules went to Cartesian coordinates and needed twice the steps (glycine trimer PBE/def2-SVP 62 instead of 30).
   An angle of the set that opens beyond 175 degrees rebuilds the internals (model Hessian again), or switches to
   Cartesian coordinates when the new set does not span the molecule.
7. **Convergence.** After every accepted step, all five criteria of `OptConvergence` (measured per atom as geomeTRIC
   does). At the start, the gradient criteria alone (a geometry that already is a minimum stops after one evaluation).
   Differences to geomeTRIC: a criterion is met at equality (`<=`, geomeTRIC `<`), and the displacement is the plain
   Cartesian difference of the two geometries, where geomeTRIC first aligns them (Kabsch). An internal step has no
   overall rotation to first order, so both agree there; in Cartesian coordinates with an external field the
   unaligned displacement is the larger, i.e. the stricter criterion.
8. **SCF restart.** The previous geometry's orbitals, Loewdin-orthonormalised in the new overlap (C (C^T S C)^-1/2),
   go to `set_guess`; the SCF options are the caller's (use `Convergence::tight()`: the gradient is exact to the
   orbital gradient left by the SCF).

Not done (by design or for later): more than one constraint, linear-bend coordinates (a linear chain
takes the Cartesian path), a Hessian guess from a frequency calculation, GDIIS, line searches. Alanine in the test set
of the backlog was left out: `tests/ref/geom/alanine.xyz` is the zwitterion, which has no gas-phase minimum (a proton
moves to the carboxylate), so it is no test of the optimiser.

## Command line

`dusk_cli task=opt` optimises, then runs everything else asked for (properties, `post`, `td`, `gradient`) at the final
geometry. Keys: `opt_coordinates` (`redundant` | `cartesian`), `opt_convergence` (`normal` | `tight` | `loose`),
`opt_energy`, `opt_grms`, `opt_gmax`, `opt_drms`, `opt_dmax` (atomic units: hartree, hartree/bohr, bohr), `opt_max_steps`,
`opt_trust`, `opt_xyz` (final geometry, XYZ in angstrom), `opt_trajectory` (every evaluation, multi-frame XYZ). With
`dispersion=d3bj|d3zero` the D3 energy and gradient are part of the optimised energy; `dispersion=d4` (no gradient) and
double hybrids are refused with `task=opt`. JSON: `"optimization": {"converged", "message", "evaluations",
"rejected_steps", "cartesian", "energy", "energies", "grms", "gmax", "final_geometry" (angstrom)}`. Exit code 1 when the
optimisation did not converge. The occ input reader still refuses `driver = "opt"` (its message names
`dusk::optimize(read_occ_input(...))`): occ's `opt_*` keys have other units and meanings in different occ versions, so
they stay ignored with a note.

## Tests (`tests/test_opt.cpp`, suite `opt`)

References: pyscf 2.15.1 + geomeTRIC 1.1.1 (`tools/gen_opt_refs.py`, `tests/ref/opt_pyscf.inc`), same starting
geometries, def2-SVP read from DUSK's own `data/basis`, DFT on DUSK's grid (level 3, `dusk_grid` of
`tools/gen_pyscf_gradient_refs.py`) with pyscf's grid response, so both programs minimise the same energy. The reference
minimum comes from very tight geomeTRIC criteria (1e-9 Eh, 1e-6 / 1.5e-6 Eh/bohr, 1e-5 / 1.5e-5 angstrom), the step
count from geomeTRIC's defaults. DUSK runs with the default `OptConvergence` and `Convergence::tight()` SCFs. Checks:
converged, |E - E_min| < 1e-6 Eh, RMSD after superposition below a per-case bound (2e-3 bohr water, 1e-3 ethanol,
5e-3 hydrogen peroxide and ethanol PBE, 1e-2 butane), at most 2-3 evaluations more than geomeTRIC, no Cartesian
fallback, and every warm-started SCF needs fewer iterations than the cold first one.

| molecule, method | evaluations DUSK / geomeTRIC | E(DUSK) - E_min | RMSD to the reference minimum |
|---|---|---|---|
| water HF | 6 / 5 | 3.0e-10 Eh | 1.3e-5 bohr |
| water PBE | 5 / 4 | 4.5e-8 Eh | 4.1e-4 bohr |
| ethanol HF | 8 / 8 | 5.4e-9 Eh | 8.4e-5 bohr |
| hydrogen peroxide HF (soft torsion) | 6 / 8 | 3.7e-8 Eh | 1.2e-3 bohr |
| ethanol PBE (slow) | 7 / 9 | 9.1e-8 Eh (2.0e-6 against pyscf's orientation) | 1.3e-3 bohr |
| ethanol PBE, tight criteria (slow) | 10 / - | -2.3e-9 Eh | 8.1e-5 bohr |
| n-butane HF, gauche (slow) | 9 / 10 | 9.9e-9 Eh | 8.3e-4 bohr |

E_min of a DFT case is DUSK's energy of the reference structure superimposed onto DUSK's final one: a DFT grid is
not invariant to rotations of the molecule, and the same structure in pyscf's orientation differs by up to 2e-6 Eh
(ethanol PBE, grid level 3). For HF it is pyscf's energy.

Other cases: Wilson B matrix against central differences (ethanol, hydrogen peroxide, formaldehyde with its
out-of-plane coordinate, distorted ammonia; 1e-8) and its rank 3N-6; a Lennard-Jones tetramer from a distorted
start to the regular tetrahedron in internal and Cartesian coordinates (energy -6 epsilon to 1e-9 relative, distances
to 1e-4), the same with a tether on one atom (net force: switches to Cartesian), a start at the minimum (one
evaluation), a diatomic, `max_steps`; refused options and functions; Cartesian water/HF; `optimize(Input)` from an occ
input and `optimize_scf` give the same steps; ROHF throws from the optimiser (X2C optimises since 2026-12-19: test_x2c "x2c: optimisation reaches pyscf's minimum (HBr HF/def2-SVP)"). Fast part of the suite: ~3 s on 8
threads; "slow-opt: ethanol PBE and n-butane HF/def2-SVP reach pyscf's minimum" ~15 s.
