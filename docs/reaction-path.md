# Reaction paths, transition states and relaxed scans

`dusk::find_path` (`include/dusk/path.hpp`, `src/opt/path.cpp`) looks for the way from one known structure to another: the minima and
transition states on it, the barrier and images of the path. `dusk::relaxed_scan` (`include/dusk/scan.hpp`) minimises along one bond length, angle or
dihedral. Both use the optimiser of [geomopt.md](geomopt.md).

## Use

```
dusk_cli xyz=a.xyz xyz_end=b.xyz basis=def2-svp method=pbe jk=ri aux_basis=def2-universal-jkfit convergence=tight \
         task=path path_workers=4 path_explore=3 path_xyz=path.xyz path_saddles=ts.xyz out=r.json
dusk_cli xyz=a.xyz basis=def2-svp method=pbe convergence=tight task=scan scan_atoms=1,2,3,4 scan_from=0 scan_to=180 scan_points=19 scan_xyz=scan.xyz
```

- Both structures need the same atoms **in the same order**: the order says which atom goes where.
- Use `convergence=tight`, as for `task=opt`.
- `path_workers`: energies and gradients computed at the same time; `threads` and `memory_mb` are shared among them.
- `path_explore`: number of starting paths; `path_detour` (bohr) and `path_seed` belong to those after the first.
- `path_relax=true`: the images of the final path are minimised across it, so that their energies are computed ones.
- `task=path+freq`, `task=saddle+freq`: frequencies at the highest transition state of the route, or the lowest found. **Do this before trusting it**: the search itself computes the curvature along
  the reaction only.
- `scan_atoms`: 2, 3 or 4 atom numbers from 1; `scan_from`, `scan_to` in angstrom or degrees; `scan_back=true` goes back as well and keeps the lower
  energy of each point.
- `path_points=file`: every computed point with its energy and gradient.

## How the search works

1. **Ends.** Both structures are minimised (`path_optimize_ends=false`: taken as they are).
2. **Starting path.** A geodesic in `exp(-1.7 (r/R - 1)) + 0.01 R/r` of all pairs (Zhu, Thompson, Martinez, J. Chem. Phys. 150, 164103 (2019)), pulled
   weakly towards the middle of the neighbours in space. Without the pull a structure and its mirror image are the same point. Further paths
   (`explore`) run over a randomly displaced middle.
3. **Model.** A Gaussian process of the energy is trained on every energy and gradient computed, in the scaled inverse distances `(R_i + R_j) / r_ij`
   (Koistinen et al., J. Chem. Theory Comput. 15, 6738 (2019)). All starting paths share it.
4. **On the model** the images move against the gradient across the path and are spread evenly again every five steps. An image stops where the
   model's standard deviation exceeds 0.03 hartree. From the highest point, between the images too, a partitioned RFO search climbs to the
   transition state.
5. **Points to compute**, one per worker: the transition state of each path where the model is sure to 0.01 hartree; then where it is least sure,
   for a stopped image the place it was going to; then points beside a transition state. What a point already chosen would tell about the others
   is taken off their uncertainty, so that two workers do not compute the same thing.
6. **Transition state.** When the computed gradient there meets the criteria of `opt_convergence`, two more gradients give the curvature along the
   reaction. It has to be negative.
7. **Both sides** are minimised from there. A run that comes to a known minimum stops; one that does not converge gets a
   second run, or, where the molecules drift apart, is assigned to the known minimum with the same bonds. A new minimum is probed along its softest modes; if the energy
   falls along one, the run goes on (the boat of cyclohexene keeps its symmetry on the way down and is a transition state itself).
8. **Graph.** Minima are the nodes, transition states the edges. As long as the two ends are not connected, a new path is started from what is reached
   from each end to the closest minimum outside. Two minima whose path ended at a transition state beside them get up to three, the later ones by a detour.
9. **Route.** The connection whose highest point is lowest, with every part of it as low as possible. Its images are relaxed on the model, and more points
   are computed until the model is sure of each to `path_error` (1e-3 hartree).

## From one structure

`dusk::find_saddles`, `task=saddle`: the same model and the same confirmation (curvature, both sides downhill), without a second structure.

```
dusk_cli xyz=guess.xyz task=saddle ...                                                   # a guess of the transition state
dusk_cli xyz=min.xyz task=saddle saddle_from=minimum saddle_along=2,7/3,7 ...            # up from a minimum, along two bonds
dusk_cli xyz=min.xyz task=saddle saddle_from=minimum path_explore=4 ...                  # along its four softest modes
dusk_cli xyz=min.xyz task=scan scan_atoms=2,1,3 scan_from=122 scan_to=40 scan_saddle=true ...   # on from the top of a scan
dusk_cli xyz=a.xyz xyz_end=b.xyz task=path path_start=other.xyz ...                      # a path between two structures, from a given one
```

- **From a guess** the curvatures of the softest directions are computed first (up to three batches). The search follows a negative one if there is
  one, else the softest direction both ways.
- **From a minimum** each coordinate of `saddle_along` (2, 3 or 4 atoms) is followed both ways by a relaxed scan with computed forces, until the force
  along it changes its sign; then halfway back, twice. What lies behind the top is minimised. A new minimum is connected by a path that starts as the scan;
  otherwise the search for the transition state goes on from the highest point, with a trust radius. Every third point of a scan is moved by a random 0.05 bohr
  (the same in every run), because the gradient of a symmetric structure keeps its symmetry: H2 would leave H2CO along the symmetric, much higher way.
  The `path_explore` softest modes are followed on the model instead: a step along the mode and downhill in everything else, until a negative curvature
  takes over. A way more than 0.05 hartree above the highest barrier asked for (0.3 hartree with `task=saddle`) is given up.
- **What it finds is a selection.** Formaldehyde along O...H gave both the shift to hydroxycarbene and the loss of H2; a run that differed only in
  the Coulomb fitting gave one of them. 4-Pentenal along the two bonds of the Claisen rearrangement gave a conformer change and a high side
  channel, not the rearrangement. Where both structures are known, `task=path` is the better search. Soft modes mostly lead to conformers.

## A selection of transition states

`task=ts`: uphill from the minimum in every direction that suggests itself, and a table of what was found below `ts_max_barrier` (60 kcal/mol).

```
dusk_cli xyz=min.xyz basis=def2-svp method=pbe jk=ri aux_basis=def2-universal-jkfit task=ts path_workers=4 ts_max_barrier=80 path_saddles=ts.xyz
```

- **Directions:** every bond that parts of the molecule can turn about, both ways; the `ts_directions` (16) closest pairs of atoms that are not bonded, pushed
  together, equivalent ones once; the `path_explore` (2) softest modes.
- **The table:** barrier, reaction energy, half-life at 298 K from the barrier alone, bonds formed and broken. Barriers are electronic energies; `task=ts+freq` adds the
  frequencies of the lowest.
- **Trivial transitions** are left out: no bond changes, the product is the start with equivalent atoms exchanged, and the barrier is below 10 kcal/mol. Groups like CH3 and
  CF3 are not turned at all. `ts_trivial=true` shows them.
- A product that is a mirror image of the start counts as another structure (hydrogen peroxide).
- **Reached but not connected:** minima behind the top of a walk to which no transition state was found in three paths are listed below the table, and in
  JSON as `unconnected`. There is one on the way.
- **Not all there are**, and not always the same ones: see Limits.

HF/def2-SVP, barriers in kcal/mol: formamide 16.4 and 18.7 (the C-N rotation), 61.8 (hydrogen from N to O), 990 evaluations; formaldehyde 100.7 (to
hydroxycarbene) and 103.5 (to H2 + CO), 350 evaluations; vinyl alcohol 4.8 (O-H rotation) and 74.1 (to acetaldehyde), 1700 evaluations. These came in each of three runs
with 4 threads per SCF; the ways to carbenes at 75.8 and 77.0 in one and two of them. A
C=C bond that turns in RHF (68.7 for vinyl alcohol) breaks into two open shells, which RHF cannot describe: such an entry comes and goes and is no real barrier.

## The kernel

Matern 5/2 with one fixed length, 1.5. The length was first taken from the maximum likelihood, for the squared-exponential kernel most papers use. In
searches of 10 and 14 atoms it ran to 0.1 or to 8, and the search failed. The points of five reactions (HF/def2-SVP) were then used to
compare 5 features, 4 kernels and 7 lengths by how well they predict points not yet seen: Matern 5/2 with inverse distances and a length of 1.3 to 2 was best or close to it for
vinyl alcohol, cyclobutene and Claisen, and its own error estimate was right within a factor of about 3. The squared
exponential of the same length was several times worse.

## Limits

- **The route is the best one found**, not proven to be the best. Other mechanisms may be lower; `path_explore` looks for them, without a guarantee.
- Not an intrinsic reaction coordinate: the images follow the gradient of the model without masses.
- The number of negative curvatures of a transition state is that of the model; only the one along the reaction is computed. `task=path+freq` checks all.
- The electronic state is the one the SCF finds at each geometry. Bonds that break into open shells need `reference=uhf` and care.
- A step of the route without a transition state means that the model sees no barrier, sure to half of `path_error`, or after ten rounds none above 0.3 of
  it (0.2 kcal/mol). `message` says so. Between two true minima there is one, however low.
- Structures are the same when their inverse distances agree to 0.06 and, superimposed, their atoms to 0.4 bohr RMS and 0.8 bohr at most. Two minima closer
  than that are taken as one.
- With several workers the results are the same from run to run, whichever ends first, as long as each SCF runs with one thread. More threads round the last
  digits differently (those of the model, `threads=`, too), and a long search can then take another turn: barriers agree, the list of `task=ts` may not. The results also depend on the number of
  workers, which decides how many points a round computes.
- No external field, point charges or other terms fixed in space.
- The model takes 4000 rows (energies and gradient components), but at least 40 points and 10 more than the images of the paths it works on (at most one
  path per worker): above about 100 atoms its own cost grows to that of a gradient.
- With OpenBLAS the workers share one thread count for BLAS; with MKL each has its own. The search was tested with MKL only.

## Relaxed scans

Each point starts from the structure of the one before, with its orbitals. The coordinate is set by moving the part of the molecule beyond the bond as
a whole, then held: in internal coordinates by the projector of Peng et al. (J. Comput. Chem. 17, 49 (1996)), in Cartesian ones by leaving out its
direction. The gradient criteria leave out the force along it, which is reported as `force` (dE / d value). `OptOptions::hold` does the same for a single
minimisation, `OptOptions::hold_direction` for a direction in space (the images of a path).

## Tests

`tests/test_path.cpp`, suites `path` and `scan`: the model against a function it learned (values, derivatives, invariance, error estimate); ammonia's
inversion with one and four workers (planar transition state, the same barrier to 1e-5 hartree); HCN to HNC (one imaginary frequency); relaxed
images; setting bonds, angles and dihedrals; the torsion of hydrogen peroxide against free minimisations, its force against differences of the energy; suite `saddle`: a guess against the path, formaldehyde along a bond with the number of
imaginary frequencies, the softest mode of ammonia; both reactions of formaldehyde without naming a bond, and the methyl rotation of ethane as trivial.
