# Scalar-relativistic X2C (sfX2C-1e)

Spin-free exact two-component Hamiltonian in its one-electron variant (sfX2C-1e): the one-electron core
Hamiltonian H = T + V is replaced by the Foldy-Wouthuysen transformed one built from the modified Dirac
equation; the two-electron terms (J, K, XC) stay non-relativistic. This is what pyscf's `scf.RHF(mol).sfx2c1e()`
does with its defaults (`approx = '1e'`, `xuncontract = True`), and what NoSpherA2 uses for its own atomic densities.

## API

`include/dusk/options.hpp`:

```cpp
enum class Relativity {
  None,  ///< non-relativistic one-electron Hamiltonian T + V (default)
  X2C    ///< spin-free X2C-1e one-electron Hamiltonian; all-electron bases only (ECP atoms are refused)
};
struct Options {
  ...
  Relativity relativity = Relativity::None;
  /// Speed of light (atomic units) of Relativity::X2C. Default pyscf's value (CODATA 2014, 1/alpha); must be finite
  /// and > 0. Rounding in the decoupling grows as c^2, so very large values do not reproduce the non-relativistic
  /// limit (end of this file; the tests check the 1/c^2 law instead).
  double light_speed = 137.03599967994;
};
```

Internal (`src/x2c/x2c.hpp`, namespace `dusk`):

```cpp
/// sfX2C-1e one-electron Hamiltonian (nbf x nbf, the basis as given) for point nuclei `nuclei`, speed of light c.
/// Decontracts the basis (one primitive shell per distinct exponent per atom and l, exponents equal to 9 decimals
/// merged as pyscf does), builds S, T, V and W = bite::pnucp in it, solves the modified Dirac equation
///   [V  T          ] [A]   [S  0        ] [A]
///   [T  W/4c^2 - T ] [B] = [0  T/(2c^2) ] [B] E,
/// takes the positive-energy (electronic) solutions, renormalises them to the large-component metric S and projects
/// back onto the contracted basis: h = C^T S A (A^T S A)^-1/2 E (A^T S A)^-1/2 A^T S C (pyscf's _x2c1e_get_hcore).
/// c = opt.light_speed, bite threads = opt.threads. Throws std::invalid_argument for c <= 0 or not finite; bite's
/// limits (l <= 9 for pnucp) apply to the decontracted shells.
Matrix x2c_core_hamiltonian(const bite::Basis& basis, std::span<const bite::PointCharge> nuclei, const Options& opt);
```

```cpp
/// d/dR Tr(D (h_X2C - T - V)), natom x 3 (nucleus k on atom k), central differences with `step` (bohr): the shells and
/// the nucleus of one atom are moved together and the correction rebuilt (6 natom builds, run in parallel).
Matrix x2c_core_gradient(const bite::Basis& basis, std::span<const bite::PointCharge> nuclei, const Matrix& D,
                         const Options& opt, double step);
inline constexpr double kX2CGradientStep = 1e-2;  // SCF::gradient's step (study below)
```

Hook: `one_electron()` (`src/integrals/jk.cpp`) returns, with `Relativity::X2C`, `T` = h_X2C - V and `V` the
non-relativistic nuclear attraction, so every user of `T + V` (the SCF core Hamiltonian, the SAD atoms, the
small-basis guess) gets the X2C Hamiltonian; S is unchanged.

Refusals (std::invalid_argument):

- `Relativity::X2C` together with ECPs (`SCF::set_ecp`, either order): the ECP replaces the core that X2C describes.
- `hessian_analytic` with `Relativity::X2C`: the gradient's X2C term is a finite difference (below), so there is no
  second derivative of it; `hessian_fd` (differences of the gradients) works.
- `light_speed` <= 0 or not finite (`validate`).

`dusk_cli`: `relativity=none|x2c` (default none), `light_speed=<c>`.

The C API struct (`dusk.h`) carries `relativity` and `light_speed` (appended 2026-12-19; test "capi: relativity, solvent, COSX and ri_mixed_precision reach Options").

## What is and is not covered

- Energies of HF and KS (any functional, RHF/UHF), SCF properties from the converged density, post-HF on top of the
  X2C reference (they use the SCF's core Hamiltonian / Fock matrix).
- Point nuclei only (as pyscf's default and bite's `pnucp`).
- No picture-change correction of properties (dipoles, densities on grids, Molden files are those of the two-component
  large-component orbitals without the change of picture); external point charges and fields stay non-relativistic.
- Cost: the generalised eigenproblem has dimension 2 n_prim (n_prim = decontracted functions), O((2 n_prim)^3); for
  molecules with many heavy atoms a per-atom decoupling (pyscf `approx = 'atom1e'`) would be the next step.
- Gradient, optimisation and finite-difference Hessians: yes, with a finite-difference X2C term (next section); no
  analytic Hessian.

## Gradient (2026-12-19)

`SCF::gradient` with `Relativity::X2C` (and so `optimize`, `hessian_fd`, `dusk_cli` gradient / opt / freq) splits the
core Hamiltonian as h_X2C = T + V + (h_X2C - T - V). Nuclear repulsion, T, V, the two-electron terms, XC (with its
grid response), the field and point-charge terms and the overlap term -Tr(W dS) stay analytic: S is the non-relativistic overlap
of the contracted basis, so the energy-weighted density term is unchanged. Only the X2C correction is differentiated
numerically, by central differences of Tr(D (h_X2C - T - V)) with the shells and the nucleus of one atom moved by
+-step (`x2c_core_gradient`, src/x2c/x2c.cpp): 6 natom rebuilds of the decontracted integrals and of the decoupling,
run in parallel, one per thread (as many at once as half of `memory_mb` holds). The correction is small and smooth
(no nuclear cusp in it), so the differences of it are far more accurate than differences of the whole h_X2C would be.
BITE has no derivative of `pnucp` (a request for X2C derivative integrals exists); with one, the analytic gradient
would follow pyscf's `x2c/sfx2c1e_grad.py` (first-order response of X and R).

Step study (HF, max over all atoms and directions of |G - pyscf's analytic sfx2c1e gradient|, Eh/bohr; G with the X2C
term at the given step and everything else as DUSK computes it; test "slow-x2c: gradient step study ..."):

| step (bohr) | 5e-2 | 2e-2 | 1e-2 | 5e-3 | 3e-3 | 1e-3 | 3e-4 | 1e-4 | 1e-5 |
|---|---|---|---|---|---|---|---|---|---|
| HBr def2-SVP | 1.0e-8 | 5.9e-9 | 1.2e-8 | 1.1e-8 | 4.0e-8 | 6.4e-8 | 2.6e-7 | 4.9e-7 | 5.9e-6 |
| HI DZP-DKH | 6.6e-8 | 1.0e-8 | 8.1e-9 | 4.8e-8 | 9.7e-8 | 1.1e-7 | 3.0e-7 | 1.7e-6 | 9.8e-6 |
| CH3I DZP-DKH | 7.1e-8 | 1.4e-8 | 1.4e-8 | 3.5e-8 | 5.6e-8 | 1.6e-7 | 9.8e-7 | 2.0e-6 | 1.5e-5 |

Below 1e-2 the rounding of h_X2C (about 1e-10 Eh in Tr(D h), from the 2c^2-norm eigenproblem, not smooth in the
geometry) divided by 2 step dominates and grows as 1/step; above 2e-2 the O(step^2) truncation appears (7e-8 at 5e-2).
`kX2CGradientStep` = 1e-2 bohr: <= 1.5e-8 Eh/bohr, including the 5e-9 by which DUSK's and pyscf's non-relativistic
gradients of the same cases differ. A Hessian by `hessian_fd` (step 1e-3) carries that error divided by its step, about
1e-5 Eh/bohr^2.

Cost (16 threads, AKL cluster, DZP-DKH, tight SCF; X2C term = `x2c_core_gradient`, the rest of the gradient as without
X2C): HI 0.014 s (SCF 0.35 s); CH3I HF 0.07 s (SCF 0.41 s, whole gradient 0.18 s); iodobenzene HF (163 functions,
12 atoms, 72 builds) 0.68 s (SCF 1.04 s, whole gradient 1.75 s; one h_X2C build 0.08 s). Sequential the 72 builds took
5.9 s; one build per thread brings it to 0.7 x the SCF. The term grows as natom x (2 n_prim)^3.

Accuracy (tests "x2c: gradient against pyscf and finite differences of the energy (HBr HF, def2-SVP)" and
"slow-x2c: gradient against pyscf and finite differences (...)", tolerance 1e-6 Eh/bohr set before the comparison;
PBE on the converged grid pair of the energies, both programs with the grid response; four-point differences of
DUSK's X2C energy with h = 2e-3 bohr along one or two coordinates), max over atoms and directions, Eh/bohr:

| case | max \|g\| | X2C shift of g | DUSK - pyscf (X2C) | DUSK - pyscf (non-relativistic) | DUSK - FD(E) |
|---|---|---|---|---|---|
| HBr def2-SVP HF | 1.9e-2 | 1.3e-3 | 1.2e-8 | 4.7e-9 | 4.0e-8 |
| HBr def2-SVP PBE | 6.2e-3 | 7e-4 | 7.9e-9 | 9.4e-11 | 2.4e-8 |
| HI DZP-DKH HF | 2.4e-2 | 3.7e-3 | 8.1e-9 | 8.2e-11 | 8.7e-8 |
| HI DZP-DKH PBE | 1.2e-2 | 4.2e-3 | 8.4e-9 | 2.8e-10 | 8.1e-8 |
| HI+ DZP-DKH UHF | 1.6e-2 | 4.3e-3 | 7.2e-9 | 8.1e-11 | 8.9e-8 |
| CH3I DZP-DKH HF | 3.3e-3 | 1.1e-3 | 1.4e-8 | 4.8e-10 | 1.7e-7 |
| CH3I DZP-DKH PBE | 1.1e-2 | 2.2e-3 | 1.4e-8 | 5.0e-10 | 1.6e-7 |
The translational sum of the X2C gradient is 6e-9 to 2.2e-8 (that of the non-relativistic one 1e-14): the size of
the finite-difference error. Optimisation (HBr HF/def2-SVP, from the stretched, tilted start, default criteria): 4
evaluations, r - r_e(pyscf) = 8.1e-6 bohr, E - E_min = 4.4e-11 Eh. `hessian_fd` at pyscf's r_e: H_zz(H) 0.300525
against pyscf's 0.300522 Eh/bohr^2 (central difference of its analytic gradient), 3.2e-6 apart; 2824.5 cm^-1.
"X2C shift of g": max |g(X2C) - g(non-relativistic)| of pyscf, what the X2C term changes. FD(E) differences carry
about 1e-7 of their own (SCF convergence over h); the gradient tests' tolerance is 1e-6.

Review (2026-12-19):

- What the differences cover: each displaced build re-runs everything inside X2C at the displaced geometry (decontraction,
  S, T, V, W of the primitives, the metric, the decoupling, the renormalisation, the projection), so every R dependence
  of h_X2C is in the term; the AO overlap of the energy-weighted density term is the non-relativistic one, as in pyscf.
  Bent CH3I (every atom displaced, no symmetry), HF/DZP-DKH: all 15 components within 1.1e-7 of four-point differences
  of the X2C energy (test "slow-x2c: gradient of bent CH3I ...").
- Combinations: RI-J/K (`set_aux_basis`) and C-PCM (`solvent`) add their own gradient terms to the X2C one unchanged;
  HBr HF/def2-SVP, X2C + RI and X2C + C-PCM water against four-point differences of the energy: <= 5.1e-8 (test "x2c:
  gradient with RI and with C-PCM ..."). ECPs stay refused with X2C (above).
- Threads: the term is the same bits for any thread count and on repetition (one build per thread, sequential BLAS);
  with one worker (one thread, or `memory_mb` too small for two builds) BLAS follows `Options::threads`. Before that fix a
  threads = 1 run used threaded LAPACK above kSerialDim and differed by 8.8e-10 on iodobenzene (tests "x2c: the
  gradient's X2C term is reproducible ..." and "slow-x2c: the gradient's X2C term of iodobenzene ..."). A
  memory-limited run with several threads inside one build differs from the per-thread result by rounding only
  (iodobenzene MKL 8.8e-10; bent CH3I MKL 0, OpenBLAS 1.9e-8, bound 1e-7 in the test).
- Memory: iodobenzene DZP-DKH, 16 builds at once raise the peak resident size by 0.53 GB (one threaded build 24 MB);
  memory_mb = 200 runs 3 at a time (2.2 s instead of 1.3 s), as the estimate of 26 np^2 doubles per build and half of
  memory_mb intends.
- pyscf's PBE gradient references use its default grids.cutoff on the unpruned (400, 1454) grid: on HBr that keeps all
  1163200 points, the same grid and energy as cutoff 1e-300, and the gradient without grid response differs by 1.2e-10.
  With cutoff 1e-300 only pyscf's grid-response gradient is off (0.044 Eh/bohr): `grad/rks.py` passes `grids.cutoff`
  to `eval_ao` as the AO screening threshold, a pyscf artefact, not a grid difference to DUSK (whose non-relativistic
  PBE gradient matches the default-cutoff reference to 9.4e-11; the grid response itself is 1.3e-8 there).

## Validation (2026-12-18)

`tools/gen_x2c_refs.py` (pyscf 2.15.1, cluster): RHF and PBE of HBr, AgH and HI and UHF of HI+ in the all-electron
DZP-DKH basis (Jorge et al., pyscf's `dzp-dkh`, written to `tests/ref/dzp-dkh.gbs` and read back by both programs; its
segmented shells share exponents, so the merge of equal exponents is exercised), pyscf `sfx2c1e()` with its defaults;
PBE on matched converged grids (DUSK level 5 with 400 radial points, pyscf (400, 1454) unpruned). Tests in
`tests/test_x2c.cpp` (suite `x2c`, all in the fast set, about 5 s).

| case | E(X2C) DUSK, Eh | DUSK - pyscf | relativistic shift |
|---|---|---|---|
| HBr HF | -2604.8910753520 | 1.0e-10 | -39.5689 |
| HBr PBE | -2606.3824258150 | 1.6e-10 | -39.6975 |
| AgH HF | -5310.6283028396 | 2.5e-10 | -150.3758 |
| AgH PBE | -5312.8549151842 | 3.4e-10 | -150.6177 |
| HI HF | -7107.6956333614 | -2.8e-10 | -265.7097 |
| HI PBE | -7110.2344995210 | -2.5e-10 | -265.9459 |
| HI+ UHF | -7107.3376234401 | -2.8e-10 | -265.7173 |

Tolerances 1e-8 (HF) and 1e-7 Eh (PBE), set before the comparison. pyscf itself scatters by about 5e-10 Eh between runs
of the same input (threaded sums), so the agreement is at the noise level of both.

Other tests: the 1/c^2 law of the shift (water HF/cc-pVDZ, shift * c^2 at 10 c and 20 c agree to 6e-4; at 100 c the
shift is 5e-6 Eh); switching `relativity` on an existing SCF object rebuilds H; a basis given as general contractions
and the same basis segmented give bit-identical Hamiltonians; refusals (ECP in either order, analytic Hessian, light_speed).

Why no "c -> infinity to 1e-10" test: the eigenproblem has norm about 2c^2 and dsyevd's error is about 1e-16 of the
norm, so rounding in h grows as c^2: water at 100 c has 1e-7 Eh of noise on a 5e-6 Eh shift, and at c ~ 1e5 the result
is noise (pyscf's `_x2c1e_get_hcore` shows the same: |h_X2C - h_NR| grows again from c = 1.4e5 on).
