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

Hook: `one_electron()` (`src/integrals/jk.cpp`) returns, with `Relativity::X2C`, `T` = h_X2C - V and `V` the
non-relativistic nuclear attraction, so every user of `T + V` (the SCF core Hamiltonian, the SAD atoms, the
small-basis guess) gets the X2C Hamiltonian; S is unchanged.

Refusals (std::invalid_argument):

- `Relativity::X2C` together with ECPs (`SCF::set_ecp`, either order): the ECP replaces the core that X2C describes.
- `SCF::gradient` with `Relativity::X2C`: the analytic gradient needs the derivative of `pnucp` and of the X2C
  decoupling, which BITE does not offer (no `pnucp` derivative in `extern/bite-src/include/bite/`): "needs BITE".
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
- No gradient (see above).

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
and the same basis segmented give bit-identical Hamiltonians; refusals (ECP in either order, gradient, light_speed).

Why no "c -> infinity to 1e-10" test: the eigenproblem has norm about 2c^2 and dsyevd's error is about 1e-16 of the
norm, so rounding in h grows as c^2: water at 100 c has 1e-7 Eh of noise on a 5e-6 Eh shift, and at c ~ 1e5 the result
is noise (pyscf's `_x2c1e_get_hcore` shows the same: |h_X2C - h_NR| grows again from c = 1.4e5 on).
