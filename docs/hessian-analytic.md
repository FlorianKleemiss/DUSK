# Analytic SCF Hessian (design note, S10 / F7)

Status line at the end of this file says which stages are implemented. Code: `src/hessian/analytic.cpp`,
interface in `include/dusk/hessian.hpp`. The result is the `HessianResult` of the finite-difference Hessian
(`docs/hessian.md`), so `frequencies()` and `thermo()` work unchanged.

## Interface

```cpp
struct HessianAnalyticOptions {
  double cphf_tolerance = 1e-9;   // largest element of the CPHF residual (hartree), all 3N right-hand sides
  int cphf_max_iterations = 60;
  int verbosity = 0;              // 1: one line per CPHF iteration and the timings of the parts on stdout
};
// r: the Result of scf's last run() (the checks of SCF::gradient). Closed-shell RHF / RKS only.
HessianResult hessian_analytic(SCF& scf, const Result& r, const HessianAnalyticOptions& o = {});
// SCF(m, load_basis(m, basis), o) [+ load_ecp], run(), then the above
HessianResult hessian_analytic(const Molecule& m, const std::string& basis, const Options& o,
                               const HessianAnalyticOptions& ho = {});
```

`HessianResult`: `hessian` symmetrised, `asymmetry` = largest |H_ij - H_ji| / 2 before that (here a measure of the
CPHF and SCF convergence, not of a difference step), `gradient` = `SCF::gradient(r, false)` for DFT (fixed grid, as the
Hessian) and `SCF::gradient(r)` for HF, `evaluations` = 1, `scf` = r.

## Formulas (closed shell; P = 2 C_o C_o^T the total density, W = 2 C_o eps_o C_o^T; x, y = two of the 3N coordinates)

The layout of pyscf `hessian.rhf` (partial Hessian at fixed density + skeleton derivative Fock matrices + CPHF):

    H_xy = E_nn^xy + Tr(P h^xy) + 1/2 Tr(P G^xy[P]) - Tr(W S^xy) [+ E_xc^xy at fixed P]      (1) fixed-density part
         + Tr(P^y F^x) - Tr(W^y S^x)                                                         (2) response part

* h = T + V_nuc (+ U_ecp), G[P] = J[P] - ax/2 K[P] (+ range-separated part), `^x` on an integral matrix = total
  derivative of the integrals with respect to the coordinate (all centres on the atom move), densities fixed.
* F^x = h^x + G^x[P] (+ V_xc^x at fixed P): the skeleton derivative Fock matrix, one per coordinate.
* P^y, W^y from the first-order orbitals C^y = C U^y:
  - occupied-occupied: U^y_ji = -1/2 S^y_ji (S^y in the MO basis),
  - virtual-occupied: the CPHF equations
    (eps_a - eps_i) U_ai + [C_v^T R[dP_vo(U)] C_o]_ai = -(F^y_ai - eps_i S^y_ai + [C_v^T R[dP_oo] C_o]_ai),
    dP_vo(U) = 2 (C_v U C_o^T + C_o U^T C_v^T), dP_oo = -1/2 P S^y P, R[dP] = J[dP] - ax/2 K[dP] (+ f_xc dP),
  - eps^y_ij = F^y_ij + R[dP^y]_ij - 1/2 (eps_i + eps_j) S^y_ij.
* In the MO basis (p: all MOs, i, j: occupied), with F^x, S^x transformed to nmo x nocc blocks:
  (2) = 4 sum_pi F^x_pi U^y_pi - 4 sum_pi S^x_pi U^y_pi eps_i - 2 sum_ij S^x_ij eps^y_ij.
* The sum (1) + (2) is symmetric in x, y only at convergence; it is symmetrised and the asymmetry reported.

## CPHF solver

All 3N right-hand sides at once, preconditioned conjugate gradients on the symmetric positive definite operator
L U = (eps_a - eps_i) U + C_v^T R[dP_vo(U)] C_o with the preconditioner 1 / (eps_a - eps_i), one
`response_products(scf, r, trials, ResponseSpin::Singlet)` call per iteration (trial t = C_v U_t C_o^T + transpose =
dP/2, the response header's convention; R = J - K + fxc of its result). A right-hand side leaves the iteration when its
residual is below `cphf_tolerance`. The three translations are linear combinations of the others and are solved like
every other (no special case). DUSK's response layer does the J/K with the builder of the SCF (exact, RI) and the XC
kernel, so the CPHF matrix is consistent with the energy that is differentiated. Throws std::runtime_error when
`cphf_max_iterations` is reached (an unstable or nearly unstable reference).

## Integral derivatives and the BITE functions used

| term | BITE function | remark |
|---|---|---|
| Tr(P T^xy), Tr(P V^xy), Tr(W S^xy) | `kinetic_hessian`, `nuclear_hessian`, `overlap_hessian` (hessians.hpp) | contracted 3N x 3N |
| Tr(P U_ecp^xy) | `ecp_hessian` (ecp.hpp) | |
| 1/2 Tr(P G^xy[P]) exact | `coulomb_4c_hessian`, one term Da = Db = P, cj = 1/2, ck = -ax/4; second call with omega for short-range K | |
| S^x, T^x per atom | `overlap_deriv`, `kinetic_deriv` (ip1 form), rows of the atom + transpose | 3 n^2 each |
| V^x per atom (functions and the nucleus) | `nuclear_deriv_atoms` (hessians.hpp) | batched over atoms |
| U_ecp^x per atom | `ecp_deriv_atoms` (ecp.hpp) | |
| G^x[P] exact | `DerivEngine::coulomb(a, b, c, d)` (derivatives.hpp), own quartet loop | see below |
| RI-J: c gamma^xy, c M^xy c | `coulomb_3c_hessian`, `coulomb_2c_hessian` | |
| RI: (mn\|P)^x, (P\|Q)^x | `coulomb_3c_deriv_orb`, `coulomb_3c_deriv_aux`, `coulomb_2c_deriv` (dense ip1 tensors) | 3 n^2 naux doubles each |
| XC: AO values with 2nd / 3rd derivatives | `ao_values` order 2 (LDA), 3 (GGA) | stage 3 |

**G^x[P] with exact integrals.** BITE has no driver for derivative J/K matrices (`coulomb_4c_deriv` is the dense
3 n^4 tensor: 4.8 GB at 119 functions). `analytic.cpp` therefore loops over the unique shell quartets itself
(a >= b, c >= d, ab >= cd), takes the twelve derivative blocks [centre][xyz] of `DerivEngine::coulomb`, adds the
blocks of centres on the same atom and digests each into the J- and K-type matrices of that atom's three coordinates
(the eight images of the quartet). Screening: a quartet is skipped when max(Qd_ab Q_cd, Q_ab Qd_cd) max|P|
< `Options::integral_threshold` (rigorous element bounds, `coulomb_3c_deriv_bounds` gives the pair factors Q, Qd).
Memory: 3N n^2 doubles per thread (the thread count is reduced to fit 3/4 of `Options::memory_mb`).
Check built into the tests: 1/2 Tr(P G^x[P]) + ... reproduces `SCF::gradient`.

**Density fitting (stage 2).** The fitted energy is differentiated exactly (the auxiliary basis moves, M^-1 is
differentiated as -M^-1 M^x M^-1; a linearly dependent auxiliary basis is refused as by the gradient). With
b^ij_P = (ij|P), c^ij = M^-1 b^ij, r^ij,x = b^ij,x - M^x c^ij and the quadratic form q(b) = b M^-1 b
(E_J = 1/2 q(gamma), gamma = 2 sum_i b^ii; E_K = -ax sum_ij q(b^ij)):

    q^xy = 2 c b^xy - c M^xy c + 2 r^y M^-1 r^x                                     (fixed orbitals)
    J^x_pj = b^pj,x c + b^pj M^-1 r^x_J,   K^x_pj = 2 sum_i (b^pi,x c^ij + c^pi r^ij,x)   (skeleton Fock, MO basis)

The second-derivative terms `2 c b^xy - c M^xy c` come from `coulomb_3c_hessian(D, c)` and `coulomb_2c_hessian(c, c)`;
for exchange the weight is not a product D x c, so they are called once per occupied pair i >= j with
D^ij = C_i C_j^T and c^ij (nocc (nocc + 1) / 2 calls). The first-derivative three-index integrals come from the dense
ip1 tensors, half-transformed once. Both limit this path to small and medium molecules; the BITE requests below
remove the limits.

**XC (stage 3).** As pyscf `hessian.rks` without grid response (weights and points fixed): `dft::XC::hessian` adds
E_xc^xy at fixed P and V_xc^x at fixed P; the kernel in the CPKS comes through `response_products`. With phi^x =
-d_x phi for a function on the displaced atom, rho^x = -2 sum_{mu on A} d_x phi_mu (P phi)_mu (grad rho^x with one AO
derivative more, sigma^x = 2 grad rho . grad rho^x) and f the energy density of libxc (unpolarised):

    E_xc^xy = sum_p w [ f_rr rho^x rho^y + f_rs (rho^x sigma^y + sigma^x rho^y) + f_ss sigma^x sigma^y
                        + 2 f_s grad rho^x . grad rho^y + f_r rho^xy + 2 f_s grad rho . grad rho^xy ]
    V_xc^x  = sum_p w [ (f_rr rho^x + f_rs sigma^x) phi phi + (2 (f_rs rho^x + f_ss sigma^x) grad rho + 2 f_s grad rho^x) . grad(phi phi)
                        + f_r (phi phi)^x + 2 f_s grad rho . grad (phi phi)^x ]

rho^xy has a part with both derivatives on one function (second AO derivatives, third for its gradient) and a pair
part 2 sum_{mu on A, nu on B} P d_x phi_mu d_y phi_nu, which is contracted per grid block with nine nb x nb matrix
products. Cost per block: 3 x (atoms in the block) Vxc-like products for V_xc^x. Per thread 3N + 3 matrices of nbf^2
doubles. Meta-GGAs (tau and laplacian terms) and VV10 are refused; unrestricted is not written.

## Refused (std::invalid_argument, before any work)

Everything `SCF::gradient` refuses (ROHF, X2C, COSX with the overlap fit, host J/K, nmo < nbf, unconverged, wrong Result, double hybrids),
and in addition: unrestricted references, perturbations with a non-zero strength and `Options::solvent`, fractional
occupation, range-separated hybrids with RI-K, meta-GGA and VV10 functionals, and what a stage listed as missing in the
status line below would need.

## Requests to BITE (not edited here)

1. `coulomb_4c_deriv_jk`: derivative J/K matrices contracted with a density, per listed atom and direction
   (out[k][x][mu][nu] = sum_ls P_ls d(mu nu|la si)/dR_{atoms[k],x} and the K analogue), with the screening and the
   pair views of `coulomb_4c_gradient`. Today DUSK loops over `DerivEngine::coulomb(a, b, c, d)` blocks itself.
2. `coulomb_3c_hessian` / `coulomb_2c_hessian` with general weights (Gamma[mu][nu][P] as a callback or tensor per shell
   triple; G[P][Q] as a matrix): the RI-K second-derivative term needs nocc (nocc + 1) / 2 calls today.
3. Per-atom contracted three-index first derivatives (d(mn|P)/dR_A contracted with a density over mn, or with
   coefficient vectors over P), the 3c analogue of `nuclear_deriv_atoms`, instead of the dense 3 n^2 naux tensors.

## Tests (suite `hessian`)

* "hessian: analytic RHF Hessian against pyscf (water, NH3, CO2; exact and RI)": references
  `tests/ref/hessian_pyscf.inc` (exact rows existing; RI rows added by `tools/gen_hessian_refs.py`, pyscf `df.hessian`
  with `auxbasis_response = 2`), tolerance 1e-7; the default and the tight convergence.
* "hessian: analytic and finite-difference Hessians agree (with ECP: HI)": F6's Hessian within its step-study error
  (water HF exact and RI-JK, HI with def2-ECP).
* "hessian: analytic RKS PBE Hessian against pyscf" (grid fixed in both; PBE at grid levels 3 and 5, LDA, B3LYP), 1e-6.
* "slow-hessian: analytic RKS Hessians against pyscf (NH3 PBE, water PBE with RI-J, water wB97X)", 1e-6.
* "slow-hessian: analytic (fixed grid) and finite-difference (grid response) PBE0 Hessians, grid levels 3 and 5".
* "hessian: analytic Hessian, what is refused and the options".
* "cli: freq_method=analytic gives dusk::hessian_analytic's frequencies (HF; PBE with D3)" (suite `cli`).

## Status

* Stage 1 (done): RHF, exact four-index integrals, ECPs. def2-SVP against pyscf `hessian.rhf`: water 1.1e-9, NH3
  5.7e-10, CO2 1.4e-9 hartree/bohr^2 (very tight SCF; 1.9e-9 with `Convergence::tight()`, 3.1e-7 with the default
  convergence); against the finite-difference Hessian water 4.0e-7, HI (def2-ECP) 1.7e-7; 12 CPHF iterations.
* Stage 2 (done): RHF with RI-JK (def2-universal-jkfit) against pyscf `df.hessian` (auxbasis_response = 2): water
  1.1e-9, NH3 5.8e-10, CO2 1.3e-8; water against the finite-difference Hessian 4.0e-7. Range-separated
  exchange with RI-K is refused. (An earlier RI-J + exact-K fallback of the builder was removed in integration,
  db026db: with RI the exchange is always fitted.)
* Stage 3 (done): RKS with LDA and GGA functionals and hybrids, `dft::XC::hessian` (src/dft/xc.cpp), grid fixed.
  Against pyscf `hessian.rks` on DUSK's grid (def2-SVP): grid level 3 water LDA 6.2e-10, PBE 8.9e-10, B3LYP 7.9e-10,
  wB97X (exact integrals) 3.8e-9; grid level 5 water PBE 5.3e-7, NH3 PBE 2.3e-7, water PBE with RI-J 5.3e-7 (at
  level 5 the energies of the two programs already differ by 2-3e-10, at level 3 by < 1e-12). Cause (review,
  2026-12-19): the reference grid, not the Hessian. DUSK drops grid points of Becke weight < 1e-15, the pyscf mirror
  of its grid (`dusk_grid` of tools/gen_pyscf_gradient_refs.py) keeps them: water level 5 has 16658 such points
  (level 3: 306), all near the nuclei, where the second derivatives of the tight functions are largest. With them
  removed from pyscf's grid (same SCF and Hessian otherwise) water level 5 agrees to 1.6e-9 (energy 6e-14), NH3
  level 5 to 2.3e-10, water level 3 to 7.4e-10. The test references were left as generated (the grid-5 tolerance
  1e-6 covers the difference).
  Against DUSK's finite-difference Hessian with grid response, water PBE0: 2.9e-4 / 0.09 cm^-1 at level 3, 5.4e-7 /
  0.003 cm^-1 at level 5 (the fixed-grid error; most of it is in the translations and rotations).
* Stage 4 (done): `dusk_cli freq_method=analytic` (`task=freq`, `opt+freq`; D3 by differences of its gradient).
  Timing, alanine def2-SVP (13 atoms, 119 functions; 16 threads of a cluster node, clang + MKL build; wall time of the
  Hessian without the reference SCF, `frequencies.seconds` of the JSON; one run each):

  | method | analytic | finite differences (79 gradients) | ratio | largest frequency difference |
  |---|---|---|---|---|
  | HF, exact integrals | 11.1 s (17 CPHF iterations) | 64.0 s | 5.8 | 0.002 cm^-1 |
  | PBE, grid level 3 | 22.7 s (14) | 132.3 s | 5.8 | 2.6 cm^-1 (fixed grid against grid response) |
  | B3LYP, grid level 3 | 23.0 s (15) | not run | | |
  | HF, RI-JK (def2-universal-jkfit) | 18.8 s (17) | 25.4 s | 1.4 | 0.002 cm^-1 |

  The RI Hessian spends 13.3 s of its 18.8 s in the density-fitted second-derivative and first-derivative parts
  (dense three-index derivative tensors, one `coulomb_3c_hessian` call per occupied pair for the exchange) and 5.4 s
  in the coupled-perturbed equations: requests 2 and 3 of "Requests to BITE" are what would change that.

Memory (review, 2026-12-19): `memory_mb` bounds each large work array of the Hessian on its own (the per-thread
derivative Fock and XC accumulators, the density-fitting tensors: 3/4 of `memory_mb` each), on top of what the SCF
object keeps (J/K builder, grid cache); the response products of the 3N CPHF trials (all at once; the exact
builders hold nthreads x 2 nbf^2 doubles per trial) are not counted. Alanine def2-TZVP HF (228 functions), 16
threads, `memory_mb` 1000: peak RSS of the SCF alone 0.86 GB, with the analytic Hessian 2.0 GB (1.48 GB with
`MALLOC_ARENA_MAX=1`: glibc's per-thread arenas hold the rest), 1.3 GB at 4 threads; PBE 2.1 GB. At `memory_mb`
300 the SCF stays at 0.31 GB but the Hessian still reaches 0.85 GB in BITE's four-index second derivatives and
1.39 GB in the CPHF: those two parts do not shrink with `memory_mb`. RI-HF at `memory_mb` 3500 1.96 GB; at 1500
refused after the SCF (tensors 1645 MB). Shortcut: the CPHF products are not batched by `memory_mb`; batch the 3N
trials (and ask BITE for a bounded `coulomb_4c_hessian`) before relying on `memory_mb` for the analytic Hessian.

Not done (what remains): unrestricted references (UHF / UKS); meta-GGA and VV10 functionals; grid response of the
Kohn-Sham Hessian (weight derivatives); RI-K for range-separated hybrids; COSX; solvent and external-field terms;
an RI path that scales to large molecules (now dense in the three-index derivatives); analytic D3 second derivatives.
