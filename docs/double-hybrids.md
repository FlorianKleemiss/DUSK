# Double hybrids (2026-12-04)

Usage: [user-guide.md](user-guide.md), section 4, "Double hybrids". Code: `dh_table` in `src/dft/xc.cpp` (SCF part),
`double_hybrid` in `src/post/mp2.cpp` (MP2 part), tests in `tests/test_dh.cpp`, references from `tools/gen_dh_refs.py`.

    E = E_SCF + c_os E_MP2(opposite spin) + c_ss E_MP2(same spin) [+ E_D4]
    E_SCF = ax E_x(HF) + sum_k w_k E_k(semi-local, libxc) + J + one-electron + nuclear, converged self-consistently

The MP2 energies use the converged KS orbitals and eigenvalues, without a singles term (as ORCA, pyscf, psi4); frozen
core by default `dusk::chemical_core(scf.molecule())`: pyscf's table (`pyscf.data.elements.chemcore`; per atom H-Be 0,
B-Mg 1, Al-Zn 5, Ga-Sr 9, Y-Cd 14, In-Yb 18, Lu-Hg 23, Tl-Rn 34 orbitals) less half the electrons an ECP replaces, at
least 0 (def2 ECPs: Rb-Cd 0, In-Xe 4, Cs-La 0, Ce-Yb 4, Lu 9, Hf-Hg 0, Tl-Rn 4).

Which definition: pyscf's. ORCA 6.1.1's default frozen core gave the same count on every row probed (MP2/def2-SVP
atoms, 2026-12-18: Be 0, Mg 1, Ca 5, Zn 5, Kr 9 all-electron; Sr 0, Cd 0, Xe 4, Ba 0, Hg 0, Rn 4 with ORCA's def2 ECPs);
the lanthanides and the all-electron 4d/5d rows were not probed in ORCA. Until 2026-12-18 DUSK froze 1 orbital on Li
and Be and 5 on Na and Mg (claimed to be ORCA's and pyscf's, but both freeze 0 and 1 there) and threw beyond Ar. Tests
"mp2: chemical_core counts against pyscf" (every Z 1-86, all-electron and def2 ECP) and "dh: automatic frozen core
beyond Ar and with ECPs against pyscf" (HBr, HI B2PLYP).

## Parameters and sources

libxc (6.2.2 here, 7.1.2 in pyscf 2.15.1) has no double hybrids, so each one is built from libxc components with
weights (and, for PWPB95, libxc external parameters). Every set was checked against ORCA 6.1.1's printout (ScalHFX,
ScalDFX, ScalDFC, "Perturbative correction", "Scaling for aa/bb / ab pairs") and, where it has the functional, psi4's
`dh_functionals.py` (master, 2026-12-05).

| method | ax | semi-local exchange | semi-local correlation | c_os | c_ss | source |
|---|---|---|---|---|---|---|
| `b2plyp` | 0.53 | 0.47 B88 | 0.73 LYP | 0.27 | 0.27 | Grimme, J. Chem. Phys. 124, 034108 (2006) |
| `b2gp-plyp` | 0.65 | 0.35 B88 | 0.64 LYP | 0.36 | 0.36 | Karton et al., J. Phys. Chem. A 112, 12868 (2008) |
| `mpw2plyp` | 0.55 | 0.45 mPW91 | 0.75 LYP | 0.25 | 0.25 | Schwabe, Grimme, Phys. Chem. Chem. Phys. 8, 4398 (2006) |
| `dsd-pbep86` | 0.72 | 0.28 PBE | 0.44 P86 (PZ81) | 0.51 | 0.36 | Kozuch, Martin, J. Comput. Chem. 34, 2327 (2013), the set fitted without dispersion |
| `revdsd-pbep86-d4` | 0.69 | 0.31 PBE | 0.4224 P86 (PZ81) | 0.5935 | 0.0566 | Santra, Sylvetsky, Martin, J. Phys. Chem. A 123, 5129 (2019); PZ81 row of Table 1 of arXiv:2211.03105; D4 s6 0.5917, s8 0, a1 0.371, a2 4.201, s9 1 |
| `pwpb95` | 0.50 | 0.50 mPW91 (bt 0.00444, alpha 0.32620/X2S^2, expo 3.7868) | 0.731 B95 (css 0.03241, copp 0.00250) | 0.269 | 0 | Goerigk, Grimme, J. Chem. Theory Comput. 7, 291 (2011) |
| `pbe0-dh` | 0.5 | 0.5 PBE | 0.875 PBE | 0.125 | 0.125 | Bremond, Adamo, J. Chem. Phys. 135, 024106 (2011) |
| `pbe-qidh` | 3^(-1/3) = 0.693361 | 1 - ax PBE | 2/3 PBE | 1/3 | 1/3 | Bremond, Sancho-Garcia, Perez-Jimenez, Adamo, J. Chem. Phys. 141, 031101 (2014) |

libxc ids: B88 `gga_x_b88`, LYP `gga_c_lyp`, mPW91 `gga_x_mpw91` (Adamo-Barone, libxc's defaults 0.00426 / 100 / 3.72
except in PWPB95), PBE `gga_x_pbe` / `gga_c_pbe`, P86 `gga_c_p86` (on PZ81 local correlation), B95 `mgga_c_bc95`. The
PWPB95 parameters are those psi4 sets on the same libxc functionals (libxc's PW6B95 uses the same form with 0.00538,
1.7382/X2S^2, 3.8901, 0.03668, 0.00262). The papers themselves were not at hand: the numbers are the ones the papers
are cited for by ORCA and psi4, which agree with each other and with the energies below. Other double hybrids
(XYG3, DSD-BLYP, the D3BJ-fitted DSD sets, PTPSS, ...) are refused by name.

Two places where DUSK and ORCA define a functional differently (both measured, water def2-SVP):

1. **P86.** ORCA's P86 is the P86 gradient correction on VWN5 local correlation (libxc `gga_c_p86vwn`): pyscf with
   `0.72*HF + 0.28*GGA_X_PBE, 0.44*GGA_C_P86VWN` on (150, 974) gives -76.11622547571 Eh, ORCA's DSD-PBEP86 SCF part is
   -76.11622547462; with `GGA_C_P86` (PZ81) pyscf gives -76.11429074651, 1.93e-3 Eh away. This is kept in the repository:
   `tools/gen_dh_refs.py --p86vwn` runs the DSD cases in pyscf with `gga_c_p86vwn` and dh_table's weights
   (`tests/ref/dh_p86vwn.inc`), and the fast test "dh: the DSD parameters of dh_table give ORCA's DSD energies ..."
   asserts ORCA's SCF part (2e-5 Eh) and, scaled by dh_table's c_os and c_ss, ORCA's MP2 part (1e-6 Eh). ORCA's
   parameters were entered independently, so this ties ax, the P86 weight and the scalings of `dsd-pbep86` and
   `revdsd-pbep86-d4` to them (results below). The parametrisations used
   PZ81-P86 (Gaussian, Q-Chem; arXiv:2211.03105 discusses this and gives a separately fitted VWN5 set for revDSD), and
   so do psi4 and DUSK. ORCA's DSD-PBEP86 and revDSD-PBEP86-D4/2021 are therefore not DUSK's: 1.9e-3 / 1.4e-3 Eh
   (water / CH3), reported in the test, not asserted.
2. **PBE-QIDH.** ORCA uses 0.69 / 0.31 / 0.67 / 0.33 (rounded); DUSK the defining ax = 3^(-1/3), c = 1/3. The ORCA
   reference is run with `ScalHFX`, `ScalDFX`, `ScalDFC`, `ScalLDAC`, `ScalMP2C` set to the exact values.

Also: ORCA's PBE constants are rounded (mu 0.21952, beta 0.066725); the ORCA references set libxc's (`XMuePBE`,
`CBetaPBE`), as `tools/gen_pyscf_orca_refs.py` does.

## Verification

Water and the methyl radical (UKS), def2-SVP; MP2 part exact or with def2-svp-rifit (= def2-SVP/C). DUSK on grid level 5
with 400 radial points, `Convergence::tight()`; pyscf 2.15.1 on (400, 1454) unpruned (`grids.cutoff = 1e-300`, both
grids converged, which is what "matched" means here: the grids are not point-for-point the same, but both are converged
far below the tolerance, as docs/crosscheck.md found for this pair of settings);
ORCA 6.1.1 with DefGrid3, AngularGrid 7, IntAcc 8, NoRI NoCOSX for the SCF part. Tolerances fixed before the references
were computed: pyscf SCF part 1e-6 Eh, unscaled MP2 parts 1e-8 Eh; ORCA total 2e-5 Eh, scaled MP2 part 1e-6 Eh, D4
1e-7 Eh. Test "slow-dh: double hybrids against pyscf (matched grids) and ORCA 6.1.1" (14 cases, 1.5-2.5 min), DUSK minus
reference, Eh (Windows, 2026-12-05):

| case | pyscf SCF part | pyscf MP2 os | pyscf MP2 ss | ORCA total | ORCA MP2 part | ORCA D4 |
|---|---|---|---|---|---|---|
| water B2PLYP | 1.3e-9 | 2.0e-11 | 9.8e-13 | 5.3e-9 | -3.5e-9 | |
| water B2GP-PLYP | 9.5e-10 | 1.8e-10 | 7.2e-11 | -2.8e-9 | -9.3e-9 | |
| water mPW2PLYP | 1.2e-9 | 2.6e-11 | 2.4e-12 | 4.0e-9 | -2.4e-10 | |
| water DSD-PBEP86 | 1.3e-8 | 1.8e-10 | 8.5e-11 | (1.93e-3, P86) | (-8.0e-6) | |
| water revDSD-PBEP86-D4 | 9.5e-9 | 2.3e-10 | 8.7e-11 | (1.85e-3, P86) | (-7.7e-6) | -7.0e-8 |
| water PWPB95 | 1.4e-9 | -2.1e-9 | -1.4e-9 | -1.2e-8 | -5.2e-9 | |
| water PBE0-DH | 1.4e-9 | -2.4e-9 | -1.5e-9 | 6.7e-9 | -4.7e-10 | |
| water PBE-QIDH | 8.6e-10 | 1.6e-10 | 6.1e-11 | -2.6e-10 | -3.1e-9 | |
| water B2PLYP, RI | 1.3e-9 | 2.0e-11 | 8.7e-13 | 5.3e-9 | -3.9e-9 | |
| water DSD-PBEP86, RI | 1.3e-8 | 1.8e-10 | 8.5e-11 | (1.93e-3, P86) | (-8.0e-6) | |
| CH3 B2PLYP | 3.8e-10 | -2.7e-11 | 2.8e-11 | 2.4e-10 | 2.5e-9 | |
| CH3 DSD-PBEP86 | -8.1e-9 | 1.0e-10 | 3.8e-11 | (1.36e-3, P86) | (-1.8e-5) | |
| CH3 PWPB95 | 4.1e-10 | 8.8e-11 | 1.7e-10 | -5.2e-9 | 7.4e-10 | |
| CH3 B2PLYP, RI | 3.8e-10 | -2.7e-11 | 2.8e-11 | 2.4e-10 | 1.6e-9 | |

All asserted differences pass; the largest against pyscf are 1.3e-8 Eh (SCF part, DSD-PBEP86) and 2.4e-9 Eh (MP2
parts), against ORCA on its own grid 1.2e-8 Eh (total) and 9.3e-9 Eh (MP2 part). Values in brackets: ORCA's DSD
functionals use another P86 (see above), reported only. The D4 of revDSD-PBEP86-D4 is 7e-8 Eh from ORCA's
(-1.64258e-4 Eh): DUSK's D4 agrees with dftd4-python to 5e-15 Eh (`tests/ref/d4_ref.json`), so this is ORCA's D4
implementation, within the fixed 1e-7.

Fast tests ("dh: ..."): the parameter table (exact-exchange sum rule ax + w_x = 1 for all), the total as the sum of its
parts, the MP2 part = `mp2(..., {.relaxed = false})` on the KS reference (and its energies-only path the same numbers), RI MP2 part within 1e-4 Eh of the exact one,
the D4 of revDSD-PBEP86-D4 = `d4_dispersion` with its parameters, an RI-JK SCF part, and the refusals (gradient,
response products, CCSD on a DH reference, `double_hybrid` on B3LYP, bad frozen core, XYG3,
revDSD without its D4, DSD-BLYP, B2K-PLYP, PTPSS). `tools/check_dusk_cli.py ... M` runs the pyscf cases through
`dusk_cli` (section M: the same tolerances, and `energy` = `double_hybrid.e_total`; `post`, `density`, `gradient` and
D4 on revDSD or, without `d4_functional`, on DSD-PBEP86 refused; `method=b2gp-plyp dispersion=d4` finds `b2gpplyp`):
20 runs, 63 checks, none failed (2026-12-05).

ORCA's own DSD energies with ORCA's P86 (fast test "dh: the DSD parameters of dh_table give ORCA's DSD energies ...",
pyscf with `gga_c_p86vwn` and dh_table's weights minus ORCA, Eh; fixed tolerances 2e-5 and 1e-6 as for the other ORCA
rows): water DSD-PBEP86 SCF part 3.4e-10, MP2 part 4.8e-9; water revDSD-PBEP86-D4 1.7e-9, 3.6e-9; water DSD-PBEP86 RI
4.3e-10, 4.7e-9; CH3 DSD-PBEP86 -1.0e-10, 3.5e-10. So the 2e-3 Eh above is the P86 alone, and ax, the P86 weight,
c_os and c_ss of both DSD rows equal ORCA's.

## Relaxed density (AH1, 2026-12-20)

`double_hybrid(scf, r, {.relaxed_density = true}).D_relaxed`: D_KS + c_ss P_ss + c_os P_os + the orbital relaxation of
that weighted MP2 Lagrangian. E_KS is stationary in the orbitals, so its field derivative is D_KS alone. The MP2 part is
the Hylleraas functional on the KS orbitals with the KS Fock matrix; differentiating it as for HF-MP2 (src/post/mp2.cpp)
changes two things: the Fock response of the Lagrangian, 2 G[P'], is the KS one (J - ax K - bx K_omega + fxc of the SCF
part, `response_products`), and the Z-vector is solved with the KS orbital Hessian (`z_vector`). The frozen-core block
(s_ic from f_ic = 0) is unchanged, with the KS eigenvalues. RI MP2 part: the Lagrangian from Gamma as for RI-MP2; RI-JK
SCF part: its own builders in the response (the stationarity of its energy).

Verification (fast tests "dh: relaxed B2PLYP density dipole is dE/dF (water RKS, OH UKS, frozen core)", "dh: relaxed
density of a spin-component-scaled double hybrid and with an RI MP2 part (water)", slow "slow-dh: relaxed B2PLYP density
dipole is dE/dF (CH3CHO RKS, frozen core 0 and 1)"; def2-SVP, grid 2, field along z, Richardson over h = 1e-3, 5e-4,
tolerance 1e-6 au fixed before the runs), relaxed minus finite field, au:

| case | total | MP2 part only |
|---|---|---|
| water B2PLYP, frozen core 0 | 1.2e-10 | 2.2e-10 |
| water B2PLYP, frozen core 1 | 1.2e-10 | 2.1e-10 |
| OH UKS B2PLYP, frozen core 1 (SCF commutator 1e-9) | -6.9e-10 | -4.4e-10 |
| water B2PLYP, frozen core 1, RI MP2 part (def2-svp-rifit) | 1.0e-10 | 2.0e-10 |
| water DSD-PBEP86 (c_os != c_ss), frozen core 1 | -8.5e-7 | -3.3e-9 |
| CH3CHO B2PLYP, frozen core 0 | -8.8e-12 | 1.4e-10 |
| CH3CHO B2PLYP, frozen core 1 | -2.2e-11 | 1.2e-10 |

The DSD-PBEP86 total is off by its SCF part: D_KS alone misses the field derivative of e_scf by -8.4e-7 au on grid 2
(no MP2 involved; P86 correlation), so its test checks the MP2 part (dipole of D_relaxed - D_KS against the difference
of e_total - e_scf). The MP2 part moves the dipole by 1.6e-2 (water), 1.4e-2 (OH) and 5.8e-2 au (CH3CHO) from D_KS. Also checked:
tr(D S) = N per spin (1e-10), symmetry, and for B2PLYP D_KS + c (mp2 relaxed - D_KS) = D_relaxed (1e-12). The HF-MP2
path is unchanged: dusk_cli `post=mp2 density=both` (water RHF frozen core 1; water cation UHF) writes byte-identical
densities before and after. Not compared with pyscf: pyscf 2.15.1 has no double-hybrid relaxed density (the `dh`
add-on is not installed).

Independent review check (dusk_cli, def2-SVP, grid 2, frozen core 1, all three field components, Richardson over
h = 1e-4, 2e-4): NH3 B2PLYP total <= 3.7e-9 au (MP2 part <= 5e-11), same with the RI MP2 part (def2-svp-rifit) <= 3.7e-9
(<= 5e-11); NH2 UKS PWPB95 (meta-GGA kernel, c_ss = 0) <= 2.4e-9 (<= 3.0e-9); NH2 UKS DSD-PBEP86 MP2 part <= 1.1e-9, its
SCF part -8.7e-7 along x, the same with the claude/integration build (pre-existing; there water DSD-PBEP86 at another
geometry is 6.1e-6 off). The Z-vector right-hand side is scaled to max 1: unscaled, the solve failed at the default
integral_threshold 1e-12 (CH3CHO def2-SVP / def2-TZVP B2PLYP; test "dh: relaxed density at the default integral
threshold (CH3CHO def2-SVP B2PLYP)"). Peak memory CH3CHO def2-TZVP B2PLYP: 2.28 GB with or without the relaxed density
(exact MP2 part, default memory_mb), 0.23 GB at memory_mb = 100, RI 0.65 / 0.25 GB.

## Not done (shortcuts in the code)

- Gradients and response properties of double hybrids: refused (`SCF::gradient`, `response_products`). The relaxed
  density exists since AH1 (below); a gradient would add the derivative integrals and the XC kernel's nuclear derivative
  on top of the same Z-vector.
- The MP2 part is DUSK's plain O(N^5) MP2 (energies only: no amplitudes or density kept, `MP2Options::density = false`;
  the MO integral blocks in memory or on disk) or the RI-MP2 of `df_correlation`: fine for small molecules, no
  batching for large ones.
