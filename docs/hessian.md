# Hessian, harmonic frequencies, thermochemistry

The nuclear Hessian by central differences of DUSK's analytic gradients (`SCF::gradient`, or any other energy-and-
gradient function), harmonic vibrational frequencies of the mass-weighted Hessian with overall translations and rotations
projected out, and rigid rotor - harmonic oscillator (RRHO) thermochemistry of the ideal gas with the rotational
symmetry number from the geometry and optional quasi-RRHO corrections. Frequencies and
thermochemistry follow `pyscf.hessian.thermo` (same masses, projection and formulas), so the numbers are comparable.

The analytic Hessian (`dusk::hessian_analytic`, `dusk_cli freq_method=analytic`; RHF / UHF and LDA / GGA / hybrid
RKS / UKS) returns the same `HessianResult` from one SCF: docs/hessian-analytic.md. Everything below about frequencies
and thermochemistry applies to it unchanged.

## API

`include/dusk/hessian.hpp` (signatures; the header has the full comments):

```cpp
struct HessianOptions {
  double step = 1e-3;          ///< central-difference step of every Cartesian coordinate, bohr
  bool grid_response = true;   ///< SCF overloads: SCF::gradient(r, grid_response)
  int verbosity = 0;           ///< 1: one line per displacement on stdout
  std::function<void(int, int)> on_evaluation;  ///< (done, total), total = 6N + 1
};
struct HessianResult {
  Molecule molecule; double energy; Matrix gradient;  ///< the reference geometry, its energy and gradient
  Matrix hessian;              ///< 3N x 3N, hartree/bohr^2, index 3 * atom + xyz, symmetrised
  double asymmetry;            ///< largest |H_ij - H_ji| / 2 before symmetrisation
  int evaluations;             ///< 6N + 1
  std::optional<Result> scf;   ///< SCF overloads: the SCF at the reference geometry
};
HessianResult hessian_fd(const Molecule& m, const EnergyGradientFunction& f, const HessianOptions& ho = {});
HessianResult hessian_fd_scf(const Molecule& m, const SCFFactory& make, const HessianOptions& ho = {},
                             const EnergyGradientFunction& add = {});
HessianResult hessian_fd(const Molecule& m, const std::string& basis, const Options& o, const HessianOptions& ho = {});
HessianResult hessian_fd(const Input& in, const HessianOptions& ho = {});

double atomic_mass(int Z);     ///< standard atomic weight (isotope average), amu, Z = 1 .. 118

struct Frequencies {
  std::vector<double> frequencies;      ///< cm^-1, ascending, 3N - n_external; imaginary ones negative
  std::vector<double> force_constants;  ///< hartree/(bohr^2 amu)
  Matrix modes;                         ///< 3N x nvib, Cartesian displacements, columns normalised
  std::vector<double> reduced_masses, masses;  ///< amu
  int n_external; bool linear; int imaginary;
};
Frequencies frequencies(const Molecule& m, const Matrix& hessian, const std::vector<double>& masses = {});

int rotational_symmetry_number(const Molecule& m, double tolerance = kSymmetryTolerance /* 1e-2 bohr */,
                               const std::vector<double>& masses = {});
struct ThermoOptions {
  double temperature = 298.15, pressure = 101325.0;
  int symmetry_number = 0;                       ///< 0: rotational_symmetry_number(m, symmetry_tolerance, f.masses)
  double symmetry_tolerance = kSymmetryTolerance;
  bool qrrho_entropy = false, qrrho_enthalpy = false;  ///< Grimme 2012 entropy, Li/Head-Gordon 2015 energy
  double qrrho_freq0 = 100.0, qrrho_bav = 1e-44; ///< cm^-1; kg m^2 (0: the molecule's mean moment)
};
struct Thermo {
  double temperature, pressure; int symmetry_number; bool symmetry_detected;
  bool qrrho_entropy, qrrho_enthalpy; double qrrho_freq0, qrrho_bav;
  std::array<double, 3> rotational_constants;   ///< GHz
  double energy, zpe, e_trans, e_rot, e_vib;     ///< hartree (e_vib includes the ZPE)
  double s_elec, s_trans, s_rot, s_vib, cv;      ///< hartree/K
  double u, h, s, g;                             ///< E0 + thermal energy, + k_B T, entropy, h - T s
};
Thermo thermo(const Molecule& m, const Frequencies& f, double energy, const ThermoOptions& o);
Thermo thermo(const Molecule& m, const Frequencies& f, double energy, double T = 298.15, double p = 101325.0,
              int symmetry_number = 0);         // 0: detected (the default since 2026-12-19; 1 before)
```

`OptOptions::hessian` (dusk/opt.hpp): an initial Cartesian Hessian for `optimize`, e.g. `HessianResult::hessian`.

The brief's `hessian_fd(const Input&, const Options&, double step)` became `hessian_fd(const Input&, const HessianOptions&)`
(the Options are part of the Input, the step is HessianOptions::step), the shape of `optimize(const Input&, const OptOptions&)`.

## Method

**Hessian.** H_ij = (g_j(x + h e_i) - g_j(x - h e_i)) / 2h for every Cartesian coordinate i: 6N gradients after the
reference one, then H = (H + H^T) / 2; `asymmetry` is the largest |H_ij - H_ji| / 2 before, a lower bound of the
numerical error. With the SCF overloads every geometry is a new `SCF` object (from the factory, so the basis, the ECP,
the auxiliary basis and the DFT grid move with the atoms), its `run()` started from the reference orbitals made
orthonormal in the displaced overlap, C (C^T S C)^-1/2 (`opt::reorthonormalise`, shared with the optimiser). The reference
is always run first, so a method without a gradient (ROHF, COSX with the overlap fit, a J/K callback) throws before any displacement.
COSX without the fit is differenced like any other gradient (since 2026-12-19; its grid moves with the atoms and the
gradient carries the grid response): docs/cosx.md "Frequencies" has the step study and the comparison with exact K; use
`cosx_grid_level = 2` or higher. COSX frequencies are slower than exact-K differences (alanine 4x) and than the analytic
Hessian (30x): prefer the analytic Hessian without COSX; COSX only where exact K and RI-K are not an option.
The displacements run one after the other; each SCF uses `Options::threads`. Running displacements in parallel was not
done: one SCF already uses all threads for molecules where the Hessian costs anything, and the SCF objects' thread
safety against each other (MKL/OpenMP nesting, the integral caches) is not established.

**Frequencies** (as `pyscf.hessian.thermo.harmonic_analysis`). Masses: standard atomic weights (isotope averages, pyscf's
`data.elements.MASSES`), or given. The Hessian is mass-weighted, M^-1/2 H M^-1/2; the three translations and the
rotations about the principal axes of inertia (mass-weighted, orthonormalised) are projected out by diagonalising in the
complement; a principal moment below 1.8e-5 amu bohr^2 (a rotational constant above 1e8 GHz, pyscf's test) has no
rotation: linear molecules keep 3N - 5 modes, atoms none. Frequencies are sqrt(eigenvalue) converted to cm^-1,
negative for a negative eigenvalue; the modes are the eigenvectors times M^-1/2, normalised, and the reduced mass is
1 / |M^-1/2 v|^2 for a normalised eigenvector v (pyscf's definition).

**Thermochemistry** (as `pyscf.hessian.thermo.thermo`, ideal gas, RRHO): electronic entropy R ln(2S+1);
translations from the Sackur-Tetrode partition function at (T, p); rotations of a classical rigid rotor with the given
symmetry number (linear: q = kT / (sigma h B)); vibrations: the harmonic oscillator of every real frequency, ZPE = sum
h nu / 2 included in e_vib; imaginary frequencies are left out. u = E0 + e_trans + e_rot + e_vib, h = u + kT,
g = h - T s. Constants CODATA 2018 (pyscf uses 2014: its k_B is 3.5e-7 smaller, so S differs by ~3e-11 Eh/K and
T S at 500 K by ~1.5e-8 Eh). Not implemented: hindered rotors, isotopologues by name (give the masses), the point-group
label (only the rotational symmetry number is determined).

**Rotational symmetry number** (`rotational_symmetry_number`, used by `thermo` unless a symmetry number is given; pyscf's
`rotational_symmetry_number` from its `detect_symm`): sigma is the number of proper rotations, the identity included,
that map the molecule onto itself, exchanging only atoms of the same element and mass (the order of the point group's
rotational subgroup: C_n, C_nv, C_nh n; D_n, D_nd, D_nh 2n; S_2n n; T, T_d 12; O_h 24; I_h 60). With the centre of mass
at the origin: an atom gives 1; a linear molecule (every atom within the tolerance of the axis of the smallest moment)
2 with an inversion centre, else 1. Otherwise two atoms a and b fix every rotation: a far from the centre (|r_a| >=
|r|max / 2) and b far from the line of a, each with the fewest candidate images (same element and mass, same distance
from the centre within 2 tol). For each candidate pair (a', b') the rotation taking the frame of (a, b) to that of
(a', b') maps every atom to its nearest atom of the same kind (one-to-one, within a bound that allows for the noise of
a and b); that permutation is refitted by the best rotation over all atoms (Horn's unit-quaternion fit, mass-weighted)
and counts when every atom then lies within the tolerance of its image. Distinct permutations are distinct rotations.
Default tolerance 1e-2 bohr (`kSymmetryTolerance`): above the noise of xyz files with 4-5 decimals and of the last
step of a default dusk::optimize run (<= 3.4e-3 bohr per atom; the five geomeTRIC minima of the Hessian references and
the dusk_cli opt+freq water minimum are detected right), below a real distortion (a bond 0.05 bohr longer: sigma 1). pyscf's detect_symm (tolerance 1e-5) already loses the symmetry
of 14 of the 15 test molecules displaced by 1e-5 bohr (all but H2); DUSK keeps it with another 1e-3 bohr of noise.
Cost: (candidate images of a) x (of b) x N^2 distance checks; the 15 molecules three times each are a negligible part
of the hessian suite's 0.4 s.

**Quasi-RRHO** (`ThermoOptions::qrrho_entropy`, `qrrho_enthalpy`; pyscf 2.15's `thermo(qrrho=..., qrrho_enthalpy=...,
qrrho_freq0=..., qrrho_bav=...)`, formula by formula). Per real mode nu (cm^-1) the weight w = 1 / (1 + (nu0 / nu)^4),
nu0 = `qrrho_freq0` = 100 cm^-1, alpha = 4 (Grimme 2012, eq. 6). Entropy (Grimme, Chem. Eur. J. 18, 9955 (2012), eqs.
2-5): S = w S_HO + (1 - w) S_FR, S_FR = R (1/2 + ln sqrt(8 pi^3 mu' k T / h^2)), mu' = mu B_av / (mu + B_av), mu = h /
(8 pi^2 c nu), B_av = `qrrho_bav` = 1e-44 kg m^2 (0: one third of the trace of the molecule's inertia tensor, pyscf's
'molecule', as xtb). Energy (Li, Gomes, Head-Gordon, J. Phys. Chem. C 119, 1840 (2015)): E = w E_HO + (1 - w) RT / 2
with E_HO = h nu (1/2 + 1 / (e^x - 1)), ZPE included. `zpe` and `cv` stay harmonic. Both off by default (pyscf's
default; ORCA uses the quasi-RRHO entropy by default, so compare G with ORCA with `qrrho_entropy`).

## Step size

max |H - H_pyscf| (hartree/bohr^2) and max |nu - nu_pyscf| (cm^-1) at pyscf's minimum against the step, def2-SVP, PBE on
DUSK grid 5 (pyscf's RKS Hessian has no grid response; DUSK's differences have it). "tight" is `Convergence::tight()`,
"very tight" the same with commutator 1e-9, orbital gradient 1e-8, density 1e-10 / 1e-9 (the tests' and `dusk_cli
task=freq`'s default). Test "slow-hessian: step study, water HF and PBE/def2-SVP, two SCF convergences".

| step (bohr) | HF tight | HF very tight | PBE tight | PBE very tight |
|---|---|---|---|---|
| 2e-2 | 1.6e-4 / 1.10 | 1.6e-4 / 1.10 | 1.0e-4 / 0.96 | 1.0e-4 / 0.96 |
| 1e-2 | 4.0e-5 / 0.27 | 4.0e-5 / 0.27 | 2.5e-5 / 0.24 | 2.5e-5 / 0.24 |
| 5e-3 | 1.0e-5 / 0.069 | 1.0e-5 / 0.069 | 6.6e-6 / 0.061 | 6.4e-6 / 0.061 |
| 2.5e-3 | 7.4e-6 / 0.043 | 2.5e-6 / 0.017 | 2.2e-6 / 0.014 | 1.7e-6 / 0.016 |
| **1e-3** | 4.3e-6 / 0.023 | 4.0e-7 / 0.0030 | 3.7e-6 / 0.0024 | 5.4e-7 / 0.0032 |
| 5e-4 | 6.2e-6 / 0.021 | 1.3e-7 / 0.0008 | 2.5e-5 / 0.0026 | 5.8e-7 / 0.0016 |
| 2e-4 | 2.4e-5 / 0.038 | 8.2e-7 / 0.0007 | 7.4e-5 / 0.36 | 5.9e-7 / 0.0014 |

Above 2.5e-3 the step^2 truncation error dominates (4x per doubling; CO2's stiff C=O stretch: 1.2e-4 at 5e-3, where
pyscf's own differences at 1e-3 reach 4.6e-6); below 1e-3 the SCF noise of the gradients, divided by 2h. 1e-3 bohr is
the default: the best step with "tight", within 1e-5 with either convergence. pyscf's own central differences at 1e-3
(water HF) are 4.8e-7 from its analytic Hessian.

## Against pyscf

DUSK's differences (default step 1e-3 bohr, very tight SCF convergence) at the pyscf + geomeTRIC minimum against
pyscf 2.15.1's analytic Hessian, `harmonic_analysis` and `thermo` (298.15 K / 101325 Pa and 500 K / 2e5 Pa, symmetry
numbers 2, 3, 2), def2-SVP from DUSK's .gbs files, PBE on DUSK's grid 5 (`tools/gen_hessian_refs.py`,
`tests/ref/hessian_pyscf.inc`). Brief: Hessian <= 1e-5, frequencies <= 0.5 cm^-1, ZPE and G <= 1e-6 Eh.

| molecule, method | max abs dH (Eh/bohr^2) | max abs dnu (cm^-1) | dZPE (Eh) | dG 298 K / 500 K (Eh) |
|---|---|---|---|---|
| water HF | 4.0e-7 | 0.0030 | -1.9e-9 | -9.0e-9 / -1.5e-8 |
| NH3 HF (slow) | 5.2e-7 | 0.0017 | 2.2e-9 | -5.0e-9 / -1.1e-8 |
| CO2 HF, linear (slow) | 4.8e-6 | 0.0027 | 1.1e-8 | 2.9e-9 / -2.6e-9 |
| water PBE, grid 5 (slow) | 5.4e-7 | 0.0032 | -3.3e-9 | -1.0e-8 / -1.6e-8 |
| NH3 PBE, grid 5 (slow) | 5.3e-7 | 0.0013 | 6.7e-10 | -6.4e-9 / -1.2e-8 |

The same pyscf Hessians put into `frequencies` and `thermo` (the analysis alone): frequencies within 4.3e-6 cm^-1,
ZPE 4e-12 Eh, U and H 3e-9 Eh, S 3.4e-11 Eh/K and G 1.4e-8 Eh (the k_B of CODATA 2014 vs 2018, above). The rest of dG
above is that constant; the Hessian's own share is below 1e-8 Eh.

## Tests

- "hessian: frequencies and thermochemistry of pyscf's Hessians against pyscf.hessian.thermo": all five reference
  Hessians (water, NH3, CO2 HF; water, NH3 PBE), linear CO2 (5 external modes), an argon atom (3, Sackur-Tetrode
  entropy), an imaginary mode left out of the ZPE, input checks.
- "hessian: finite differences of a model energy, and the input checks": Morse tetramer against Richardson
  extrapolation, `on_evaluation`, exceptions.
- "hessian: water HF/def2-SVP finite-difference Hessian and frequencies against pyscf" (the table's first row; plus
  translational invariance of the rows and the asymmetry).
- "hessian: methods without gradients throw at the reference geometry" (COSX with its default overlap fit; no displacement
  evaluated). COSX without the fit: test_cosx_gradient "cosx: finite-difference frequencies (fit off) agree with exact
  exchange within the COSX error", "slow-cosx: finite-difference frequencies, water B3LYP and CH3 UHF ...". X2C: test_x2c
  "slow-x2c: finite-difference Hessian at pyscf's minimum (HBr HF/def2-SVP); the analytic Hessian is refused".
- "slow-hessian: NH3 HF, CO2 HF (linear), water and NH3 PBE (grid 5) against pyscf" (the other rows).
- "slow-hessian: step study, water HF and PBE/def2-SVP, two SCF convergences" (the step table).
- "hessian: rotational symmetry numbers against pyscf (15 molecules, perturbed)": H2O 2, NH3 3, CH4 12, C6H6 12, CO2 2,
  HCN 1, staggered C2H6 6, SF6 24, H2 2, CH3Cl 3, allene 4, chair C6H12 6, BF3 6, adamantane 12, ethanol 1, randomly
  turned and displaced by 1e-5 bohr (`tools/gen_thermo_refs.py`, `tests/ref/thermo_pyscf.inc`; pyscf's sigma of the
  undisplaced geometry), the same with another 1e-3 bohr of noise, tolerance 1e-7 (only the identity), atoms reordered,
  HDO masses (1), a 0.05 bohr distortion (1), the five geomeTRIC minima of the Hessian references (thermo detects 2, 3,
  2, 2, 3).
- "hessian: quasi-RRHO thermochemistry against pyscf.hessian.thermo (Grimme entropy, Head-Gordon energy)": ethanol
  with 21 fixed frequencies (one imaginary, low modes from 12 cm^-1), six option sets (RRHO, entropy, energy, both,
  both with B_av of the molecule, both with nu0 50 cm^-1 and B_av 2e-44) at 298.15 K / 1 atm and 150 K / 2 bar:
  S_vib <= 5e-11 Eh/K, E_vib and H <= 5e-9 Eh, S <= 1e-10 Eh/K, G <= 5e-8 Eh (pyscf's CODATA 2014 constants: S_vib
  differs by 5e-7 relative). The generator checks pyscf against its own implementation of the papers' formulas
  (CODATA 2018) to 5.5e-7 relative (S) and 3e-8 (E).
- "cli: task=freq and task=opt+freq give dusk::hessian_fd's frequencies and thermochemistry" (with `freq_symmetry=auto`
  and the `freq_qrrho*` keys; "capi: dusk_optimize and dusk_frequencies equal the C++ results" the C fields).
- "opt: an initial Hessian from dusk::hessian_fd (internal and Cartesian coordinates)": `OptOptions::hessian`, the
  exact Hessian of the start instead of the Lindh model, same minimum (water converges in 5 evaluations either way).

Fast part of the `hessian` suite: 0.4 s (config A, 16 threads).
