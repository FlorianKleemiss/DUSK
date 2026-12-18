# Implicit solvent: polarisable continuum models (PCM)

DUSK's continuum solvation reproduces pyscf's `solvent.PCM` (2.15.1): the same cavity, surface discretisation, matrices
and gradient. Code: `src/solvent/pcm.cpp`. Public header: `include/dusk/solvent.hpp`. Options: `Options::solvent`
(`include/dusk/options.hpp`). Tests: `tests/test_pcm.cpp` (ctest entry `pcm`), with references from
`tools/gen_pcm_refs.py`.

## API

```cpp
dusk::Options o;
o.solvent.name = "water";                       // or eps alone: o.solvent.eps = 78.3553
o.solvent.model = dusk::SolventModel::IEFPCM;   // default CPCM
dusk::SCF scf(mol, basis, o);
dusk::Result r = scf.run();                     // r.components["solvent"] = reaction-field energy, part of r.energy
dusk::Matrix g = scf.gradient(r);               // includes the solvent
```

`struct Solvent` (`Options::solvent`):

| field | default | meaning |
| --- | --- | --- |
| `name` | `""` | a solvent of `dusk::solvent_names()`; sets the dielectric constant. Case, spaces, `-`, `,` and `_` are ignored, and the abbreviations dmso, dmf, thf, dcm, mecn, meoh, etoh, ccl4, cs2, chcl3, h2o and a few short names (hexane, dioxane, isopropanol, ...) are known |
| `eps` | `0` | static dielectric constant, > 1 (infinity allowed: a conductor). 0 = from `name`. If both are given, `eps` wins, but the name must still be known |
| `model` | `CPCM` | `CPCM`: f = (eps - 1)/eps. `IEFPCM`: f = (eps - 1)/(eps + 1), with the D matrix. `COSMO`: f = (eps - 1)/(eps + 1/2) |
| `lebedev_points` | `302` | points per atomic sphere: 50, 110, 194, 302, 434 or 1454 (pyscf `lebedev_order` 11, 17, 23, 29, 35, 65) |
| `radii_scale` | `1.2` | factor on the Bondi radii (H 1.1 A; elements up to Z = 103 that pyscf has no radius for: 2.0 A) |
| `probe_radius` | `0` | angstrom, added to every scaled radius (pyscf `r_probe`) |

The solvent is off while `name` is empty and `eps` is 0 (`Solvent::active()`); that is the default, and then nothing
of the SCF changes (no extra term, the same results bit for bit). An unknown name, `eps <= 1` or an unsupported
`lebedev_points` throw `std::invalid_argument` from `SCF::run`.

Further functions (`dusk/solvent.hpp`):

- `double solvent_epsilon(const std::string& name)`, `std::vector<std::string> solvent_names()`: the table (30
  solvents, the values of pyscf's solvent database, i.e. the Minnesota solvent descriptors).
- `double solvent_eps(const Solvent&)`: the dielectric constant a `Solvent` stands for.
- `PCMSurface pcm_surface(const Molecule&, const Solvent&)`: the kept surface points, their atoms, normals and areas.
- `std::shared_ptr<Perturbation> pcm(const SCF& scf, const Solvent& s)`: the same reaction field as a `Perturbation`
  (strength, scans; its energy is then in `components["perturbation"]`). Do not use it together with `Options::solvent`.

Result: `Result::components["solvent"]` (only present with a solvent) is E_pcm = 1/2 q.V at the final density; the
Fock matrices carry its derivative. It is not one of the user's perturbations: `SCF::perturbation_count()` and
`IterationInfo::perturbation_energies` do not include it.

`dusk_cli` keys: `solvent_name`, `solvent_eps`, `solvent_model` (`cpcm`, `iefpcm`, `cosmo`), `solvent_points`,
`solvent_radii_scale`, `solvent_probe_radius` (docs/user-guide.md, "Command-line driver").

## Model

Surface (SWIG, Lange and Herbert, J. Chem. Phys. 133, 244111 (2010), as in pyscf): every atom a carries a sphere of
radius R_a = radii_scale x Bondi(Z) + probe, with the Lebedev points s_i = X_a + R_a u_i (normal u_i), weights
w_i = 4 pi w_leb and Gaussian widths zeta_i = XI(n) / (R_a sqrt(w_i)) (XI: pyscf's table per Lebedev rule). Each point
is switched off smoothly inside the other spheres: F_i = prod_{J != a} h((|s_i - X_J| - R_in,J) / R_sw,J), with
h(x) = x^3 (10 - 15 x + 6 x^2) on [0, 1], R_sw = R sqrt(14 / n), R_in = R - alpha R_sw. Points with w_i F_i <= 1e-16 are
dropped; area A_i = w_i R_a^2 F_i.

Matrices: S_ij = erf(zeta_ij r_ij) / r_ij (zeta_ij = zeta_i zeta_j / sqrt(zeta_i^2 + zeta_j^2)), S_ii = zeta_i sqrt(2/pi) / F_i;
D_ij = -n_j.(s_i - s_j) d/dr[erf(zeta_ij r)/r] / r, D_ii = -zeta_i sqrt(2/pi) / (2 R_i). C-PCM and COSMO: K = S,
R = -f I. IEF-PCM: K = S - f/(2 pi) D A S, R = -f (I - D A / (2 pi)).

Energy: V_i = potential of nuclei (effective charges, `SCF::set_ecp`) and electrons at point i, both smeared with the
unit Gaussian of exponent zeta_i^2; q = K^-1 R V, q_sym = (K^-1 R + R^T K^-T) V / 2, E = 1/2 q_sym.V. Fock matrix
F_mn = -sum_i q_sym,i (mn|g_i). E is quadratic in the density: `response()` returns the exact second derivative, so
the second-order solver and the stability check see the solvent, and `response_products` adds it to its J products
(the response to the total density change; none for triplets), so `tddft` (TDA, RPA, relaxed densities) and `z_vector`
use equilibrium solvation: the reaction field follows the transition density, as pyscf's `equilibrium_solvation=True`
(pyscf's TDDFT default is non-equilibrium, see "Not covered").

Integrals: (mn|g_i) are three-centre Coulomb integrals with an auxiliary basis of s Gaussians at the surface points
(BITE `contract_3c_density`, `contract_3c_coefficients`; nothing is stored). Per SCF iteration: one contraction each
way plus O(n_points^2); at construction K^-1 (O(n_points^3), dense; 1000 points: well under a second).

Gradient (`nuclear_gradient`, pyscf's grad_nuc + grad_qv + grad_solver): q_sym.dV (BITE `coulomb_3c_gradient` for the
electrons, the points moving rigidly with their atoms) + 1/2 y^T dR V - 1/2 y^T dK q with y = K^-T V; the derivatives of
S, D and A include those of the switching functions. The Pulay and orbital-response parts need nothing extra: the Fock
matrix of the run carries the solvent.

## Accuracy (tests/test_pcm.cpp against pyscf 2.15.1, def2-SVP)

- HF: water (C-PCM, IEF-PCM, COSMO in chloroform, C-PCM with 194 points), formaldehyde (C-PCM in acetonitrile,
  IEF-PCM), acetate (C-PCM, IEF-PCM), UHF water cation (C-PCM): total energies and reaction-field energies within
  1.0e-10 Eh; the surface point counts are equal (369 to 1067 points).
- PBE (water C-PCM, acetate IEF-PCM, UPBE water cation): the two programs' DFT grids differ, so the solvation shift
  E - E_vacuum and the reaction-field energy are compared: within 3.6e-8 Eh.
- Gradients: within 1.7e-9 Eh/bohr of pyscf (seven HF cases), within 2.4e-9 Eh/bohr of central differences of DUSK's
  energy (HF, UHF, PBE with the grid response).
- Response: the products equal the change of the Fock matrix to 2e-16; the second-order solver reaches the DIIS energy.
- Excitation energies (HF water: C-PCM TDA singlets and triplets, IEF-PCM RPA; UHF water cation C-PCM TDA): within
  1.5e-9 Eh of pyscf's TDA / TDHF with `equilibrium_solvation=True` (`tools/gen_pcm_td_refs.py`; without the solvent's
  response the states lie up to 7e-3 Eh higher).

## Not covered

Non-electrostatic terms (cavitation, dispersion-repulsion: SMD's CDS), non-equilibrium solvation of excited states
(TDDFT uses the equilibrium response), SS(V)PE and ISWIG, other radii tables, the C API, ROHF/ROKS gradients (as without
solvent), post-SCF methods beyond the solvated reference orbitals (MP2/CC on a PCM reference do not relax the reaction
field; `ci` refuses a solvated reference, whose CI Hamiltonian would lack the reaction field). Point charges and
fields of `SCF::add_perturbation` act on the molecule only: the continuum does not see them (as in pyscf). Elements
beyond Z = 103 have no radius: `SCF::run` throws. occ input files keep refusing `scf.solvent_name`: occ's solvation (SMD) is a different model.
