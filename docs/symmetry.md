# Point-group and site symmetry in the SCF

Status: **in development** on branch `symmetry-scf`. Nothing here is in `main` yet. The table under "Stages" says what works.

Molecules on special positions of a crystal have a site symmetry that is known exactly from the space group. This work
lets the SCF use it: the density obeys the symmetry exactly, and only the symmetry-unique part of the integrals and of the
grids is computed. Every finite point group is allowed, with axes in any orientation. Without symmetry DUSK behaves as before.

## Stages

| Stage | Content | State |
|---|---|---|
| 0 | Operations, atom and shell maps, rotation matrices, detection | done (branch) |
| 1 | Symmetrised Fock matrix, invariant density | done (branch) |
| 2 | XC, VV10 and COSX on the grids of the unique atoms | done (branch); J and exact K are still built in full |
| 3 | RI-J and RI-K with unique auxiliary shells | planned |
| 4 | Second-order SCF on the reduced builders | planned |
| 5 | Direct and stored exact J/K with unique shell quartets (needs BITE) | planned |

Not planned here: periodic boundary conditions, irrep labels, occupations per irrep, and savings in gradients, Hessians,
TDDFT and the correlated methods. Those keep using the full builders and grids.

## Using it

```cpp
#include "dusk/symmetry.hpp"

dusk::Molecule mol = dusk::read_xyz("nh3.xyz");
auto ops = dusk::detect_symmetry(mol);                 // or the site symmetry from the space group
dusk::symmetrise(mol, ops);                            // moves the atoms: BEFORE the basis is made
dusk::SCF scf(mol, dusk::load_basis(mol, "def2-svp"));
scf.set_symmetry(ops);
dusk::Result r = scf.run();
if (r.symmetry_broken) { /* a spin density is not invariant: r is the solution without symmetry */ }
int order = r.symmetry_order;                          // operations in use; 1: none
```

The Fock matrices of the SCF are averaged over the group, and `SCF::gradient` of such a run is projected. There is no
input-file, command-line or C interface for it yet. Ignored with `set_jk_builder` and `Options::broken_symmetry`.
A guess further than 1e-6 from invariance is averaged (up to 1e-2; beyond that the symmetry is dropped).

## Conventions

An operation maps a point r to W r + t (bohr, Cartesian axes of the molecule). W is orthogonal, proper or improper.
For a crystal with the cell vectors as columns of A and a fractional operation (R, s): W = A R A^-1, t = A s, with the
lattice shift that maps the molecule onto itself included in s.

The operation acts on a function as (g f)(r) = f(g^-1 r), and on the basis as g chi_m = sum_n chi_n T(g)_nm. T(g) is a
permutation of shells times one block per shell, D_l(W). D_l(W) belongs to real solid harmonics in the order of BITE
(m = -l..l; p is y, z, x) and is orthogonal. An invariant density D and an invariant operator F satisfy

    D = T D T^T        F = T^T F T

T is orthogonal, so for a whole group both statements are the same projection. Cartesian basis sets are not supported:
their blocks are not orthogonal.

## Method

The skeleton method [1-4] with the full group G of order h. Let X be a sum of contributions that the group permutes. Compute
one representative of every orbit, multiplied by the size of the orbit, and average the result:

    X = (1/h) sum_g T(g)^T X_skeleton T(g)

This needs an invariant density **for each spin**. It needs no irreducible representations and no character tables. DUSK
does not block-diagonalise the Fock matrix: diagonalisation is 1-2 % of the time of a sucrose SCF.

**XC.** The orbits are the atoms. Only the atomic grids of the unique atoms are used, with the weights multiplied by the
orbit size; the Becke partition still sees all atoms. This is the group average of the quadrature. The Lebedev rules need
not be invariant under the site symmetry of an atom. The energy differs from that of the full grid, whose atomic grids all
have the same orientation, by an amount of the size of the grid error.

**VV10.** Only the outer sum over points is reduced; the inner sum runs over all points.

**COSX.** As XC, for the numerical overlap (before the fit is solved) and for K.

**RI-J and RI-K.** With the symmetric root of the metric, B^Q = sum_P (mn|P) (V^-1/2)_PQ, the fitted index Q transforms like
the auxiliary shells, because V^-1/2 commutes with the group. The orbits are the auxiliary shells: one shell of every orbit is
kept, its columns multiplied by the square root of the orbit size. The usual formulas then give skeletons of J and K.
**This is wrong with the Cholesky root**, which DUSK uses without symmetry: L^-1 does not commute with the group.

**Exact J and K.** The orbits are the canonical shell quartets (petite list) [1, 2, 4].

The saving is the ratio of all atoms, shells or quartets to the unique ones. It is at most h, and smaller when atoms lie on
symmetry elements: benzene has h = 24, but 12 atoms in 2 orbits, a factor of 6.

## Reduced quadratures (stage 2)

h is the order of the group, U the unique atoms, m_A the size of the orbit of A. For an invariant density the group average
of the quadrature over all atoms' grids, each rotated by every operation, equals the quadrature over the points of U with
the weights m_A w. The energy and the electron number come out complete; the matrix from these points is a skeleton,
(1/h) sum_g T^T V T of it is the matrix of the averaged quadrature. The Becke partition runs over all atoms, and
`make_grid` drops points by the weight before the factor m_A. The test builds the averaged quadrature explicitly (all
images g r of the points, weight m_A w / h) and evaluates it with the ordinary code.

**XC.** E_xc, the electrons and the skeleton Vxc from the reduced grid.

**VV10.** A reduced outer loop over the plain whole inner grid would not do: energy and potential would not belong
together. With w including m_A,

    E_nl = sum_{i in U} w_i rho_i beta + 1/2 sum_{i,j in U} sum_g (w_i w_j / h) rho_i rho_j Phi(|r_i - g r_j|)

|r_i - g r_j| = |g^-1 r_i - r_j|, so the double sum is symmetric in i and j, and the potential, dE/dw and the derivative
with respect to the unique points keep their form with the inner sum over all images (rho and |grad rho| of an image are
those of its point). The gradient follows from the latter and the projection. The pair cost is h / r^2 of the whole grid's,
r = points of the whole grid / points of U; where r^2 <= h (NH3, CH4, CH3I, SF6) VV10 keeps the whole grid, whose matrix is
averaged with the rest.

**COSX.** Both grids (fine and coarse) of the unique atoms. The grid overlap S_n is averaged over the group before the
overlap fit is solved and its conditioning checked; K~ is a skeleton. J stays in full.

**What uses which.** A Fock build takes the reduced XC and COSX objects when every spin density is invariant to 1e-6, a
response product when in addition `symmetric_response` is on and every dD is invariant to 1e-6 of its largest element (the
second-order steps and the first step's length). Everything else takes the objects of the whole grid, made on first use:
response products, stability analysis (its line search included), the eigenvalue check after a cold second-order run,
Hessians, TDDFT, properties. `SCF::gradient` of a symmetric run differentiates the reduced quadratures of that run and
projects. Only one XC object holds an AO cache at a time; J builder and point-potential plan are shared.

The energy differs from that of a run without symmetry by a grid error, because the lab grid's atomic grids all have one
orientation while the reduced quadrature stands for grids that follow the symmetry. Error against grid 5 / COSX grid 5 at the
default grids, root mean square (largest) over 16 random orientations of the molecule, in 1e-6 Eh, def2-SVP:

| | PBE, plain | PBE, reduced | HF COSX, plain | HF COSX, reduced |
|---|---|---|---|---|
| NH3 | 0.5 (1.1) | 0.6 (1.2) | 19 (33) | 21 (43) |
| CH4 | 0.4 (0.8) | 0.4 (0.8) | 98 (221) | 124 (247) |
| CH3I | 1.5 (3.0) | 1.5 (3.0) | 28 (58) | 49 (92) |
| benzene | 3.5 (8.7) | 5.1 (10) | 91 (262) | 131 (232) |
| SF6 | 56 (146) | 57 (151) | 789 (1680) | 778 (1390) |

The reduced quadrature samples fewer orientations of the atomic grids, so its error scatters 1.0 to 1.7 times as much; no bias
is visible in the means. On the finest grids the two agree to 1e-6 Eh (tests).

## When the symmetry does not hold

- The SCF never moves atoms. An operation that misses an atom by more than 1e-8 bohr is refused.
- An external term (point charges, field, XCW) that an operation does not leave invariant removes that operation.
- A spin density that is not invariant (partly filled degenerate level, antiferromagnetic state) ends the use of symmetry in
  that run with a warning. DUSK never averages it silently. A symmetry-constrained solution can lie above a broken-symmetry
  one [7]; the stability analysis therefore searches the full space.
- Trial densities of response calculations are in general not invariant. Such code always gets the full builders.

## References

Bibliographic data checked against Crossref. The full texts have not been read yet; the equations above were derived
independently and are checked by the tests.

1. M. Dupuis, H. F. King, Int. J. Quantum Chem. 11, 613 (1977), doi:10.1002/qua.560110408
2. P. D. Dacre, Chem. Phys. Lett. 7, 47 (1970), doi:10.1016/0009-2614(70)80244-5
3. M. Elder, Int. J. Quantum Chem. 7, 75 (1973), doi:10.1002/qua.560070109
4. M. Häser, J. Chem. Phys. 95, 8259 (1991), doi:10.1063/1.461305
5. M. Dupuis, H. F. King, J. Chem. Phys. 68, 3998 (1978), doi:10.1063/1.436313 (gradients)
6. T. Takada, M. Dupuis, H. F. King, J. Chem. Phys. 75, 332 (1981), doi:10.1063/1.441785 (second derivatives)
7. P. Lykos, G. W. Pratt, Rev. Mod. Phys. 35, 496 (1963), doi:10.1103/RevModPhys.35.496
8. P. M. W. Gill, B. G. Johnson, J. A. Pople, Chem. Phys. Lett. 209, 506 (1993), doi:10.1016/0009-2614(93)80125-9 (grid orientation)
9. J. Ivanic, K. Ruedenberg, J. Phys. Chem. 100, 6342 (1996), doi:10.1021/jp953350u, and J. Phys. Chem. A 102, 9099 (1998)
10. S. Carranza, A. M. Köster, Theor. Chem. Acc. 140, 32 (2021), doi:10.1007/s00214-021-02729-w (symmetry-adapted density fitting)
11. R. Orlando et al., J. Chem. Phys. 141, 104108 (2014), doi:10.1063/1.4895113 (symmetry in the periodic code CRYSTAL)
