# Semi-numerical exchange (COSX / sgX)

Status: energy (HF, global and range-separated hybrids, RHF/UHF) since 2026-12-18. No analytic gradient yet:
`SCF::gradient` throws for `jk = COSX`.

## What it computes

K of a symmetric density D with one AO-pair distribution on a grid and the other analytic:

    K~_{uv} = sum_g X_gu sum_t A_g[v][t] F_gt,   F = W X P D,   K = (K~ + K~^T) / 2

X_gu = chi_u(r_g) on grid points r_g with weights w_g (W = diag w), A_g[v][t] = (v t | 1/|r - r_g|) (the operator of
`omega` as everywhere in bite: 0 = 1/r, > 0 erf, < 0 erfc), contracted by `bite::contract_point_potential` with a
`bite::PointPotentialPlan` built once per builder. P is the overlap fit (Izsak and Neese 2011, ORCA's and pyscf's
default): P = S_n^-1 S with S_n = X^T W X the overlap on the grid; P = 1 without it. This is pyscf's
`sgx_jk.get_jk_favorj` (non-P-junction path, `optk = False`) term for term, so with pyscf's grid the two agree to the
integral screening.

A non-symmetric density (`JKBuilder::build_nonsymmetric`, response and TDDFT) gets K[D] = (K~[D] + K~[D^T]^T) / 2,
which reduces to the symmetric formula for D = D^T and keeps K[D]^T = K[D^T] as the exact exchange does.

Response products (the Hessian-vector products of `FockModel::response` and `response_products`: second-order SCF,
stability, TDDFT, Z-vector) use K without the overlap fit (P = 1) through `JKBuilder::set_response_mode`. The fitted K is
not self-adjoint as a map of D: sum D1 . K[D2] - sum D2 . K[D1] is about 5e-4 of the value (water, pyscf's grid), the size
of the COSX error, while P = 1 is exactly self-adjoint (X W X on both sides). With the fitted K the TDDFT Davidson, which
assumes symmetric A and A +- B, did not converge in 100 iterations (water def2-SVP, HF and B3LYP, TDA and RPA); with P = 1
it takes as many iterations as with exact K. Fock builds and the exact step change of the line search keep the fit.

J is not semi-numerical: RI-J when an auxiliary basis was set (`SCF::set_aux_basis`), else the four-index J that
`JKMethod::Auto` would pick without one (Stored if it fits `memory_mb`, else Direct; spill as there). The builder of the
short-range K of a range-separated hybrid (omega != 0) has no J builder (FockModel asks it for K only).
Shortcut: RI-J is DUSK's RIBuilder asked for J only, so it still sets up the three-index tensor B that RI-K would use
(memory and set-up time of RI-JK; a J-only fit would need only (mn|P) contractions).

## API

`include/dusk/options.hpp`:

    enum class JKMethod { Direct, Stored, RI, Auto, COSX };   // COSX appended: the values of the others stay
    struct Options {
      ...
      int cosx_grid_level = 1;        // grid of the K build: DUSK's DFT grid of this level (1..5), independent of grid_level
      bool cosx_overlap_fit = true;   // P = S_n^-1 S (see above); false: P = 1
      bool cosx_grid_schedule = true; // SCF iterations on a coarse grid first (see "Grid schedule")
    };

All three are part of the model key (changing them rebuilds the J/K builders). The C API takes `DUSK_JK_COSX`, `cosx_grid_level` and `cosx_overlap_fit`; `cosx_grid_schedule` is C++-only (the C API keeps its
default, on; no `dusk_options` field, to leave the struct layout alone). `dusk_cli` key `jk=cosx`, `cosx_grid_level=`, `cosx_overlap_fit=`,
`cosx_schedule=`.

`src/cosx/cosx.hpp` (internal):

    namespace dusk {
    class CosxBuilder final : public JKBuilder {
     public:
      // points: 3 per point (bohr), weights: one per point. j: the J builder (null: a build asking for J throws).
      CosxBuilder(const bite::Basis& basis, std::vector<double> points, std::vector<double> weights, const Options& opt,
                  double omega, std::unique_ptr<JKBuilder> j);
      void build(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K) override;
      void build_nonsymmetric(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K) override;
      std::size_t npoints() const;
      // the grid schedule: K of build() from the coarse builder while set_low_precision(true) holds
      void set_coarse(std::unique_ptr<CosxBuilder> coarse);
      bool set_low_precision(bool on) override;
      void set_k_threshold(double t);    // screening of the contraction (default Options::integral_threshold)
      bool fitted() const;               // overlap fit in use
      const double* fit_eigen() const;   // smallest, largest eigenvalue of the grid overlap relative to S
    };
    // The grid of Options::cosx_grid_level (dft::make_grid, points pruned), K screening 10 x integral_threshold, the J
    // builder described above (none for omega != 0) and, with cosx_grid_schedule and omega == 0, the coarse builder.
    std::unique_ptr<JKBuilder> make_cosx(const Molecule& mol, const bite::Basis& basis, const bite::Basis* aux,
                                         const Options& opt, double omega);
    }

`make_jk` (src/integrals/jk.hpp) gets a last parameter `const Molecule* mol = nullptr`; `JKMethod::COSX` with a
molecule goes to `make_cosx`. Callers without a molecule (the exact builders of SAD, MP2 response, which ask for
exact integrals) get the four-index builder `Auto` would give without an auxiliary basis. `FockModel` passes the
molecule, so the SCF, its second-order steps, stability analysis and the response/TDDFT products all use COSX K.

Refusals: `SCF::set_jk_builder` with `jk = COSX` (std::invalid_argument at run(), as for RI: the host's builder
would replace COSX); `SCF::gradient` with `jk = COSX` (std::invalid_argument, "... has no gradient yet"); the correlated
methods that refuse an RI reference (mp2, cc, df_correlation, local_correlation) refuse a COSX reference the same way
(their exact integrals do not match a COSX Fock operator).

## Grid schedule (2026-12-19)

Gradients: `SCF::gradient` throws for COSX, so no gradient ever sees the coarse grid. An overlap fit that the final grid cannot carry
(ill-conditioned or singular grid overlap) is dropped with a printed warning; the coarse grid then drops the schedule or the fit likewise.

ORCA's idea: the early SCF iterations do not need the final grid. With `cosx_grid_schedule` (default on) and a cold
start (no start orbitals), the SCF takes K from a coarse grid through `JKBuilder::set_low_precision` (the hint the RI
builder uses for single-precision K): the guess Fock matrix, the step length of the first iteration and the DIIS
iterations until the commutator first falls below 1e-4 (or the run leaves DIIS for SOSCF / second order). From then on
the final grid, for good. A coarse iteration is never the converged one (as a single-precision one), so **the
converged energy is that of the final grid alone** (to the SCF convergence: water def2-SVP tight 3e-11 Eh, TDA roots
6e-9 Eh; alanine 8e-10, sucrose 2e-10 Eh at the default criteria). At the switch the search for the lowest energy
(the energy-rise checks of the DIIS ladder) restarts, the periodic full rebuilds count from it, and the coarse Fock
matrices leave the DIIS subspace if the first final-grid iteration did not lower the commutator by a fifth (water
aug-cc-pVTZ: kept, they held it at 3e-4 for three iterations; alanine def2-SVP: dropped, one iteration more).

Coarse grid: level `cosx_grid_level - 1`; at level 1 level 1's angular rules and pruning with 20 radial points per atom
(level 1: 30 H-He, 40 Li-Ne), 57 % of the points; K screening 1000 x `integral_threshold` there. Its own overlap fit;
shares the point-potential plan. If its fit fails the conditioning check, no schedule (verbosity 1 says so).

Why 1e-4: the first final-grid iteration starts at a commutator of 4e-5 (sucrose, alanine def2-SVP) to 3e-4 (water
aug-cc-pVTZ) whatever came before; the coarse iterations below that buy nothing. The final grid then needs 4-5
iterations, so the schedule costs about one iteration more than a run on the final grid alone (sucrose 11 instead of
10, alanine 12 instead of 11, water aug-cc-pVTZ 11 instead of 8). Not covered: warm starts (`SCF::set_guess`,
geometry steps) start on the final grid; the short-range K of a range-separated hybrid (omega != 0) stays on the final
grid (only the full-range builder has a coarse one).

Point pruning and K screening (`make_cosx`): grid points with |w_g| max_u chi_u(r_g)^2 below 100 x
`integral_threshold` are dropped (sucrose level 1: 8 %, energy 6e-10 Eh), and the contraction screens at 10 x
`integral_threshold` (sucrose: 9e-9 Eh, 11 % less time). Both are level 1's values: a grid of level L divides them by
its size relative to level 1 (2.5, 5, 10, 100 for levels 2-5; water 2.6, 4.9, 10.3, 98), because their error is a
sum over the points. Unscaled, water def2-SVP HF at level 5 was 3.9e-9 Eh off instead of 1.0e-10 (test "slow-cosx:
error against exact K shrinks with the grid ..."); scaled -9.9e-11, levels 1-4 within 7e-11 of the unpruned,
unscreened energy. `CosxBuilder` itself keeps `integral_threshold` (the pyscf comparison builds it directly).

Overlap fit conditioning: P = S_n^-1 S amplifies a density component by up to 1 / lambda_min, lambda the eigenvalues
of Y^T S_n Y with Y^T S Y = 1 (1 for an exact quadrature). The constructor throws std::runtime_error below 1e-2 (before:
only an exactly zero LU pivot, so a grid with fewer points than functions passed with a meaningless P). Measured
lambda_min: 0.99 water and alanine def2-SVP level 1, 0.98 water aug-cc-pVTZ level 1, 0.89 its coarse grid.

## Cost and memory

Per build and density: AO values on the grid (X, recomputed each build), F = W X P D and K~ = X^T G as dgemms
(2 npts nbf^2 each), and the contraction G = A F (bite, screened by |A| |F| against 10 x `integral_threshold` / grid size relative to level 1, about
npts x significant pairs). Points go in batches of at most `memory_mb / 8 / (3 nbf 8 bytes)` (X, F, G). The plan's pair
data are capped at `memory_mb / 4` (bite rebuilds the rest per call, results identical).

Measured before the grid schedule (user guide section 5): SLOWER than RI-JK at def2-SVP / sucrose size: sucrose
def2-SVP HF, 16 threads, RI-J + COSX 93.9 s, RI-JK 10.3 s, integral-direct 91.3 s; 94 % of the COSX time is inside
bite's `contract_point_potential`. Use it where RI-K or four-index K are not an option, not for speed.

With the grid schedule, pruning and K screening (2026-12-19, `ab.sh` n = 5, RI-J + COSX HF def2-SVP, 16 threads, shared
node; time new/old, 95 % interval): sucrose 0.601 [0.589, 0.614] (53.6 -> 32.2 s on that node), alanine 0.691
[0.679, 0.704] (2.69 -> 1.86 s), water 0.877 [0.831, 0.927]; largest energy change 2.5e-8 Eh (sucrose). Four-index J,
single runs: sucrose 139 -> 106 s, alanine HF 3.0 -> 2.3 s, B3LYP 4.8 -> 3.4 s. E(COSX) - E(exact K) before / after:
alanine HF 8.567e-5 / 8.567e-5, B3LYP 1.6969e-5 / 1.6971e-5, water HF -1.306e-6 / -1.311e-6, sucrose HF 1.1819e-4 /
1.1822e-4 Eh. The reviewer's estimate (2.5x from the schedule) assumed one final build on the final grid; converging on
it instead takes 4-5 final-grid iterations (see "Grid schedule"), which keeps the energy that of the final grid.

Per build (sucrose def2-SVP HF, level 1, 97837 points, 16 threads, one run traced, 2026-12-19): a full build 7-8 s,
an incremental one (change of the density, max |dD| 1e-2 .. 6e-6) still 7.1 .. 4.1 s, i.e. bite's screening by |F|
leaves a floor of about half a full build; a coarse-grid build 3-4.8 s (1.8-3.3 s at its looser screening).

BITE requests (written here only, bite is not changed by DUSK):
1. Several densities per contraction: `contract_point_potential` with nd F matrices (G_s = A F_s), A evaluated once per
   pair and point block. UHF (2), `build_nonsymmetric` (2 per density) and batched response products now pay for A
   nd times.
2. Block screening: the floor above suggests the per-(pair, point) bound evaluation dominates small-|F| builds; a bound
   per point block (bounding sphere of the block, max |F| over it) could skip a pair for the whole block.

## Tests

"cosx: HF and B3LYP energies against pyscf sgx on its grid ...", "cosx: builder is linear ...", "cosx: range-separated
exchange ...", "cosx: response products are self-adjoint; TDDFT ...", "cosx: grid schedule ends on the final grid ...", "cosx: overlap fit
refuses an ill-conditioned grid overlap ..." (fast, `ctest -R cosx`); "slow-cosx: error against
exact K shrinks with the grid ...", "slow-cosx: TDDFT ... B3LYP" (`ctest -L slow`). tests/test_cosx.cpp; references by tools/gen_cosx_refs.py.
