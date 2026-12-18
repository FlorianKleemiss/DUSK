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
    };

Both are part of the model key (changing them rebuilds the J/K builders). The C API (`dusk_options.jk`) does not take
COSX (value 4 is refused like any value out of range); `dusk_cli` key `jk=cosx`, `cosx_grid_level=`, `cosx_overlap_fit=`.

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
    };
    // The grid of Options::cosx_grid_level (dft::make_grid) and the J builder described above (none for omega != 0).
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

## Cost and memory

Per build and density: AO values on the grid (X, recomputed each build), F = W X P D and K~ = X^T G as dgemms
(2 npts nbf^2 each), and the contraction G = A F (bite, screened by |A| |F| against `integral_threshold`, about
npts x significant pairs). Points go in batches of at most `memory_mb / 8 / (3 nbf 8 bytes)` (X, F, G). The plan's pair
data are capped at `memory_mb / 4` (bite rebuilds the rest per call, results identical).

Measured (user guide section 5): currently SLOWER than RI-JK at def2-SVP / sucrose size: sucrose def2-SVP HF, 16 threads,
RI-J + COSX 93.9 s, RI-JK 10.3 s, integral-direct 91.3 s; 94 % of the COSX time is inside bite's
`contract_point_potential`. Use it where RI-K or four-index K are not an option, not for speed.

## Tests

"cosx: HF and B3LYP energies against pyscf sgx on its grid ...", "cosx: builder is linear ...", "cosx: range-separated
exchange ...", "cosx: response products are self-adjoint; TDDFT ..." (fast, `ctest -R cosx`); "slow-cosx: error against
exact K shrinks with the grid ...", "slow-cosx: TDDFT ... B3LYP" (`ctest -L slow`). tests/test_cosx.cpp; references by tools/gen_cosx_refs.py.
