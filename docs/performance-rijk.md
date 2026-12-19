> Superseded in part: the newest cluster numbers (2026-12-01, DUSK 530aece, BITE 78931c4) are in `docs/performance.md`, section "Newest".

# RI-JK: speed and memory (2026-11-26)

**Status: measured on a LOADED machine.** Every timing below is a same-sitting, interleaved A/B (fresh process per run,
arm order alternating per round) while another session compiled and benchmarked on all cores: the other load during the
runs (whole-machine busy time minus our own process, in % of 32 logical CPUs) is given per table, typically 40-75 %.
Absolute seconds are therefore indicative; the ratios are formed per round (A and B of the same round) and carry a
95 % t-interval on the log ratios. A ratio interval that contains 1 is "no difference". Final absolute numbers are to be
re-measured on an idle machine (commands at the end).

## What changed

| | before | after |
|---|---|---|
| B storage | packed `[pair(mu>=nu)][Q]`, every pair | shell-pair blocks of `b_tensor_pairs` over the significant shell pairs only (pairs whose (mu nu\|P) are all screened are exact zero rows and are skipped) |
| half-transform | per block of Q: unpack B into `[mu][q][nu]` (scattered stores), one big threaded dgemm | per function mu: gather its B rows (contiguous `memcpy` of a Q slice) and the matching rows of W into a per-thread buffer, one sequential dgemm `Z[mu] = W^T B[mu]`; OpenMP over mu, dynamic |
| K = Z Z^T | one threaded dsyrk per sign | dsyrk per slice of columns into per-thread private K, summed once per build |
| densities | eigen-decomposition of D (also full densities), every density separately | occupied orbitals passed in for full builds (`JKBuilder::build_occ`); eigen-decomposition only for difference / response / damped densities; all spins and signs in one pass over B |
| SCF driver, RI | incremental builds from D - D_prev (rank up to 2 nocc) | full build from C_occ every iteration (rank nocc) whenever D = C_occ C_occ^T (not after a damped step); integral-direct builders keep incremental Fock |
| buffers | `Bf`, `Z` value-initialised in every call | Z, gather buffers and private K kept in the builder |
| no room for B | J by the fitter, K exact integral-direct | J by the fitter; K by direct RI (B recomputed per build in shell-pair batches), however many passes (until 2026-12-19: exact K beyond 2 passes without a usable disk) |
| B in float | - | `Options::ri_single_precision` or `DUSK_RI_SINGLE=1` (environment), off |

Flop count of K for rank r: 2 r naux sum_mu k_mu (half-transform, k_mu = kept partners of mu) + r naux nbf^2 (dsyrk). The
dsyrk part is dense: pair sparsity reduces memory and the half-transform, not the K = Z Z^T step.

## Pair sparsity (rigorous Schwarz screening at Options::integral_threshold = 1e-12)

Function pairs mu >= nu kept by `coulomb_3c_significant_pairs` (def2-universal-jkfit):

| molecule | basis | nbf | kept pairs | of | kept |
|---|---|---|---|---|---|
| alanine | def2-SVP | 119 | 7 092 | 7 140 | 99.3 % |
| sucrose | def2-SVP | 432 | 73 150 | 93 528 | 78.2 % |
| sucrose | def2-TZVP | 845 | 270 891 | 357 435 | 75.8 % |
| gly15 | def2-SVP | 1089 | 131 940 | 593 505 | 22.2 % |

Skipping them is exact (the rows are zeros in the packed tensor too). For gly15 (extended chain) B shrinks 4.5x.

## A/B: K per build, before (base = commit a0c3ef9) vs after, 8 threads

`dusk_rijk` (bench\bench_rijk.cpp): K of one density without SCF; "occ": D = C C^T of the occupied core-Hamiltonian
orbitals (before: density path; after: orbital path), "diff": D1 - D0 of two unrelated occupied densities (rank 2 nocc,
indefinite, the incremental case; both density path). Per process the median of 3 repeats after a warm-up repeat; n
processes per arm. Seconds; ratio = after / before.

| case | before median [95 %] | after median [95 %] | ratio [95 %] | n | other load |
|---|---|---|---|---|---|
| alanine SVP occ, K wall | 0.0363 [0.0304, 0.0433] | 0.0046 [0.0041, 0.0059] | 0.136 [0.124, 0.149] | 5 | 64-66 % |
| alanine SVP diff, K wall | 0.0432 [0.0340, 0.0530] | 0.0116 [0.0074, 0.0137] | 0.250 [0.191, 0.301] | 5 | 70-75 % |
| sucrose SVP occ, K wall | 1.71 [1.53, 1.87] | 0.79 [0.66, 0.92] | 0.479 [0.370, 0.576] | 5 | 53-67 % |
| sucrose SVP occ, K CPU s | 12.1 [11.3, 13.4] | 5.69 [5.02, 6.63] | 0.475 [0.400, 0.552] | 5 | 53-67 % |
| sucrose SVP diff, K wall | 2.74 [2.53, 3.11] | 1.52 [1.41, 1.61] | 0.514 [0.471, 0.613] | 5 | 55-60 % |
| sucrose SVP diff, K CPU s | 19.6 [16.9, 23.1] | 11.3 [10.5, 12.3] | 0.560 [0.496, 0.660] | 5 | 55-60 % |
| sucrose TZVP occ, K wall | 4.84 [4.38, 5.61] | 2.73 [1.96, 3.14] | 0.507 [0.382, 0.667] | 5 | 49-53 % |
| sucrose TZVP occ, K CPU s | 36.2 [32.9, 43.1] | 18.9 [14.7, 22.5] | 0.474 [0.384, 0.611] | 5 | 49-53 % |
| sucrose TZVP diff, K wall | 8.03 [6.66, 8.53] | 4.37 [3.22, 5.17] | 0.565 [0.460, 0.650] | 5 | 47-49 % |
| sucrose TZVP occ, B setup wall | 23.4 [19.3, 27.6] | 17.8 [13.1, 20.9] | 0.798 [0.524, 0.987] | 5 | 49-53 % |
| sucrose SVP occ, B setup wall | 5.29 [4.20, 7.19] | 5.53 [3.95, 6.59] | 0.961 [0.757, 1.129] (no difference) | 5 | 53-67 % |
(alanine CPU times are below the 15.6 ms resolution of GetProcessTimes and are not given.)

Per iteration of a real SCF the old driver built K from the difference density (rank 2 nocc), the new one from the
orbitals (rank nocc): sucrose def2-SVP K per iteration before ~2.74 s ("diff", before) vs after ~0.79 s ("occ", after),
about 3.5x, of which the driver change alone is measured in the next table.

gly15 def2-SVP (nbf 1089), 24 threads, n = 5 per arm, one repeat per process after the warm-up, other load 52-57 %:

| gly15 | before | after | ratio [95 %] |
|---|---|---|---|
| K wall per build (occ) | 25.2 [16.7, 40.0] | 9.21 [7.84, 11.97] | 0.436 [0.232, 0.560] |
| K CPU s per build | 347 [319, 412] | 134 [119, 147] | 0.373 [0.300, 0.441] |
| J wall | 1.39 [1.13, 1.58] | 0.34 [0.25, 0.38] | 0.231 [0.191, 0.282] |
| B setup wall | 175 [140, 209] | 53.0 [45.5, 62.5] | 0.317 [0.256, 0.378] |
| peak working set MB | 25 870 | 7 043 | 0.272 |

## A/B: full rebuild from orbitals vs incremental, whole SCF (same new binary, switch only)

`dusk_bench` HF RI-JK, default convergence, 8 threads; `i_ri_k` = inclusive K time of the run, n = 5 each.

| case | orbitals, full | incremental (density difference) | incremental / orbitals [95 %] | iterations | other load |
|---|---|---|---|---|---|
| sucrose SVP, K s per run | 7.72 [7.30, 8.28] | 12.61 [10.34, 15.76] | 1.67 [1.39, 1.98] | 10 / 10 | 41-43 % |
| sucrose SVP, run wall s | 13.62 [13.28, 14.58] | 18.53 [11.66, 30.46] | 1.38 [0.99, 2.11] (no difference) | | |
| alanine SVP, K s per run | 0.090 [0.040, 0.187] | 0.165 [0.135, 0.182] | 1.74 [0.92, 2.45] (no difference) | 11 / 11 | 45-46 % |

Decision: for RI the driver passes the orbitals and FockModel rebuilds in full; same iteration counts, energies equal to
1e-11 (table below).

## Threading (sucrose def2-SVP, orbital path, n = 5 per arm)

| choice | 8 threads: other / chosen [95 %] | 24 threads: other / chosen [95 %] |
|---|---|---|
| half-transform: serial loop over mu, threaded MKL dgemm per mu (instead of OpenMP over mu + sequential MKL) | K wall 1.61 [1.22, 2.45], CPU 1.79 [1.59, 2.24] | K wall 2.60 [2.10, 3.40], CPU 2.06 [1.81, 2.44] |
| K = Z Z^T: one threaded dsyrk per sign (instead of per-thread private K) | K wall 1.03 [0.96, 1.18] (no difference) | K wall 1.21 [1.03, 1.55], CPU 1.14 [1.02, 1.21] |

Chosen: OpenMP over mu (dynamic, one function per chunk: P/E-core asymmetry) with sequential MKL inside
(`mkl_set_num_threads_local(1)` per thread), and per-thread private K (nthreads x ndens x nbf^2 doubles: 1.5 MB per
thread for sucrose, 9.5 MB for gly15). Options::threads sets the team; no global `omp_set_num_threads`. J stays two
threaded dgemv over the stored rows.

## Memory

Peak working set of `dusk_rijk` (process, includes the one-electron matrices and the builder), MB, n = 5, spread < 1 MB:

| case | before | after | after / before |
|---|---|---|---|
| alanine SVP | 136.0 | 78.8 | 0.58 |
| sucrose SVP | 1945 | 1649 | 0.85 |
| sucrose SVP, float B | | 1304 | 0.67 |
| sucrose TZVP | 6306 | 4999 | 0.79 |
| gly15 SVP | 25 870 | 7 043 | 0.27 |

## No room for B (memory_mb small): direct RI-K vs exact K

sucrose def2-SVP, 8 threads, "occ" (rank 91), K per build in s; before = the old fallback (exact integral-direct K):

| memory_mb | passes over B | exact K (before) | direct RI-K (after) | ratio [95 %] | peak MB before / after | other load |
|---|---|---|---|---|---|---|
| 1000 | 2 | 14.3 [11.0, 20.2] | 10.8 [8.7, 12.0] | 0.72 [0.46, 0.98] | 174 / 757 | 68-72 % |
| 400 | 5 | 15.3 [14.4, 16.9] | 24.3 [18.1, 27.4] | 1.42 [1.19, 1.74] | 172 / 475 | 62-67 % |

Decision: direct RI-K when Z fits in at most two passes over the integrals, else the exact K (`RIBuilder::exact_instead`,
marked shortcut: calibrated on this one system). The memory budget is respected (757 MB at memory_mb = 1000); the exact
K needs less memory. J without B in core is the fitter's J-engine in both.

Superseded 2026-12-19 (x3-spill-never, x3b-ri-passes): the exact K changed the method (and the energy, 1.5e-3 Eh for sucrose)
with `memory_mb` and `spill`, so it is gone; K is RI-K however many passes. Cost, sucrose def2-SVP RI HF, 8 threads, `spill =
Never`, whole SCF (10 iterations, one shared-node run each, Slurm 2684650): memory_mb 8000 (in core) 6.3 / 6.4 s, 1000 (2
passes, RI-K in both) 35 / 39 s, 300 (7 passes) 82 s exact K / 122 s RI-K, 100 (46 passes) 92 s exact K / > 1200 s RI-K
(killed at the limit). A one-line note at verbosity 1 names the passes and the `memory_mb` that avoids them; upgrade as
before: Q-blocked B batches, so that one pass always suffices.

## Single-precision B (`DUSK_RI_SINGLE=1`, internal, OFF)

Energy error E(float B) - E(double B), RHF/UKS as stated, def2-SVP, default and tight convergence agree:
water RHF +1.13e-6, alanine RHF -6.43e-7, sucrose RHF -1.82e-7, methyl UHF +5.35e-8, water B3LYP +1.35e-6 Eh. All above
the 1e-8 Eh bar: left off. Speed: K wall float / double 1.04 [0.79, 1.30] (no difference), memory 0.79x (sucrose).

## Results did not move

`bench\energy_ab.py`, 8 threads, E(after) - E(before) in Eh, RI-JK with def2-universal-jkfit, def2-SVP. "after" uses the
orbital path and full rebuilds; "after, no orbitals" the incremental density path of the new kernel.

| case | conv | after - before | after (no orbitals) - before | iterations before / after |
|---|---|---|---|---|
| water RHF | tight | -8.5e-14 | -1.1e-13 | 11 / 11 |
| alanine RHF | tight | -1.3e-12 | -1.8e-12 | 16 / 16 |
| sucrose RHF | tight | -3.1e-11 | -5.4e-11 | 15 / 15 |
| methyl UHF | tight | +9.9e-14 | +3.6e-14 | 12 / 12 |
| water B3LYP | tight | +1.9e-13 | +1.3e-13 | 10 / 10 |
| water RHF | default | -2.8e-14 | -7.1e-14 | 9 / 9 |
| alanine RHF | default | -3.4e-13 | -8.0e-13 | 11 / 11 |
| sucrose RHF | default | -1.5e-11 | -1.2e-11 | 10 / 10 |
| methyl UHF | default | -3.6e-14 | +1.4e-14 | 9 / 9 |
| water B3LYP | default | -8.5e-14 | +1.4e-14 | 8 / 8 |

Re-run with the committed code (threading switches removed, exact-K fallback added), tight: water -4.3e-14, alanine
-2.4e-12, sucrose -8.0e-11, methyl UHF +2.1e-14, water B3LYP -8.5e-14 Eh (the per-thread K is summed in an order that
depends on the dynamic schedule, so the last digits vary from run to run).

max |dE| = 8.0e-11 Eh (sucrose, tight); every change is a reordering of the same sums (skipped pairs are exact zeros), the
bar of 1e-9 Eh holds. The K checksums (sum K.D, sum K.K) of `dusk_rijk` agree before/after to 15 digits.

Tests added in tests\test_jk.cpp: orbital path = density path (3e-15), UHF two spin densities against the brute-force
B B^T contraction (4e-15) and exact K (1.5e-3, fitting error), threads 1 vs 8 (K 9e-15, J 2e-13), batched direct = in
core (2e-15) with memory_mb = 0.01, the exact-K fallback, second order (SecondOrder::On) = DIIS energy (1.6e-13),
damped (density path, incremental) = orbitals (2.2e-10), range-separated direct RI-K = in core (3e-16).

## What bite could add

`b_tensor_pairs` returns all Q of a shell-pair batch, so direct RI with a Z that does not fit must recompute B per block
of orbitals. A Q-range would make one pass always enough:

    // B for a list of shell pairs, only columns Q in [q0, q1): layout as b_tensor_pairs with naux replaced by q1 - q0
    void DensityFitter::b_tensor_pairs(const Basis& orb, std::span<const ShellPair> pairs, std::size_t q0, std::size_t q1,
                                       double* out) const;

(cost: the three-index integrals of the batch once per Q range, or better a cached (mu nu|P) batch times X[:, q0:q1]).
Second, the half-transform from the integral side would remove the gather and the stored B for direct RI:

    // Z[mu][i][Q] += sum_nu C[nu][i] B[mu nu][Q] over the listed shell pairs (both triangles), C: nbf x nvec row-major,
    // Z: nbf x nvec x naux row-major
    void DensityFitter::half_transform_pairs(const Basis& orb, std::span<const ShellPair> pairs, std::size_t nvec,
                                             const double* C, double* Z) const;

## Response K from occupied-orbital factors (2026-12-04, issue #29 second part)

TRAH and stability Hessian products build K of dD = C_occ Y^T + Y C_occ^T (Y = C_vir kappa, rank <= 2 nocc). Before,
`RIBuilder::build` eigen-decomposed dD into 2 nocc signed columns: half-transform of 2 nocc columns plus a dsyrk of rank
2 nocc naux. Now `JKBuilder::build_response` (called from `FockModel::response` when TRAH passes C_occ and Y) uses
K = Z_y Z_o^T + Z_o Z_y^T with Z_o = B C_occ kept in the builder while C_occ is unchanged (refreshed when it changes,
checked by value) and Z_y = B Y: half-transform of nocc columns, one dgemm of the same flops as the old dsyrk, no eigh.
Flops per product, T = half-transform per column, S = dsyrk per column: before 2T + 2S, after T + 2S; with the measured
T ~ 1.85 S that is 0.66x. (The "nbf / (2 nocc)" of the issue is against a full-rank dD, which the density path never
used: it already dropped the zero eigenvalues.) dsyr2k instead of dgemm + transpose in the fold: 1.25x slower in a
single sucrose run (not repeated, no interval; dgemm kept).

`dusk_rijk` modes `resp` (factors) and `respd` (same dD, density path), same binary, sucrose def2-SVP /
def2-universal-jkfit (nbf 432, naux 2143, nocc 91), 8 threads, one process per run, arm order alternating per round,
per process the median of repeats 2-4 (B C_occ computed in repeat 1). Whole-machine busy (including our run) 42-68 %.
Raw runs, summaries and both A/B scripts of this section: `bench/results/2026-12-05_rijk_response_factors/`
(`resp_k.*` this table, `scf.*` the whole-SCF table below; `python -I ab_scf.py --summary scf.csv` re-derives the latter).

| quantity | density path median [95 %] | factors median [95 %] | ratio factors / density [95 %] | n |
|---|---|---|---|---|
| K per product, wall s | 1.69 [1.14, 2.21] | 1.05 [0.78, 1.18] | 0.60 [0.45, 0.79] | 6 |
| K per product, CPU s | 10.6 [7.2, 15.9] | 7.09 [5.31, 8.31] | 0.61 [0.43, 0.86] | 6 |
| first product (B C_occ made), wall s | 1.66 [1.06, 2.27] | 1.73 [1.28, 2.08] | 1.05 [0.62, 1.78] (no difference) | 6 |
| peak working set, MB | 1662 | 2299 | 1.38 | 6 |

Memory: Z_o is nbf nocc naux doubles (0.67 GB here; the peak working set above grows by 0.64 GB), taken only when B +
the Z buffer + Z_o fit `memory_mb`; else the density path. It is kept through the run (TRAH phase, stability analysis,
final Hessian eigenvalue) and freed when `SCF::run` returns (`JKBuilder::release_response`); the test checks through
`estimated_bytes` that the in-core calls took the factored path (B C_occ held) and that the release frees it. Results: K from factors vs density path 2e-16 to 4e-15 relative (methyl UHF, water RHF; test "jk: RI-K
of response densities from factors = density path ..."); the checksums sum K dD of the two modes agree to 4e-15.

Whole SCF, interleaved A/B (A = main 4e296a2 `dusk_bench`, B = this branch), sucrose def2-SVP RI HF, 8 threads,
grid 3, memory_mb 16000, one process per run, arm order alternating per round, n = 5 per arm, 2026-12-05. The machine was
shared with other agents' builds and tests: other load 79-94 % of all CPUs during every run, so wall times scatter by up
to 2x within an arm; CPU seconds of the process are the resolved quantity.

| case | quantity | A median | B median | ratio B/A [95 %] |
|---|---|---|---|---|
| second_order=on (6 it.) | wall_run, s | 235.9 | 166.9 | 0.70 [0.37, 1.33] (not resolved) |
| | i_ri_k, s | 182.2 | 133.8 | 0.64 [0.38, 1.07] (not resolved) |
| | t_ri_k_dgemm (half-transforms), s | 106.8 | 63.0 | 0.56 [0.37, 0.86] |
| | t_ri_k_factor (eigh of dD), s | 3.14 | 0.026 | 0.009 [0.006, 0.015] |
| | process CPU, s | 907 | 688 | 0.75 [0.72, 0.79] |
| default (DIIS, 10 it.) | wall_run, s | 22.8 | 21.9 | 0.81 [0.54, 1.21] (no difference) |
| | process CPU, s | 116.1 | 112.7 | 1.00 [0.96, 1.04] (no difference) |

Energies: default run bit-identical; second order -1.23e-11 Eh (all five runs), the rounding of the other K summation
order. The response K is the only thing that changed; the DIIS run does not use it.

Main RI-K build (not changed): sucrose def2-SVP RI HF, K is 72 % of the SCF run, of it the half-transform 64 % and the
dsyrk 35 % (`t_ri_k_dgemm` 6.47 s, `t_ri_k_dsyrk` 3.50 s, one run). The flop ratio half-transform / dsyrk is
2 sum_mu k_mu / nbf^2 = 1.56 (78 % of the pairs kept); measured 1.85 in that run and 1.50 in `dusk_rijk occ` (8 threads,
repeats 2-4: half-transform 0.63 s = 57 GFLOP at 90 GFLOP/s, dsyrk 0.42 s = 36.5 GFLOP at 87 GFLOP/s), so the gather
of B rows and the transposed W operand cost at most ~15 % of the half-transform, ~10 % of K; the half-transform runs at
the rate of MKL's own large dsyrk. dsyrk against dgemm for K = Z Z^T was settled before
(private-K dsyrk, "Threading" above); dsyrk does half the flops of dgemm. Nothing was changed there: a gain below
~10 % of K cannot be resolved on this machine (whole-machine load 10-94 % during these runs, run-to-run spread of the
same arm up to 3x).

## Shortcuts

- `RIBuilder::exact_instead`: direct RI-K only up to 2 passes over B, calibrated on sucrose def2-SVP.
- direct RI-K recomputes B once per block of W columns (see above, needs the Q-range API).
- single-precision B only through `DUSK_RI_SINGLE` (jk.cpp).
- Factored response K (2026-12-04, above) only with B in core and B C_occ in the budget next to it; direct RI and
  `response_products` (AO trial matrices, no factors) stay on the density path.

## Not verified

Idle-machine absolute numbers; gly15 at 8 threads; def2-TZVP and gly15 whole SCF runs; the 32-thread (hyper-threading)
case; the direct-RI crossover on other systems.

## Re-measure (idle machine)

    python -I bench\ab_rijk.py --arm base=<old build dir> --arm new=build\win-clang-release --rounds 5 --out x.csv ^
        --case "bench\geom\sucrose.xyz def2-svp def2-universal-jkfit 8 occ 4 100000" --metrics k_wall,k_cpu
    python -I bench\energy_ab.py --arm base=<old> --arm new=build\win-clang-release --conv tight

## Single-precision K in the early SCF iterations (`Options::ri_mixed_precision`, P2, 2026-12-18)

Where the K time goes (dusk_bench, 16 threads, AKL019 shared, tight convergence, wall s summed over the SCF): sucrose
def2-SVP HF (nbf 432, naux 2143, nocc 91, 15 iterations): half-transform (`ri_k_dgemm`) 2.99, syrk 1.27, B tensor 1.10,
RI-J 0.53 of 6.97 s. The half-transform does about the flops of the syrk (2 nocc naux x the B rows of both triangles vs
nbf^2 nocc naux) at ~15 % of the AVX-512 peak against ~40 % for the syrk: gather-bound (the k x 512 block of B rows per
function, then MKL's own packing). gly15 def2-SVP HF (nbf ~1090, nocc 230, 17 iterations): transform 32.7, syrk 48.7 of
98.1 s.

Change: `JKBuilder::set_low_precision`, set by the SCF in DIIS iterations whose previous commutator is above
max(1e-4, 100 x convergence.commutator) (and in the first iteration of a cold start; never under SOSCF / second order):
B rows rounded to float in the gather (B stays double), sgemm half-transform into a float Z, ssyrk per slice. The
iteration is never the converged one, and FockModel makes the next double build a full one (incremental/density path).
K error per build: water RHF 1.6e-6, methyl UHF 8.8e-7 absolute (max|K| 3.6-4.9), test "jk: RI-K in single precision ...".

Energies, same binary, `mixed=0` vs default, 16 threads (raw: `$D/scratch/p2-rik-dgemm/echk/out.csv` on AKL007):

| case | conv | iterations off / on | E(on) - E(off), Eh | ri_k s off / on | wall s off / on |
|---|---|---|---|---|---|
| sucrose HF | tight | 15 / 15 | +1.6e-11 | 4.39 / 4.05 | 6.97 / 6.61 |
| sucrose B3LYP | tight | 15 / 15 | -1.6e-10 | 4.52 / 4.06 | 13.76 / 13.28 |
| sucrose HF damped 0.3 (incremental density path) | tight | 15 / 15 | +8.9e-11 | 11.88 / 9.72 | 14.48 / 12.36 |
| sucrose HF | default | 10 / 10 | +2.2e-10 | 3.32 / 2.87 | 5.53 / 4.97 |
| gly15 HF | tight | 17 / 17 | -2.1e-10 | 81.98 / 77.08 | 98.12 / 93.72 |

The differences are at DUSK's energy resolution (1000 ulps of |E|: 2.9e-10 Eh for sucrose, 7e-10 for gly15; the
double path alone moves by that much with the summation order); tests on water/methyl at tight convergence: <= 3.6e-13 Eh,
iterations equal except the damped water case (18 off, 20 on).

A/B whole SCF (`ab.sh`-equivalent with added cases, `wall_run`, base 66d2c53 vs this branch, 23 threads, shared node
AKL006, def2-SVP / def2-universal-jkfit, default convergence; `$D/bench/20261218-200342-p2-mixed-ab3`, 4 paired rounds):

| case | new / old [95 %] |
|---|---|
| sucrose HF | 0.933 [0.892, 0.977] |
| sucrose B3LYP | 0.963 [0.948, 0.979] |
| gly15 HF | 0.939 [0.928, 0.950] |
| gly15 B3LYP | 0.965 [0.946, 0.985] |

RESULT: 4 faster / 0 slower / 0 no difference.

Second commit (95af9e8): the gly15 rows above show the float syrk gaining nothing (48.7 / 49.1 s): every slice's float
scratch (beta 0) was added to the double K, an nbf^2 pass per slice of only 4 columns x 127 Q. Now a thread's slices of
one Q block accumulate in its float K (beta 1) and are added once per block. A/B of the final branch against the base,
same cases, shared node AKL005 (load 56-69, noisier), `$D/bench/20261218-205503-p2-mixed-ab4`, 4 paired rounds:

| case | new / old [95 %] | max dE, Eh |
|---|---|---|
| sucrose HF | 0.949 [0.898, 1.003] | 1.8e-10 |
| sucrose B3LYP | 0.968 [0.942, 0.995] | 1.1e-10 |
| gly15 HF | 0.880 [0.706, 1.098] | 9.9e-10 |
| gly15 B3LYP | 0.881 [0.807, 0.962] | 2.9e-10 |

RESULT: 2 faster / 0 slower / 2 no difference (inside interval). The second commit was not A/B'd against the first on
its own (time box); its point estimates for gly15 are 0.88 against 0.94 / 0.97 before, sucrose unchanged. Energy
differences are at default convergence (different trajectories); the tight comparison is the table above.

Not done / next: the half-transform itself (2/3 of RI-K on sucrose, ~15 % of peak) is gather-bound. All functions of a
shell share the same partner list (`Rows::src`), so W could be gathered once per shell and the dgemm widened to
nfunc x m columns with Z laid out [c][mu][Q] (also contiguous for the syrk); that restructuring was not attempted here.

### Review: iteration counts on hard cases, default off (2026-12-18)

Same binary, `mixed=0` / `mixed=1`, tight convergence, def2-SVP / def2-universal-jkfit, 16 threads, AKL024 shared
(`$D/scratch/p2-review/hard.sh`, logs in `$D/scratch/p2-review/out`):

| case | iterations off / on | E(on) - E(off), Eh |
|---|---|---|
| ferrocene RHF HF | 16 / 16 | -7.9e-12 |
| ferrocene B3LYP (SAD / core guess) | 14 / 14, 17 / 17 | -6.3e-11, -1.0e-11 |
| FeCl4- sextet UHF HF / B3LYP | 16 / 15, 14 / 14 | -1.4e-11, -8.7e-12 |
| N2 at 1.9 A RHF HF | 9 / 10 | -1.7e-13 |
| N2 at 1.9 A triplet UHF HF | 18 / 14 | +1.1e-13 |
| water, O-H 1.53 A, triplet UHF HF | 15 / 15 | +1.7e-13 |
| water, O-H 1.53 A, RHF HF damping 0.5 | 18 / 20 | -1.3e-10 |
| water RHF HF damping 0.5 | 18 / 20 | -1.3e-13 |
| allyl UHF B3LYP | 13 / 13 | -5.4e-13 |
| sucrose HF damping 0.3 / B3LYP core guess | 15 / 15, 27 / 27 | +1.0e-10, +4.6e-11 |

The extra iterations come from DIIS: the single-precision Fock matrices of the early iterations stay in the subspace
after the switch to double, and a slowly (linearly) converging run keeps weight on them. Damped water: the energies agree
to 1e-13 from iteration 11, but the commutator is held at 4.8e-7 .. 5.9e-7 in iterations 14-18 (double: 1.8e-7 down to
1.1e-11) until those entries leave the subspace; N2 RHF: 3.1e-5 and 3.4e-5 after the switch against 4.4e-6, 5.5e-7.
The energy of a single-precision iteration is off by up to 2.7e-5 Eh (FeCl4-, iteration 8), seen by the iteration
callback and by the energy-rise checks of the DIIS ladder (kQuadraticRise = 1e-4, the hand-over from the best density).
No leak into a converged quantity was found (the converged iteration, the confirmation iteration, stability analysis,
second order / SOSCF, response, gradients and every build after a single-precision one are double precision; the
criterion restarts with each run(), whose first build is a full one). The option is therefore opt-in (default off).
A/B of the reviewer (base 66d2c53 vs 79577ae, default on in the new binary, same cases, 23 threads, shared node AKL024
(no exclusive node within 1 h), 5 paired rounds, `$D/bench/20261218-220457-p2-review-ab5`): gly15 HF 0.904 [0.879, 0.930],
gly15 B3LYP 0.945 [0.924, 0.966], sucrose B3LYP 0.958 [0.948, 0.968], sucrose HF 0.977 [0.921, 1.037]; RESULT: 3 faster /
0 slower / 1 no difference; largest energy difference 9.9e-10 Eh (gly15 HF, default convergence).
Not done: dropping the single-precision entries from the DIIS subspace once the commutator is a decade below the
switch, which should remove the extra iterations.

## Run-to-run reproducibility of the float paths (Y6, 2026-12-19)

Every RI reduction is in a fixed order for a fixed thread count, the float paths included:
- J with a float B (`ri_single_precision`): `coulomb_rows` summed gamma per thread and merged the partials under
  `omp critical` in arrival order. Before: alanine HF def2-SVP, 16 threads, 10 runs, 10 distinct energies (spread ~2e-12 Eh).
  Now 64 fixed row blocks (a rule of the row count), each summed in row order, the partials added in block order: the same
  gamma, and J, for every run and every thread count.
- Single-precision K (`ri_mixed_precision`, double B): already reproducible, no change. The half-transform writes disjoint
  Z blocks (dynamic schedule, but each block computed by one sequential sgemm); slice x of the ssyrk goes to thread x % nt
  (schedule(static, 1)), accumulated in slice order in that thread's float K, folded into its double K, and the private K are
  added in thread order. BLAS inside these regions is sequential (ThreadScope(1)); sequential MKL/OpenBLAS calls on the same
  inputs gave identical results in every repeat, so MKL's conditional numerical reproducibility (`MKL_CBWR`) is not needed
  (it remains an option should a future MKL kernel depend on buffer alignment).
- Between thread counts the K paths (double and float) differ in rounding: the slices and the private K depend on nt.
  Making them independent would change the double path's reduction (and its bits), so they stay as they are.

Evidence (`dusk_cli` with the new key `ri_mixed_precision`, 16 threads, 20 runs each, energy %.17g, every number of the
JSON and an md5 of the density dump; AKL002G, Xeon 8160): alanine def2-SVP RI-HF, RI-PBE0, B3LYP TDA (5 roots), allyl UKS
B3LYP, alanine HF with `ri_single_precision`, alanine PBE0 with both options: 1 distinct result of 20 in config A and in
config B. Also gly15 HF mixed (6 runs at 16, 3 at 8 threads): one result per thread count. The double path is bit-identical
to the base (alanine HF and PBE0). Scripts and outputs: `$D/logs/y6`.
Speed: ab n = 5, 16 threads, shared node AKL002G, base 80629f1 vs the fix, `DUSK_RI_SINGLE=1 BENCH_OPTS=mixed=1` (float B and
single-precision K), alanine def2-SVP/TZVP and gly15 RI-HF (`$D/bench/20261219-210735-y6-single-mixed-sh`): geometric
mean 1.000, RESULT: 0 faster / 0 slower / 5 no difference; largest energy difference 5.9e-10 Eh (gly15, the new summation
order of the float-B J).
