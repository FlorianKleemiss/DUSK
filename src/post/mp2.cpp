// MP2 energy, unrelaxed and relaxed density, spin-unrestricted (alpha/beta blocks, RHF = equal spins).
//
// Orbitals: 0..nfc-1 frozen core, nfc..no-1 active occupied (i, j, k), no..n-1 virtual (a, b, c); s is the spin, o the other.
// Amplitudes (spin-orbital t_ij^ab = <ij||ab> / (e_i + e_j - e_a - e_b)):
//   same spin antisymmetrised, opposite spin (i, a of spin s, j, b of the other) (ia|jb) / D; made per occupied j from
//   the rows of j of an integral block and used at once, never stored whole.
// Relaxed density: the Hylleraas functional J = sum (ia|jb) t_ij^ab + sum_pq P_pq f_pq is stationary in t, so for a
// one-electron perturbation h' only its orbital dependence is needed. dJ/dh' = P.h' + g.kappa (kappa = orbital rotations).
// HF stationarity gives A kappa = -h' (A = orbital Hessian), hence kappa = -A^-1 h' and dJ/dh' = (P - z/2 at ov).h' with
// A z = g. With a frozen core the active-core rotations are fixed by f_ic = 0 and add a term s_ic to P and to g.
// RI-MP2 (MP2Options::aux_basis): every (pq|rs) of the amplitudes and of L is sum_P B_pq^P B_rs^P (post/df_ints.hpp), so
// the same functional with fitted integrals: the rows (ia|jb) of the sweep come from B^s_ia B^o_jb^T, and L from
// Gamma^s_ia^P = sum_jb t_ij^ab B^o_jb^P after the sweep (L[q][i] = 2 sum_aP B_qa^P Gamma_ia^P, L[q][a] = 2 sum_iP
// B_qi^P Gamma_ia^P; Weigend and Haeser, Theor. Chem. Acc. 97, 331 (1997)). P, the frozen-core term and the Z-vector
// are those of the exact route; A and G[P] are the exact-integral SCF's (the reference has exact J/K).
// Double-hybrid reference (AH1): E = E_KS + c_ss E_ss + c_os E_os. E_KS is stationary in the orbitals, so its field
// derivative is D_KS.h'; the MP2 part is the same Hylleraas functional with the KS Fock matrix (its eigenvalues) and the
// KS orbitals, its P and L weighted per pair type (c_ss, c_os). Two things change: the Fock response G[P'] of g is the
// KS one (J - ax K - bx K_omega + fxc, response_products of the SCF part), and the orbital Hessian A is the KS one
// (z_vector). The result is D_KS plus the weighted relaxed correction; weights 1 (mp2()) give the unscaled one.
#include "dusk/mp2.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/blas.hpp"
#include "core/linalg.hpp"
#include "core/omp_exceptions.hpp"
#include "core/timer.hpp"
#include "dft/xc.hpp"
#include "dusk/d4.hpp"
#include "dusk/df_corr.hpp"
#include "integrals/jk.hpp"
#include "post/df_ints.hpp"
#include "post/mo_integrals.hpp"
#include "post/rohf_semicanonical.hpp"
#include "dusk/response.hpp"
#include "dusk/tddft.hpp"
#include "scf/fock.hpp"

namespace dusk {
namespace {

using Vec = std::vector<double>;

// RI-MP2: refused when its estimate exceeds this many times memory_mb, runs over the limit with a note between
// (the rule of the relaxed CC density, Y1)
constexpr double kRiOverMemory = 2.0;

struct Spin {
  int no = 0, nact = 0, nv = 0;
  const std::vector<double>* eps = nullptr;
  const Matrix* C = nullptr;
};

MP2Result mp2_weighted(SCF& scf, const Result& hf, const MP2Options& opt, const std::array<double, 2>& wpair);

}  // namespace

MP2Result mp2(SCF& scf, const Result& hf, const MP2Options& opt) { return mp2_weighted(scf, hf, opt, {1.0, 1.0}); }

namespace {

// wpair: weights of the same-spin (0) and opposite-spin (1) pairs in P and L (not in the energies): the density and
// Lagrangian of c_ss E_ss + c_os E_os
MP2Result mp2_weighted(SCF& scf, const Result& hf, const MP2Options& opt, const std::array<double, 2>& wpair) {
  const Wavefunction& w = hf.wfn;
  // a double hybrid's SCF part is a reference (its KS orbitals and eigenvalues, no singles term)
  const bool dh = scf.options().method != "hf" && dft::is_double_hybrid_method(scf.options().method);
  if (scf.options().method != "hf" && !dh)
    throw std::invalid_argument("mp2: the reference must be Hartree-Fock (or the SCF part of a double hybrid)");
  if (!opt.density && opt.relaxed) throw std::invalid_argument("mp2: density = false (energies only) needs relaxed = false");
  if (!dh && (scf.density_fitted() || scf.options().jk == JKMethod::COSX)) throw std::invalid_argument("mp2: the reference must use exact integrals, not RI or COSX");
  if (dh && w.restricted_open) throw std::invalid_argument("mp2: a double hybrid on a restricted open-shell reference is not supported");
  if (!hf.converged) throw std::invalid_argument("mp2: the SCF did not converge");
  const int n = static_cast<int>(w.nmo), nfc = opt.frozen_core;
  if (nfc < 0 || nfc > std::min(w.nalpha, w.nbeta)) throw std::invalid_argument("mp2: bad number of frozen core orbitals");
  const bool ri = opt.aux_basis != nullptr;
  if (ri && w.restricted_open) throw std::invalid_argument("mp2: RI-MP2 (aux_basis) on an ROHF reference is not supported");
  if (ri && opt.aux_basis->angular() != scf.basis().angular())
    throw std::invalid_argument("mp2: orbital and auxiliary basis differ in angular type");
  if (w.restricted_open) {  // semicanonical ROHF-MP2 (post/rohf_semicanonical.hpp): UMP2 doubles + singles
    if (opt.relaxed) throw std::invalid_argument("mp2: an ROHF reference gives the energy only: set MP2Options::relaxed = false");
    double e_singles = 0;
    MP2Options o = opt;
    o.density = false;  // energy only: a doubles-only density would lack the singles terms
    MP2Result r = mp2(scf, rohf_semicanonical(hf, nfc, e_singles, "mp2"), o);
    r.e_singles = e_singles;
    r.e_corr += e_singles;
    r.e_total += e_singles;
    return r;
  }

  Spin sp[2];
  for (int s = 0; s < 2; ++s) {
    const int k = w.unrestricted ? s : 0;
    sp[s].no = s == 0 ? w.nalpha : w.nbeta;
    sp[s].nact = sp[s].no - nfc;
    sp[s].nv = n - sp[s].no;
    sp[s].eps = &w.eps[k];
    sp[s].C = &w.C[k];
  }
  auto eps = [&](int s, int p) { return (*sp[s].eps)[p]; };

  // ---- one sweep per integral block B[o][s] = (p q | j b) in rows of j (MOBlock::Rows::Third, each row [p][q][b]):
  //      j active occupied and b virtual of spin o; p, q of spin s, every orbital for the relaxed density (the Lagrangian
  //      needs (q a|j b) and (q i|j b)), else only p = i active occupied and q = a virtual ((ia|jb) for the energy and the
  //      unrelaxed density: o^2 v^2 instead of n^2 o v). Per row j the amplitudes t_ij^ab (i, a of spin s) are made from
  //      the row, go into the energy, P_s and L_s, and are dropped: no amplitudes are stored. RHF: one block, both pair
  //      types from it. UHF: (s, s) for both spins, (beta, alpha) (opposite-spin energy, alpha density and Lagrangian)
  //      and with the density also (alpha, beta) (beta density and Lagrangian). One block at a time, in memory or on disk
  //      within memory_mb; on disk its rows are read once, in batches. RI: no block, each row is made from B^s_ia and
  //      B^o_jb by one dgemm, always in the energy layout (p = i, q = a); L comes from Gamma after the sweep ----
  const bool full = opt.relaxed && !ri;  // rows over all orbitals
  auto cols = [](const Matrix& C, int c0, int nc) {
    Matrix M(C.rows, nc);
    for (std::size_t r = 0; r < C.rows; ++r)
      for (int c = 0; c < nc; ++c) M(r, c) = C(r, c0 + c);
    return M;
  };
  std::array<Matrix, 2> Co, Cv;  // active occupied and virtual columns
  int amax = 0, vmax = 0;
  for (int s = 0; s < 2; ++s) {
    Co[s] = cols(*sp[s].C, nfc, sp[s].nact);
    Cv[s] = cols(*sp[s].C, sp[s].no, sp[s].nv);
    amax = std::max(amax, sp[s].nact), vmax = std::max(vmax, sp[s].nv);
  }
  // what the sweep holds besides the block: the amplitudes of one row (two pair types for RHF, two orders each) and
  // n x n matrices (densities, Lagrangians, their per-spin parts); the rest is the block's (or its read buffer's)
  const double held = 8.0 * (4.0 * amax * double(vmax) * vmax + 24.0 * double(n) * n);
  const double budget = std::max(0.0, scf.options().memory_mb * 1048576.0 - held);
  double e_ss = 0, e_os = 0;
  std::array<Matrix, 2> Poo, Pvv, Li, La;  // per spin: P_ij, P_ab, L[q][i], L[q][a] (q any orbital)
  for (int s = 0; s < 2; ++s) {
    if (opt.density) Poo[s] = Matrix(sp[s].nact, sp[s].nact), Pvv[s] = Matrix(sp[s].nv, sp[s].nv);
    if (opt.relaxed) Li[s] = Matrix(n, sp[s].nact), La[s] = Matrix(n, sp[s].nv);
  }
  // ---- RI: B^s [p][r][P] over every orbital p and r = active occupied then virtual (the relaxed density: the sweep
  //      takes its (i a) part, the Lagrangian all of it), else B^s_ia only; Gamma^s [i][a][P] summed over the sweep ----
  std::size_t naux = 0;
  Matrix Jm12;
  std::array<Vec, 2> Bia, Gam, Bfull;
  const int nspin = w.unrestricted ? 2 : 1;
  auto ri_full = [&](int s) {  // [p][r][P], p < n, r < n - nfc
    return df_b_tensor(scf.basis(), *opt.aux_basis, *sp[s].C, cols(*sp[s].C, nfc, n - nfc), Jm12);
  };
  if (ri) {
    std::optional<Timer> tri;
    tri.emplace("mp2_ri_integrals");
    naux = opt.aux_basis->nbf();
    // estimate: the metric, bite's (mu nu|P) and one half-transformed copy while B is made, B^s_ia and Gamma^s
    const double nbf = static_cast<double>(scf.basis().nbf());
    double ov = 0;
    for (int s = 0; s < nspin; ++s) ov += double(sp[s].nact) * sp[s].nv;
    const double need = 8.0 * (double(naux) * naux + double(naux) * (2.0 * nbf * nbf + (opt.relaxed ? 2.0 : 1.0) * ov)) + held;
    const double mb = scf.options().memory_mb, need_mb = std::ceil(need / 1048576.0);
    if (need > kRiOverMemory * mb * 1048576.0) {
      char msg[400];
      std::snprintf(msg, sizeof msg,
                    "mp2: RI-MP2 needs about %.0f MB (fitted integrals of %zu auxiliary functions in memory), more than %g "
                    "times memory_mb = %g; it runs with memory_mb >= %.0f, or use exact integrals (aux_basis = nullptr: on disk)",
                    need_mb, naux, kRiOverMemory, mb, std::ceil(need_mb / kRiOverMemory));
      throw std::runtime_error(msg);
    }
    if (need > mb * 1048576.0 && scf.options().verbosity >= 1)
      std::printf("     mp2: RI-MP2 needs about %.0f MB, more than memory_mb = %g: runs over the limit (refused above %g times)\n",
                  need_mb, mb, kRiOverMemory);
    Jm12 = df_metric_inv_sqrt(*opt.aux_basis);
    for (int s = 0; s < nspin; ++s) {
      const Spin& S = sp[s];
      if (S.nact == 0 || S.nv == 0) continue;
      if (!opt.relaxed) {
        Bia[s] = df_b_tensor(scf.basis(), *opt.aux_basis, Co[s], Cv[s], Jm12);
        continue;
      }
      Vec F = ri_full(s);
      const std::size_t nr = static_cast<std::size_t>(n - nfc);
      Bia[s].resize(static_cast<std::size_t>(S.nact) * S.nv * naux);
      for (int i = 0; i < S.nact; ++i)
        std::copy_n(F.begin() + static_cast<std::ptrdiff_t>(((nfc + i) * nr + S.nact) * naux), static_cast<std::size_t>(S.nv) * naux,
                    Bia[s].begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(i) * S.nv * naux));
      if (!w.unrestricted) Bfull[s] = std::move(F);  // RHF: kept for the Lagrangian; UHF: made again after the sweep
      Gam[s].assign(Bia[s].size(), 0.0);
    }
  }
  std::vector<std::array<int, 2>> blocks{{0, 0}};  // {o, s}
  if (w.unrestricted) {
    blocks = {{0, 0}, {1, 1}, {1, 0}};
    if (opt.density) blocks = {{0, 0}, {0, 1}, {1, 1}, {1, 0}};
  }
  auto empty = [&](std::size_t k) {
    const Spin &S = sp[blocks[k][1]], &O = sp[blocks[k][0]];
    return S.nact == 0 || S.nv == 0 || O.nact == 0 || O.nv == 0;
  };
  auto c12 = [&](std::size_t k) {
    const int s = blocks[k][1];
    return std::array<const Matrix*, 2>{full ? sp[s].C : &Co[s], full ? sp[s].C : &Cv[s]};
  };
  auto bytes = [&](std::size_t k) {
    const int o = blocks[k][0];
    return 8.0 * double(Co[o].cols) * double(Cv[o].cols) * double(c12(k)[0]->cols) * double(c12(k)[1]->cols);
  };
  // the block of k: in memory when it fits, else on disk; the blocks of one o that go to disk share C3 C4 and come from
  // one integral pass (MOBlock::on_disk), made when the first of them is swept
  std::vector<std::unique_ptr<MOBlock>> made(blocks.size());
  auto make = [&](std::size_t k) {
    const int o = blocks[k][0];
    if (made[k]) return std::move(made[k]);
    if (MOBlock::fits(bytes(k), budget, scf.options()))
      return std::make_unique<MOBlock>(scf.basis(), scf.options(), budget, *c12(k)[0], *c12(k)[1], Co[o], Cv[o], MOBlock::Rows::Third);
    std::vector<std::size_t> group;
    std::vector<std::array<const Matrix*, 2>> c;
    for (std::size_t x = k; x < blocks.size(); ++x)
      if (blocks[x][0] == o && !empty(x) && !MOBlock::fits(bytes(x), budget, scf.options())) group.push_back(x), c.push_back(c12(x));
    std::vector<MOBlock> v = MOBlock::on_disk(scf.basis(), scf.options(), budget, c, Co[o], Cv[o], MOBlock::Rows::Third);
    for (std::size_t g = 0; g < group.size(); ++g) made[group[g]] = std::make_unique<MOBlock>(std::move(v[g]));
    return std::move(made[k]);
  };
  std::optional<Timer> tm;  // the stages of mp2(), for bench/bench_post.cpp
  for (std::size_t k = 0; k < blocks.size(); ++k) {
    const int o = blocks[k][0], s = blocks[k][1];  // not a structured binding: OpenMP cannot capture those
    const Spin &S = sp[s], &O = sp[o];
    const int ni = S.nact, va = S.nv, nj = O.nact, vb = O.nv;
    if (empty(k)) continue;
    tm.reset();
    const std::unique_ptr<MOBlock> Bp = ri ? nullptr : make(k);
    tm.emplace("mp2_amplitudes");
    const bool rhf = !w.unrestricted, same = o == s;
    const bool ss = same, os = !same || rhf;          // pair types made from this block
    const bool e_this = !(w.unrestricted && o == 0);  // UHF: the opposite-spin energy from (beta, alpha) only
    const std::size_t nq = full ? n : va, abn = static_cast<std::size_t>(va) * vb;
    const int i0 = full ? nfc : 0, a0 = full ? S.no : 0;
    const std::size_t pstride = nq * vb;  // doubles per p in a row
    // t[i][a][b] for P_ij and L[q][i], tb[i][b][a] for P_ab and L[q][a]; pair type 0 same spin, 1 opposite spin
    std::array<Vec, 2> t, tb;
    for (int k = 0; k < 2; ++k)
      if (k == 0 ? ss : os) {
        t[k].resize(ni * abn);
        if (opt.density) tb[k].resize(ni * abn);
      }
    Vec es(ni), eo(ni);
    auto gemm = [](CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb_, int m, int nn, int k, double alpha, const double* A, std::size_t lda,
                   const double* Bm, std::size_t ldb, Matrix& C) {
      cblas_dgemm(CblasRowMajor, ta, tb_, m, nn, k, alpha, A, static_cast<int>(lda), Bm, static_cast<int>(ldb), 1.0, C.a.data(),
                  static_cast<int>(C.cols));
    };
    // RI: one row at a time, (ia|jb) = sum_P B^s_ia^P B^o_jb^P into rbuf [i][a][b]
    const int nb = ri ? 1 : static_cast<int>(Bp->batch(budget / 2));
    const std::size_t rsize = ri ? ni * abn : Bp->row_size();
    Vec rbuf(ri ? rsize : 0);
    for (int j0 = 0; j0 < nj; j0 += nb) {
      const int m = std::min(nb, nj - j0);
      const double* Bj = ri ? Bia[o].data() + static_cast<std::size_t>(j0) * vb * naux : nullptr;  // B^o_jb [b][P]
      if (ri)
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ni * va, vb, static_cast<int>(naux), 1.0, Bia[s].data(),
                    static_cast<int>(naux), Bj, static_cast<int>(naux), 0.0, rbuf.data(), vb);
      const double* rows = ri ? rbuf.data() : Bp->rows_at(static_cast<std::size_t>(j0), static_cast<std::size_t>(m));
      for (int jr = 0; jr < m; ++jr) {
        const double* R = rows + static_cast<std::size_t>(jr) * rsize;  // R[p][q][b] = (p q|j b)
        const double ej = eps(o, nfc + j0 + jr);
        OmpExceptions ex;
#pragma omp parallel for schedule(static)
        for (int i = 0; i < ni; ++i) ex.run([&] {
          omp_fault_point(8);
          const double eij = eps(s, nfc + i) + ej;
          const double* Ri = R + static_cast<std::size_t>(i0 + i) * pstride;
          double xs = 0, xo = 0;
          for (int a = 0; a < va; ++a)
            for (int b = 0; b < vb; ++b) {
              const double d = eij - eps(s, S.no + a) - eps(o, O.no + b);
              const double g = Ri[static_cast<std::size_t>(a0 + a) * vb + b];  // (ia|jb)
              const std::size_t x = static_cast<std::size_t>(i) * abn + static_cast<std::size_t>(a) * vb + b;
              const std::size_t y = (static_cast<std::size_t>(i) * vb + b) * va + a;
              if (ss) {
                const double gs = g - Ri[static_cast<std::size_t>(a0 + b) * vb + a];  // (ia|jb) - (ib|ja)
                const double ts = gs / d;
                xs += 0.25 * gs * ts;
                t[0][x] = ts;
                if (opt.density) tb[0][y] = ts;
              }
              if (os) {
                const double to = g / d;
                xo += g * to;
                t[1][x] = to;
                if (opt.density) tb[1][y] = to;
              }
            }
          es[i] = xs, eo[i] = xo;
        });
        ex.rethrow();
        for (int i = 0; i < ni; ++i) {
          if (ss) e_ss += es[i];
          if (os && e_this) e_os += eo[i];
        }
        if (!opt.density) continue;
        for (int k = 0; k < 2; ++k) {
          if (!(k == 0 ? ss : os)) continue;
          const double wt = (k == 0 ? 0.5 : 1.0) * wpair[k], wl = 2.0 * wpair[k];
          // P_ij = -w sum t_ij^ab t_kj^ab (sum over rows j and a b), P_ab = w sum t_ij^ab t_ij^cb (rows j, i and b)
          gemm(CblasNoTrans, CblasTrans, ni, ni, static_cast<int>(abn), -wt, t[k].data(), abn, t[k].data(), abn, Poo[s]);
          gemm(CblasTrans, CblasNoTrans, va, va, ni * vb, wt, tb[k].data(), va, tb[k].data(), va, Pvv[s]);
          if (!opt.relaxed) continue;
          if (ri) {  // Gamma^s [i a][P] += sum_b t_ij^ab B^o_jb^P
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, ni * va, static_cast<int>(naux), vb, wpair[k], t[k].data(), vb, Bj,
                        static_cast<int>(naux), 1.0, Gam[s].data(), static_cast<int>(naux));
            continue;
          }
          // L[q][i] = 2 sum_ab (q a|j b) t_ij^ab, L[q][a] = 2 sum_ib (q i|j b) t_ij^ab: one dgemm each over the row
          gemm(CblasNoTrans, CblasTrans, n, ni, static_cast<int>(abn), wl, R + static_cast<std::size_t>(a0) * vb, pstride, t[k].data(),
               abn, Li[s]);
          gemm(CblasNoTrans, CblasNoTrans, n, va, ni * vb, wl, R + static_cast<std::size_t>(i0) * vb, pstride, tb[k].data(), va, La[s]);
        }
      }
    }
  }
  tm.reset();
  if (ri && opt.relaxed) {  // L[q][i] = 2 sum_aP B_qa^P Gamma_ia^P, L[q][a] = 2 sum_iP B_qi^P Gamma_ia^P
    tm.emplace("mp2_ri_lagrangian");
    Bia = {};
    for (int s = 0; s < nspin; ++s) {
      const Spin& S = sp[s];
      if (S.nact == 0 || S.nv == 0) continue;
      if (Bfull[s].empty()) Bfull[s] = ri_full(s);
      const int ld = (n - nfc) * static_cast<int>(naux), A = static_cast<int>(naux);
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, S.nact, S.nv * A, 2.0, Bfull[s].data() + static_cast<std::size_t>(S.nact) * naux,
                  ld, Gam[s].data(), S.nv * A, 1.0, Li[s].a.data(), S.nact);
      for (int i = 0; i < S.nact; ++i)
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, S.nv, A, 2.0, Bfull[s].data() + static_cast<std::size_t>(i) * naux, ld,
                    Gam[s].data() + static_cast<std::size_t>(i) * S.nv * naux, A, 1.0, La[s].a.data(), S.nv);
      Bfull[s] = {};
      Gam[s] = {};
    }
    tm.reset();
  }
  if (!w.unrestricted) e_ss *= 2;  // RHF: the beta same-spin energy equals the alpha one (x + x = 2 x exactly)
  std::array<Vec, 2> P, L;
  for (int s = 0; s < 2 && opt.density; ++s) {
    if (s == 1 && !w.unrestricted) {  // RHF: both spins alike
      P[1] = P[0], L[1] = L[0];
      break;
    }
    const Spin& S = sp[s];
    P[s].assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int i = 0; i < S.nact; ++i)
      for (int j = 0; j < S.nact; ++j) P[s][static_cast<std::size_t>(nfc + i) * n + nfc + j] = Poo[s](i, j);
    for (int a = 0; a < S.nv; ++a)
      for (int b = 0; b < S.nv; ++b) P[s][static_cast<std::size_t>(S.no + a) * n + S.no + b] = Pvv[s](a, b);
    if (!opt.relaxed) continue;
    L[s].assign(static_cast<std::size_t>(n) * n, 0.0);
    for (int q = 0; q < n; ++q) {
      double* Lq = &L[s][static_cast<std::size_t>(q) * n];
      for (int i = 0; i < S.nact; ++i) Lq[nfc + i] = Li[s](q, i);
      for (int a = 0; a < S.nv; ++a) Lq[S.no + a] = La[s](q, a);
    }
  }

  MP2Result res;
  res.e_hf = hf.energy;
  res.e_same_spin = e_ss;
  res.e_opposite_spin = e_os;
  res.e_corr = res.e_same_spin + res.e_opposite_spin;
  res.e_total = res.e_hf + res.e_corr;
  if (!opt.density) return res;

  // MO density (HF occupations + X) to an AO spin density
  auto to_ao = [&](int s, const Vec& X) {
    Matrix M(n, n);
    for (int p = 0; p < n; ++p)
      for (int q = 0; q < n; ++q) M(p, q) = X[static_cast<std::size_t>(p) * n + q] + (p == q && p < sp[s].no ? 1.0 : 0.0);
    return la::gemm(la::gemm(*sp[s].C, false, M, false), false, *sp[s].C, true);
  };
  for (int s = 0; s < 2; ++s) res.D_unrelaxed[s] = to_ao(s, P[s]);
  if (!opt.relaxed) return res;

  // ---- frozen core: active-core rotations are fixed by f_ic = 0; s_ic enters P (symmetric) and g ----
  std::array<Vec, 2> Pp = P;  // P': P plus the active-core block
  for (int s = 0; s < 2; ++s)
    for (int c = 0; c < nfc; ++c)
      for (int i = nfc; i < sp[s].no; ++i) {
        const double wic = -L[s][static_cast<std::size_t>(c) * n + i];
        const double sic = wic / (eps(s, c) - eps(s, i));
        Pp[s][static_cast<std::size_t>(i) * n + c] = sic / 2;
        Pp[s][static_cast<std::size_t>(c) * n + i] = sic / 2;
      }

  if (dh) {  // KS Fock response and KS orbital Hessian of the SCF part (see the top of the file)
    tm.emplace("mp2_zvector");
    const ScfPartResponse scf_part;  // the MP2 part's response is the one built here
    // G^s[P'] = C_s^T dF_s[C P' C^T] C_s with dF_s = J[D_a + D_b] - K_s + fxc_s of the SCF part; P' scaled to max 1 for
    // the build (relative screening, as Gov below)
    std::array<Vec, 2> GP;
    double xmax = 0;
    for (int s = 0; s < 2; ++s)
      for (double x : Pp[s]) xmax = std::max(xmax, std::abs(x));
    if (xmax == 0) {
      for (int s = 0; s < 2; ++s) GP[s].assign(static_cast<std::size_t>(n) * n, 0.0);
    } else {
      std::vector<Matrix> D(2);
      for (int s = 0; s < 2; ++s) {
        Matrix Xs(n, n);
        Xs.a = Pp[s];
        for (double& x : Xs.a) x /= xmax;
        D[s] = la::gemm(la::gemm(*sp[s].C, false, Xs, false), false, *sp[s].C, true);
      }
      const ResponseProducts rp = response_products(scf, hf, D, ResponseSpin::Unrestricted);
      for (int s = 0; s < 2; ++s) {
        Matrix F = rp.J[s];
        if (!rp.K[s].a.empty()) la::axpy(F, -1.0, rp.K[s]);
        if (!rp.fxc[s].a.empty()) la::axpy(F, 1.0, rp.fxc[s]);
        GP[s] = la::gemm(la::gemm(*sp[s].C, true, F, false), false, *sp[s].C, false).a;
        for (double& x : GP[s]) x *= xmax;
      }
    }
    // A z = g with the KS orbital Hessian (z_vector's A + B); restricted: the singlet (z_beta = z_alpha, g alike)
    const int nsp = w.unrestricted ? 2 : 1;
    std::vector<Matrix> rhs;
    for (int s = 0; s < nsp; ++s) {
      Matrix R(sp[s].no, sp[s].nv);
      for (int a = 0; a < sp[s].nv; ++a)
        for (int i = 0; i < sp[s].no; ++i) {
          const int pa = sp[s].no + a;
          R(i, a) = L[s][static_cast<std::size_t>(pa) * n + i] - L[s][static_cast<std::size_t>(i) * n + pa] +
                    2 * GP[s][static_cast<std::size_t>(pa) * n + i];
        }
      rhs.push_back(std::move(R));
    }
    // right-hand side scaled to max 1 for the solve: the MP2 Lagrangian is small, and z_vector's relative residual 1e-9
    // then asked for products of trial densities far below the J/K screening threshold (CH3CHO def2-TZVP B2PLYP at the
    // default integral_threshold 1e-12: 'not converged in 200 iterations', def2-SVP: 'not positive definite')
    double rmax = 0;
    for (const Matrix& R : rhs)
      for (double x : R.a) rmax = std::max(rmax, std::abs(x));
    if (rmax > 0)
      for (Matrix& R : rhs)
        for (double& x : R.a) x /= rmax;
    // residual 1e-9 relative, looser with coarse screening (the products are no more exact than integral_threshold;
    // 1e-8 gives 1e-7, a relative error of that size in the orbital-relaxation part only)
    const double ztol = std::max(1e-9, 10 * scf.options().integral_threshold);
    std::vector<Matrix> Z =
        z_vector(scf, hf, rhs, w.unrestricted ? ResponseSpin::Unrestricted : ResponseSpin::Singlet, ztol, 200);
    for (Matrix& Zs : Z)
      for (double& x : Zs.a) x *= rmax;
    for (int s = 0; s < 2; ++s) {
      const Matrix& Zs = Z[w.unrestricted ? s : 0];
      Vec X = Pp[s];
      for (int a = 0; a < sp[s].nv; ++a)
        for (int i = 0; i < sp[s].no; ++i) {
          const int pa = sp[s].no + a;
          X[static_cast<std::size_t>(pa) * n + i] -= Zs(i, a) / 2;
          X[static_cast<std::size_t>(i) * n + pa] -= Zs(i, a) / 2;
        }
      res.D_relaxed[s] = to_ao(s, X);
    }
    return res;
  }

  // G^s_ai[X] = sum_s' (ai|rs)_{ss'} X^s'_rs - (ar|is)_ss X^s_rs for symmetric MO matrices X (ov elements used), from AO
  // J/K builds: with D^s = C_s X^s C_s^T, G^s = C_s^T (J[D^0] + J[D^1] - K[D^s]) C_s. The builder is an exact one for the
  // SCF's options (Options::jk, memory_mb, spill), so its memory follows the same limit as the SCF's.
  const std::unique_ptr<JKBuilder> jk = make_jk(scf.basis(), nullptr, scf.options());
  // The builders screen by |D| times integral bounds against an absolute threshold: a trial vector of the late CG
  // iterations (elements far below 1) would lose most of its contributions and A would no longer be exact. J and K are
  // linear, so X is scaled to max |X| = 1 for the build and the result scaled back: the screening becomes relative.
  auto Gov = [&](const std::array<Vec, 2>& X, std::array<Vec, 2>& out) {
    double xmax = 0;
    for (int s = 0; s < 2; ++s)
      for (double x : X[s]) xmax = std::max(xmax, std::abs(x));
    if (xmax == 0) {
      for (int s = 0; s < 2; ++s) out[s].assign(static_cast<std::size_t>(n) * n, 0.0);
      return;
    }
    std::vector<Matrix> D(2), J, Kx;
    for (int s = 0; s < 2; ++s) {
      Matrix Xs(n, n);
      Xs.a = X[s];
      for (double& x : Xs.a) x /= xmax;
      D[s] = la::gemm(la::gemm(*sp[s].C, false, Xs, false), false, *sp[s].C, true);
    }
    jk->build(D, &J, &Kx);
    for (int s = 0; s < 2; ++s) {
      Matrix F = J[0];
      la::axpy(F, 1.0, J[1]);
      la::axpy(F, -1.0, Kx[s]);
      out[s] = la::gemm(la::gemm(*sp[s].C, true, F, false), false, *sp[s].C, false).a;
      for (double& x : out[s]) x *= xmax;
    }
  };

  tm.emplace("mp2_zvector");
  // ---- Z-vector: unknowns z^s_ai (all occupied i incl. core), A z = g ----
  std::array<std::size_t, 2> off{0, static_cast<std::size_t>(sp[0].nv) * sp[0].no};
  const std::size_t N = off[1] + static_cast<std::size_t>(sp[1].nv) * sp[1].no;
  auto at = [&](int s, int a, int i) { return off[s] + static_cast<std::size_t>(a) * sp[s].no + i; };
  Vec g(N), diag(N);
  {
    std::array<Vec, 2> GP;
    Gov(Pp, GP);
    for (int s = 0; s < 2; ++s)
      for (int a = 0; a < sp[s].nv; ++a)
        for (int i = 0; i < sp[s].no; ++i) {
          const int pa = sp[s].no + a;
          g[at(s, a, i)] = L[s][static_cast<std::size_t>(pa) * n + i] - L[s][static_cast<std::size_t>(i) * n + pa] +
                           2 * GP[s][static_cast<std::size_t>(pa) * n + i];
          diag[at(s, a, i)] = eps(s, pa) - eps(s, i);
        }
  }
  auto apply_A = [&](const Vec& k) {
    std::array<Vec, 2> X, GX;
    for (int s = 0; s < 2; ++s) {
      X[s].assign(static_cast<std::size_t>(n) * n, 0.0);
      for (int a = 0; a < sp[s].nv; ++a)
        for (int i = 0; i < sp[s].no; ++i) {
          const int pa = sp[s].no + a;
          X[s][static_cast<std::size_t>(pa) * n + i] = X[s][static_cast<std::size_t>(i) * n + pa] = k[at(s, a, i)];
        }
    }
    Gov(X, GX);
    Vec y(N);
    for (int s = 0; s < 2; ++s)
      for (int a = 0; a < sp[s].nv; ++a)
        for (int i = 0; i < sp[s].no; ++i)
          y[at(s, a, i)] = diag[at(s, a, i)] * k[at(s, a, i)] + GX[s][static_cast<std::size_t>(sp[s].no + a) * n + i];
    return y;
  };
  auto dot = [&](const Vec& x, const Vec& y) {
    double d = 0;
    for (std::size_t m = 0; m < N; ++m) d += x[m] * y[m];
    return d;
  };
  // preconditioned conjugate gradients (A is symmetric positive definite for a stable HF solution)
  Vec z(N, 0.0), r = g, pr(N), dir(N);
  for (std::size_t m = 0; m < N; ++m) pr[m] = r[m] / diag[m];
  dir = pr;
  double rz = dot(r, pr);
  const double gnorm = std::sqrt(dot(g, g));
  bool ok = gnorm == 0.0;
  for (int it = 0; it < 200 && !ok; ++it) {
    const Vec Ad = apply_A(dir);
    const double alpha = rz / dot(dir, Ad);
    for (std::size_t m = 0; m < N; ++m) {
      z[m] += alpha * dir[m];
      r[m] -= alpha * Ad[m];
    }
    if (std::sqrt(dot(r, r)) < 1e-11 * std::max(gnorm, 1e-3)) {
      ok = true;
      break;
    }
    for (std::size_t m = 0; m < N; ++m) pr[m] = r[m] / diag[m];
    const double rz_new = dot(r, pr);
    for (std::size_t m = 0; m < N; ++m) dir[m] = pr[m] + rz_new / rz * dir[m];
    rz = rz_new;
  }
  if (!ok) throw std::runtime_error("mp2: the Z-vector (CPHF) equations did not converge");

  for (int s = 0; s < 2; ++s) {
    Vec X = Pp[s];
    for (int a = 0; a < sp[s].nv; ++a)
      for (int i = 0; i < sp[s].no; ++i) {
        const int pa = sp[s].no + a;
        X[static_cast<std::size_t>(pa) * n + i] -= z[at(s, a, i)] / 2;
        X[static_cast<std::size_t>(i) * n + pa] -= z[at(s, a, i)] / 2;
      }
    res.D_relaxed[s] = to_ao(s, X);
  }
  return res;
}

}  // namespace

int chemical_core(int Z, int ecp_core_electrons) {
  // pyscf.data.elements.chemcore_atm (pyscf 2.15.1), index Z; checked against it in "mp2: chemical_core counts ..."
  static constexpr std::array<int, 119> table = {
      0,                                                                                               // ghost
      0,  0,                                                                                           // H-He
      0,  0,  1,  1,  1,  1,  1,  1,                                                                   // Li-Ne
      1,  1,  5,  5,  5,  5,  5,  5,                                                                   // Na-Ar
      5,  5,  5,  5,  5,  5,  5,  5,  5,  5,  5,  5,  9,  9,  9,  9,  9,  9,                           // K-Kr
      9,  9,  14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 18, 18, 18, 18, 18, 18,                          // Rb-Xe
      18, 18,                                                                                          // Cs-Ba
      18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 23,                                      // La-Lu
      23, 23, 23, 23, 23, 23, 23, 23, 23, 34, 34, 34, 34, 34, 34,                                      // Hf-Rn
      34, 34,                                                                                          // Fr-Ra
      34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34, 34,                                      // Ac-Lr
      50, 50, 50, 50, 50, 50, 50, 50, 50, 55, 55, 55, 55, 55, 55};                                     // Rf-Og
  if (Z < 0 || Z >= static_cast<int>(table.size()))
    throw std::invalid_argument("chemical_core: atomic number " + std::to_string(Z) + " outside 0 .. 118");
  if (ecp_core_electrons < 0 || ecp_core_electrons > Z)
    throw std::invalid_argument("chemical_core: " + std::to_string(ecp_core_electrons) + " ECP core electrons for Z = " +
                                std::to_string(Z));
  const int core = table[static_cast<std::size_t>(Z)], ecp_orbitals = ecp_core_electrons / 2;
  return ecp_orbitals > core ? 0 : core - ecp_orbitals;
}

int chemical_core(const Molecule& mol) {
  int n = 0;
  for (std::size_t i = 0; i < mol.atoms.size(); ++i) n += chemical_core(mol.atoms[i].Z, i < mol.ncore.size() ? mol.ncore[i] : 0);
  return n;
}

int chemical_core(const Molecule& mol, std::span<const bite::EcpCenter> ecp) {
  std::vector<int> ncore(mol.atoms.size(), 0);
  for (const bite::EcpCenter& c : ecp) {
    if (c.atom < 0 || static_cast<std::size_t>(c.atom) >= mol.atoms.size())
      throw std::invalid_argument("chemical_core: ECP centre on atom " + std::to_string(c.atom) + " outside the molecule");
    ncore[static_cast<std::size_t>(c.atom)] = c.potential.ncore;
  }
  int n = 0;
  for (std::size_t i = 0; i < mol.atoms.size(); ++i) n += chemical_core(mol.atoms[i].Z, ncore[i]);
  return n;
}

bool is_double_hybrid(const std::string& method) { return dft::is_double_hybrid_method(method); }

DoubleHybridResult double_hybrid(SCF& scf, const Result& r, const DoubleHybridOptions& opt) {
  const std::string& method = scf.options().method;
  if (!dft::is_double_hybrid_method(method))
    throw std::invalid_argument("double_hybrid: Options::method '" + method + "' is not a double hybrid");
  const dft::Functional f = dft::parse_functional(method);
  DoubleHybridResult res;
  res.frozen_core = opt.frozen_core;
  if (res.frozen_core < 0) res.frozen_core = chemical_core(scf.molecule());
  if (opt.aux_basis != nullptr) {
    const DFCorrelationResult x = df_correlation(
        scf, r, {.aux_basis = opt.aux_basis, .frozen_core = res.frozen_core, .open_shell = r.wfn.unrestricted});
    res.e_mp2_os = x.e_mp2_os, res.e_mp2_ss = x.e_mp2_ss;
  } else {
    const MP2Result x = mp2(scf, r, {.frozen_core = res.frozen_core, .relaxed = false, .density = false});
    res.e_mp2_os = x.e_opposite_spin, res.e_mp2_ss = x.e_same_spin;
  }
  res.e_scf = r.energy;
  res.c_os = f.pt2_os, res.c_ss = f.pt2_ss;
  res.e_pt2 = res.c_os * res.e_mp2_os + res.c_ss * res.e_mp2_ss;
  if (f.d4[0] != 0)
    res.e_dispersion = d4_dispersion(scf.molecule(), {.s6 = f.d4[0], .s8 = f.d4[1], .a1 = f.d4[2], .a2 = f.d4[3], .s9 = f.d4[4]}).energy;
  res.e_total = res.e_scf + res.e_pt2 + res.e_dispersion;
  if (opt.relaxed_density) {
    const MP2Result x = mp2_weighted(scf, r, {.frozen_core = res.frozen_core, .relaxed = true, .aux_basis = opt.aux_basis},
                                     {res.c_ss, res.c_os});
    res.D_relaxed = x.D_relaxed;
  }
  return res;
}

}  // namespace dusk
