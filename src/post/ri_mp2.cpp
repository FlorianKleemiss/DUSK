// Density-fitted MP2 (see post/ri_mp2.hpp). (ia|jb) = sum_P B_ia^P B_jb^P, t = (ia|jb) / D, D = e_i + e_j - e_a - e_b.
//
// Sweep: every pair of occupied orbitals once, (j, i) being the transpose of (i, j); OpenMP over the pairs, sequential BLAS.
// With T = (c_ss + c_os) t - c_ss t^T (closed shell), c_ss (t - t^T) (same spin), c_os t (opposite spin):
//   P_ij = -sum_k t_ik . T_jk,  P_ab = sum_ij (t_ij T_ij^T)_ab,  Gamma_i = sum_j T_ij B_j,
//   L[q][i] = 2 sum_aP B_qa^P Gamma_ia^P,  L[q][a] = 2 sum_iP B_qi^P Gamma_ia^P.
// Off-diagonal P without amplitude products: L[p][q] - L[q][p] = 2 (e_p - e_q) sum t T, so
//   P_pq = -(L[p][q] - L[q][p]) / (2 (e_p - e_q)) for p, q both occupied or both virtual
// (algebra; the same idea is in the RI-MP2 forces of Del Ben, Hutter, VandeVondele, J. Chem. Phys. 143 (2015)).
// Diagonal and near-degenerate elements come from the amplitudes.
// L[q][i] takes the virtual q from the AO integrals (mu nu|P) and Gamma transformed back, not from a virtual-virtual B
// (Weigend and Haeser, Theor. Chem. Acc. 97, 331 (1997)).
#include "post/ri_mp2.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <type_traits>
#include <utility>

#include <bite/density_fitting.hpp>
#include <bite/drivers.hpp>

#include "core/blas.hpp"
#include "core/linalg.hpp"
#include "core/omp_exceptions.hpp"
#include "core/timer.hpp"

namespace dusk {
namespace {

using std::size_t;
constexpr auto N = CblasNoTrans, T = CblasTrans;

// |e_p - e_q| below which P_pq is taken from the amplitudes. The wide virtual band costs 3 % of the sweep and keeps the noise
// of single precision (gly3 def2-TZVP, max |dD|: 7e-6 with 0.01, 1e-6 with 0.25 and with all of P from the amplitudes). The
// occupied window matters for equal molecules side by side (12 waters 5 A apart, in an orthonormal basis: 7e-7 with 1e-4, 9e-8
// with 1e-3, 1.4e-8 with 3e-3, 1.2e-8 with 1e-2) and costs 6 % of the MP2 part at 100 atoms (1e-2: 25 %)
constexpr double kNearVirtual = 0.25, kNearOccupied = 3e-3;

inline void gemm(CBLAS_TRANSPOSE a, CBLAS_TRANSPOSE b, size_t m, size_t n, size_t k, double al, const double* A, size_t la,
                 const double* B, size_t lb, double be, double* C, size_t lc) {
  cblas_dgemm(CblasRowMajor, a, b, (int)m, (int)n, (int)k, al, A, (int)la, B, (int)lb, be, C, (int)lc);
}
inline void gemm(CBLAS_TRANSPOSE a, CBLAS_TRANSPOSE b, size_t m, size_t n, size_t k, double al, const float* A, size_t la,
                 const float* B, size_t lb, double be, float* C, size_t lc) {
  cblas_sgemm(CblasRowMajor, a, b, (int)m, (int)n, (int)k, (float)al, A, (int)la, B, (int)lb, (float)be, C, (int)lc);
}

// OpenMP team with sequential BLAS: body(thread), exceptions rethrown after the region by the caller's OmpExceptions
template <class F>
void team(F&& body, int threads = 0) {
  blas::ThreadScope serial(1);
#pragma omp parallel num_threads(threads > 0 ? threads : omp_get_max_threads())
  {
    const int old = blas::set_num_threads_local(1);
    body();
    blas::set_num_threads_local(old);
  }
}

// one spin: B and Gamma [i][a][P] over the active occupied orbitals
template <class R>
struct Space {
  size_t no = 0, nv = 0;
  const double *eo = nullptr, *ev = nullptr;
  std::vector<R> B, G;
  Matrix Poo, Pvv;
  std::vector<std::vector<size_t>> units;  // occupied orbitals swept together: chains of near-degenerate ones, cut at a few
};

struct Locks {
  std::vector<omp_lock_t> l;
  explicit Locks(size_t n) : l(n) { for (auto& x : l) omp_init_lock(&x); }
  ~Locks() { for (auto& x : l) omp_destroy_lock(&x); }
  Locks(const Locks&) = delete;
  Locks& operator=(const Locks&) = delete;
};

// f(m0, m1, t): t[mu - m0][nu][P] = (mu nu|P) for whole shells mu in [m0, m1) and every nu < m1, at most `bytes` of t (one
// shell at least). The blocks hold each function pair once, those inside [m0, m1) in both orders
template <class F>
void ao_blocks(const bite::Basis& orb, const bite::Basis& aux, double bytes, F&& f) {
  const size_t na = aux.nbf(), ns = orb.nshell();
  auto end = [&](size_t s) { return (size_t)orb.shell(s).offset + orb.shell(s).nfunc; };
  std::vector<double> raw, t;
  for (size_t s0 = 0, s1 = 0; s0 < ns; s0 = s1) {
    const size_t m0 = orb.shell(s0).offset;
    for (s1 = s0 + 1; s1 < ns && 8.0 * double(end(s1) - m0) * double(end(s1)) * double(na) <= bytes;) ++s1;
    const size_t m1 = end(s1 - 1);
    {
      Timer tm("mp2_3c");
      std::vector<bite::ShellPair> pairs;
      std::vector<size_t> at;
      size_t rows = 0;
      for (size_t i = s0; i < s1; ++i)
        for (size_t j = 0; j <= i; ++j) {
          pairs.push_back({(std::uint32_t)i, (std::uint32_t)j}), at.push_back(rows);
          rows += (size_t)orb.shell(i).nfunc * orb.shell(j).nfunc;
        }
      raw.resize(rows * na), t.resize((m1 - m0) * m1 * na);
      bite::coulomb_3c_pairs(orb, aux, pairs, raw.data());
#pragma omp parallel for schedule(static)
      for (std::ptrdiff_t p = 0; p < (std::ptrdiff_t)pairs.size(); ++p) {
        const auto a = orb.shell(pairs[p].i), b = orb.shell(pairs[p].j);
        const double* src = raw.data() + at[p] * na;
        for (size_t x = a.offset; x < (size_t)a.offset + a.nfunc; ++x)
          for (size_t y = b.offset; y < (size_t)b.offset + b.nfunc; ++y, src += na) {
            std::copy_n(src, na, t.data() + ((x - m0) * m1 + y) * na);
            if (y >= m0 && pairs[p].i != pairs[p].j) std::copy_n(src, na, t.data() + ((y - m0) * m1 + x) * na);
          }
      }
    }
    f(m0, m1, t.data());
  }
}

// X with X X^T = J^-1 of the Coulomb metric; upper triangular on the Cholesky path
struct Root {
  bite::DensityFitter fit;
  const double* X;
  bool tri;
  explicit Root(const bite::Basis& aux) : fit(aux), X(fit.inverse_root().data()), tri(fit.info().method == bite::FitInfo::Method::Cholesky) {}
  // M (rows x naux) := M X or M X^T
  void apply(double* M, size_t rows, bool trans, std::vector<double>& tmp) const {
    const size_t na = fit.naux();
    if (tri) {
      cblas_dtrmm(CblasRowMajor, CblasRight, CblasUpper, trans ? T : N, CblasNonUnit, (int)rows, (int)na, 1.0, X, (int)na, M, (int)na);
      return;
    }
    tmp.assign(M, M + rows * na);
    gemm(N, trans ? T : N, rows, na, na, 1.0, tmp.data(), na, X, na, 0.0, M, na);
  }
};

Matrix columns(const Matrix& C, size_t c0, size_t c1) {
  Matrix M(C.rows, c1 - c0);
  for (size_t r = 0; r < C.rows; ++r) std::copy_n(C.a.data() + r * C.cols + c0, c1 - c0, M.a.data() + r * M.cols);
  return M;
}

// S.B from the orbitals of sp; with Boo also [i active][j occupied][P]
template <class R>
void make_b(const bite::Basis& orb, const Root& root, const RiMp2Spin& sp, double bytes, Space<R>& S, std::vector<double>* Boo) {
  const size_t n = orb.nbf(), na = root.fit.naux(), o = S.no, v = S.nv, nocc = sp.nocc;
  const Matrix Co = columns(*sp.C, sp.nfc, nocc), Cv = columns(*sp.C, nocc, sp.C->cols), Call = Boo ? columns(*sp.C, 0, nocc) : Matrix();
  std::vector<double> H(o * n * na);  // [i][nu][P]
  ao_blocks(orb, root.fit.aux(), bytes, [&](size_t m0, size_t m1, const double* t) {
    Timer tm("mp2_half");
    gemm(T, N, o, m1 * na, m1 - m0, 1.0, Co.a.data() + m0 * o, o, t, m1 * na, 1.0, H.data(), n * na);
    if (m0 == 0) return;
    team([&] {
#pragma omp for schedule(dynamic)
      for (std::ptrdiff_t mu = m0; mu < (std::ptrdiff_t)m1; ++mu)
        gemm(T, N, o, na, m0, 1.0, Co.a.data(), o, t + (mu - m0) * m1 * na, na, 1.0, H.data() + mu * na, n * na);
    });
  });
  Timer tm("mp2_b_ia");
  S.B.resize(o * v * na);
  if (Boo) Boo->resize(o * nocc * na);
  OmpExceptions ex;
  team([&] {
    std::vector<double> z, tmp;
#pragma omp for schedule(dynamic)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)o; ++i) ex.run([&] {
      z.resize(v * na);
      gemm(T, N, v, na, n, 1.0, Cv.a.data(), v, H.data() + i * n * na, na, 0.0, z.data(), na);
      root.apply(z.data(), v, false, tmp);
      std::copy(z.begin(), z.end(), S.B.begin() + i * v * na);
      if (!Boo) return;
      double* b = Boo->data() + i * nocc * na;
      gemm(T, N, nocc, na, n, 1.0, Call.a.data(), nocc, H.data() + i * n * na, na, 0.0, b, na);
      root.apply(b, nocc, false, tmp);
    });
  });
  ex.rethrow();
}

struct PairSums {
  double kt = 0, ktt = 0, tT = 0;  // sum K t, sum K t^T, sum t T
};

// K [va][vb] -> t in place, W = al t - be t^T (one space only; without W: T is al t)
template <class R>
PairSums amplitudes(R* K, R* W, size_t va, size_t vb, double eij, const double* ea, const double* eb, double al, double be) {
  PairSums s;
  if (W == nullptr) {
    for (size_t a = 0; a < va; ++a) {
      R* k = K + a * vb;
      const double d = eij - ea[a];
      double x = 0, y = 0;
#pragma omp simd reduction(+ : x, y)
      for (size_t b = 0; b < vb; ++b) {
        const double g = k[b], t = g / (d - eb[b]);
        x += g * t, y += t * t;
        k[b] = (R)t;
      }
      s.kt += x, s.tT += al * y;
    }
    return s;
  }
  constexpr size_t bs = 48;
  R U[bs * bs], X[bs * bs];  // the transposed tile and its part of W
  for (size_t a0 = 0; a0 < va; a0 += bs)
    for (size_t b0 = 0; b0 <= a0; b0 += bs) {
      const size_t a1 = std::min(va, a0 + bs), b1 = std::min(va, b0 + bs), m = b1 - b0;
      const double w = a0 == b0 ? 0.5 : 1.0;  // a diagonal tile holds each pair twice
      for (size_t b = b0; b < b1; ++b)
        for (size_t a = a0; a < a1; ++a) U[(a - a0) * bs + b - b0] = K[b * va + a];
      for (size_t a = a0; a < a1; ++a) {
        R *k = K + a * va + b0, *q = W + a * va + b0, *u = U + (a - a0) * bs, *z = X + (a - a0) * bs;
        const double d = eij - ea[a];
        const double* e = eb + b0;
        double x = 0, y = 0, p = 0;
#pragma omp simd reduction(+ : x, y, p)
        for (size_t c = 0; c < m; ++c) {
          const double g = k[c], h = u[c], r = 1.0 / (d - e[c]), t = g * r, tt = h * r, f = al * t - be * tt, ff = al * tt - be * t;
          x += g * t + h * tt, y += g * tt + h * t, p += t * f + tt * ff;
          k[c] = (R)t, q[c] = (R)f, u[c] = (R)tt, z[c] = (R)ff;
        }
        s.kt += w * x, s.ktt += w * y, s.tT += w * p;
      }
      if (a0 != b0)
        for (size_t b = b0; b < b1; ++b)
          for (size_t a = a0; a < a1; ++a) K[b * va + a] = U[(a - a0) * bs + b - b0], W[b * va + a] = X[(a - a0) * bs + b - b0];
    }
  return s;
}

// P[a][b] += w (t W^T)_ab (tr = N, t [v][k]) or w (t^T W)_ab (tr = T, t [k][v]) for a in tiles and b >= the tile's first a up
// to the last near-degenerate one
template <class R>
void band_density(double* P, size_t v, const double* ev, const R* t, const R* W, size_t ld, size_t k, bool tr, double w, std::vector<R>& tmp) {
  constexpr size_t bs = 32;
  for (size_t a0 = 0; a0 < v; a0 += bs) {
    const size_t a1 = std::min(v, a0 + bs);
    size_t b1 = a1;
    for (size_t b = a1; b < v; ++b)
      for (size_t a = a0; a < a1; ++a)
        if (std::abs(ev[a] - ev[b]) < kNearVirtual) b1 = b + 1;
    const size_t m = a1 - a0, nb = b1 - a0;
    tmp.resize(bs * v);
    if (tr) gemm(T, N, m, nb, k, w, t + a0, ld, W + a0, ld, 0.0, tmp.data(), nb);
    else gemm(N, T, m, nb, k, w, t + a0 * ld, ld, W + a0 * ld, ld, 0.0, tmp.data(), nb);
    for (size_t a = 0; a < m; ++a)
      for (size_t b = 0; b < nb; ++b) P[(a0 + a) * v + a0 + b] += tmp[a * nb + b];
  }
}

// Chains of near-degenerate orbitals in energy order, cut into pieces of at most `most`
std::vector<std::vector<size_t>> chains(const double* e, size_t n, size_t most) {
  std::vector<size_t> o(n);
  for (size_t i = 0; i < n; ++i) o[i] = i;
  std::sort(o.begin(), o.end(), [&](size_t a, size_t b) { return e[a] < e[b]; });
  std::vector<std::vector<size_t>> g;
  for (size_t k = 0; k < n; ++k) {
    if (k == 0 || e[o[k]] - e[o[k - 1]] >= kNearOccupied || g.back().size() == most) g.emplace_back();
    g.back().push_back(o[k]);
  }
  return g;
}

template <class R>
double contract(const R* t, const R* w, size_t n) {
  double s = 0;
#pragma omp simd reduction(+ : s)
  for (size_t c = 0; c < n; ++c) s += (double)t[c] * w[c];
  return s;
}

// Occupied pairs of X and Y by units (the same space: every unordered pair once). wt: weight of T in the densities.
// Returns sum K t and sum K t^T over all ordered pairs
template <class R>
std::pair<double, double> sweep(Space<R>& X, Space<R>& Y, double al, double be, double wt, bool density, size_t na) {
  Timer tm("mp2_pairs");
  const bool same = &X == &Y;
  const size_t va = X.nv, vb = Y.nv, vv = va * vb;
  // order: neighbours in the list rarely share an orbital, so few threads wait for the same Gamma_i
  const size_t nx = X.units.size(), ny = Y.units.size(), big = std::max(nx, ny), small = std::min(nx, ny);
  std::vector<std::array<size_t, 2>> pairs;
  for (size_t d = 0; d < (same ? big / 2 + 1 : big); ++d)
    for (size_t k = 0; k < small; ++k) {
      const size_t l = (k + d) % big;
      if (same && 2 * d == big && l < k) continue;
      pairs.push_back(nx <= ny ? std::array<size_t, 2>{k, l} : std::array<size_t, 2>{l, k});
    }
  Locks lx(X.no), ly(same ? 0 : Y.no);
  std::vector<omp_lock_t>& lY = same ? lx.l : ly.l;
  std::vector<double> ep(pairs.size(), 0.0), xp(pairs.size(), 0.0);  // summed in order: the same bits in every run
  OmpExceptions ex;
  team([&] {
    std::vector<R> K, W, tmp;
    std::vector<double> px, py;
    ex.run([&] {
      if (density) px.assign(va * va + X.no * X.no, 0.0), py.assign(same ? 0 : vb * vb + Y.no * Y.no, 0.0);
    });
#pragma omp for schedule(dynamic) nowait
    for (std::ptrdiff_t p = 0; p < (std::ptrdiff_t)pairs.size(); ++p) ex.run([&] {
      const std::vector<size_t>&I = X.units[pairs[p][0]], &J = Y.units[pairs[p][1]];
      const bool diag = same && &I == &J;  // both orders of a pair inside a unit are made, one is used
      const size_t mi = I.size(), mj = J.size();
      K.resize(mi * mj * vv), W.resize(same ? mi * mj * vv : 0);
      const R* Ts = same ? W.data() : K.data();
      const double w = same ? wt : wt * al;
      std::vector<double>& pb = same ? px : py;
      for (size_t x = 0; x < mi; ++x)
        for (size_t y = 0; y < mj; ++y) {
          const size_t i = I[x], j = J[y], at = (x * mj + y) * vv;
          const R *Bi = X.B.data() + i * va * na, *Bj = Y.B.data() + j * vb * na;
          gemm(N, T, va, vb, na, 1.0, Bi, na, Bj, na, 0.0, K.data() + at, vb);
          const PairSums s = amplitudes(K.data() + at, same ? W.data() + at : nullptr, va, vb, X.eo[i] + Y.eo[j], X.ev, Y.ev, al, be);
          if (diag && x > y) continue;
          const bool twice = same && i != j;
          ep[p] += (twice ? 2 : 1) * s.kt, xp[p] += (twice ? 2 : 1) * s.ktt;
          if (!density) continue;
          const R* Tw = Ts + at;
          px[va * va + i * X.no + i] -= wt * s.tT;
          if (!same || twice) pb[vb * vb + j * Y.no + j] -= wt * s.tT;
          band_density(px.data(), va, X.ev, K.data() + at, Tw, vb, vb, false, w, tmp);
          if (!same || twice) band_density(pb.data(), vb, Y.ev, K.data() + at, Tw, vb, va, true, w, tmp);
          auto add_i = [&] { gemm(N, N, va, na, vb, w, Tw, vb, Bj, na, 1.0, X.G.data() + i * va * na, na); omp_unset_lock(&lx.l[i]); };
          auto add_j = [&] { gemm(T, N, vb, na, va, w, Tw, vb, Bi, na, 1.0, Y.G.data() + j * vb * na, na); omp_unset_lock(&lY[j]); };
          if (same && i == j) {
            omp_set_lock(&lx.l[i]), add_i();
          } else if (omp_test_lock(&lx.l[i])) {
            add_i(), omp_set_lock(&lY[j]), add_j();
          } else {
            omp_set_lock(&lY[j]), add_j(), omp_set_lock(&lx.l[i]), add_i();
          }
        }
      if (!density) return;
      auto cross = [&](std::vector<double>& P, size_t v, size_t no, const std::vector<size_t>& O, size_t so, size_t m, size_t sm) {
        for (size_t a = 0; a < O.size(); ++a)
          for (size_t b = 0; b < a; ++b)
            for (size_t k = 0; k < m; ++k) {
              const double d = w * contract(K.data() + (a * so + k * sm) * vv, Ts + (b * so + k * sm) * vv, vv);
              P[v * v + O[a] * no + O[b]] -= d, P[v * v + O[b] * no + O[a]] -= d;
            }
      };
      cross(px, va, X.no, I, mj, mj, 1);
      if (!diag) cross(pb, vb, Y.no, J, 1, mi, mj);
    });
#pragma omp critical(dusk_ri_mp2)
    if (density && !ex.failed()) {
      for (size_t k = 0; k < va * va; ++k) X.Pvv.a[k] += px[k];
      for (size_t k = 0; k < X.no * X.no; ++k) X.Poo.a[k] += px[va * va + k];
      for (size_t k = 0; !same && k < vb * vb; ++k) Y.Pvv.a[k] += py[k];
      for (size_t k = 0; !same && k < Y.no * Y.no; ++k) Y.Poo.a[k] += py[vb * vb + k];
    }
  });
  ex.rethrow();
  return {std::accumulate(ep.begin(), ep.end(), 0.0), std::accumulate(xp.begin(), xp.end(), 0.0)};
}

// X.Poo between the pieces of a longer chain, which the sweep does not see together: -wt sum_k t_ik . T_jk with k over Y,
// the integrals made again
template <class R>
void near_occupied(Space<R>& X, const Space<R>& Y, double al, double be, double wt, size_t na) {
  Timer tm("mp2_near");
  const bool same = &X == &Y;
  const size_t va = X.nv, vb = Y.nv, vv = va * vb;
  std::vector<size_t> unit(X.no);
  for (size_t u = 0; u < X.units.size(); ++u)
    for (size_t i : X.units[u]) unit[i] = u;
  for (const auto& g : chains(X.eo, X.no, X.no)) {
    const size_t m = g.size();
    if (unit[g.front()] == unit[g.back()]) continue;
    // the amplitudes of a group are held per thread, at most 2 GB in all
    const int nt = std::clamp((int)(2147483648.0 / (2.0 * sizeof(R) * double(m) * double(vv))), 1, omp_get_max_threads());
    OmpExceptions ex;
    team([&] {
      std::vector<R> K, W;
      std::vector<double> p(m * m, 0.0);
#pragma omp for schedule(dynamic) nowait
      for (std::ptrdiff_t k = 0; k < (std::ptrdiff_t)Y.no; ++k) ex.run([&] {
        K.resize(m * vv), W.resize(same ? m * vv : 0);
        for (size_t i = 0; i < m; ++i) {
          R *Ki = K.data() + i * vv, *Wi = same ? W.data() + i * vv : nullptr;
          gemm(N, T, va, vb, na, 1.0, X.B.data() + g[i] * va * na, na, Y.B.data() + k * vb * na, na, 0.0, Ki, vb);
          amplitudes(Ki, Wi, va, vb, X.eo[g[i]] + Y.eo[k], X.ev, Y.ev, al, be);
        }
        const R* Tw = same ? W.data() : K.data();
        for (size_t i = 0; i < m; ++i)
          for (size_t j = 0; j < i; ++j)
            if (unit[g[i]] != unit[g[j]]) p[i * m + j] -= (same ? wt : wt * al) * contract(K.data() + i * vv, Tw + j * vv, vv);
      });
#pragma omp critical(dusk_ri_mp2)
      for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < i; ++j) X.Poo(g[i], g[j]) += p[i * m + j], X.Poo(g[j], g[i]) += p[i * m + j];
    }, nt);
    ex.rethrow();
  }
}

// The off-diagonal elements of X.Poo and X.Pvv that are not near-degenerate, from L = 2 B Gamma; the others mirrored
template <class R>
void density_from_lagrangian(Space<R>& X, size_t na) {
  Timer tm("mp2_density");
  const size_t o = X.no, v = X.nv;
  Matrix Loo(o, o), Lvv(v, v);
  OmpExceptions ex;
  team([&] {
    std::vector<R> t;
    Matrix lo, lv;
    ex.run([&] { t.resize(std::max(o * o, v * v)), lo = Matrix(o, o), lv = Matrix(v, v); });
#pragma omp for schedule(dynamic)
    for (std::ptrdiff_t a = 0; a < (std::ptrdiff_t)v; ++a) ex.run([&] {  // L[l][k] = 2 sum B_la Gamma_ka
      gemm(N, T, o, o, na, 2.0, X.B.data() + a * na, v * na, X.G.data() + a * na, v * na, 0.0, t.data(), o);
      for (size_t k = 0; k < o * o; ++k) lo.a[k] += t[k];
    });
#pragma omp for schedule(dynamic)
    for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)o; ++i) ex.run([&] {  // L[c][a] = 2 sum B_ic Gamma_ia
      gemm(N, T, v, v, na, 2.0, X.B.data() + i * v * na, na, X.G.data() + i * v * na, na, 0.0, t.data(), v);
      for (size_t k = 0; k < v * v; ++k) lv.a[k] += t[k];
    });
#pragma omp critical(dusk_ri_mp2)
    if (!ex.failed()) la::axpy(Loo, 1.0, lo), la::axpy(Lvv, 1.0, lv);
  });
  ex.rethrow();
  auto fill = [](Matrix& P, const Matrix& L, const double* e, double near) {
    for (size_t p = 0; p < P.rows; ++p)
      for (size_t q = p + 1; q < P.rows; ++q) {
        const double d = e[p] - e[q];
        if (std::abs(d) >= near) P(p, q) = -(L(p, q) - L(q, p)) / (2 * d);
        P(q, p) = P(p, q);
      }
  };
  fill(X.Poo, Loo, X.eo, kNearOccupied);
  fill(X.Pvv, Lvv, X.ev, kNearVirtual);
}

// Li and La of one spin; Gamma and Boo are used up
template <class R>
void lagrangian(const bite::Basis& orb, const Root& root, const RiMp2Spin& sp, double bytes, Space<R>& S, std::vector<double>& Boo,
                Matrix& Li, Matrix& La) {
  const size_t n = orb.nbf(), na = root.fit.naux(), o = S.no, v = S.nv, nocc = sp.nocc;
  const Matrix Cv = columns(*sp.C, nocc, sp.C->cols);
  std::vector<double> X(o * n * na);  // [i][mu][P] = sum_a C_mu,a Gamma_ia of the unfitted integrals
  La = Matrix(nocc, v);
  Matrix L(n, o);
  OmpExceptions ex;
  {
    Timer tm("mp2_gamma_ao");
    team([&] {
      std::vector<double> g, tmp;
      Matrix l;
      ex.run([&] { g.resize(v * na), l = Matrix(nocc, v); });
#pragma omp for schedule(dynamic)
      for (std::ptrdiff_t i = 0; i < (std::ptrdiff_t)o; ++i) ex.run([&] {
        std::copy_n(S.G.begin() + i * v * na, v * na, g.begin());
        gemm(N, T, nocc, v, na, 2.0, Boo.data() + i * nocc * na, na, g.data(), na, 1.0, l.a.data(), v);
        root.apply(g.data(), v, true, tmp);
        gemm(N, N, n, na, v, 1.0, Cv.a.data(), v, g.data(), na, 0.0, X.data() + i * n * na, na);
      });
#pragma omp critical(dusk_ri_mp2)
      if (!ex.failed()) la::axpy(La, 1.0, l);
    });
    ex.rethrow();
  }
  S.G = std::vector<R>(), Boo = std::vector<double>();
  ao_blocks(orb, root.fit.aux(), bytes, [&](size_t m0, size_t m1, const double* t) {  // L[nu][i] = 2 sum (nu mu|P) X[i][mu][P]
    Timer tm("mp2_lagrangian");
    if (m0 > 0) gemm(N, T, m1 - m0, o, m0 * na, 2.0, t, m1 * na, X.data(), n * na, 1.0, L.a.data() + m0 * o, o);
    team([&] {
      Matrix l;
      ex.run([&] { l = Matrix(n, o); });
#pragma omp for schedule(dynamic)
      for (std::ptrdiff_t mu = m0; mu < (std::ptrdiff_t)m1; ++mu) ex.run([&] {
        gemm(N, T, m1, o, na, 2.0, t + (mu - m0) * m1 * na, na, X.data() + mu * na, n * na, 1.0, l.a.data(), o);
      });
#pragma omp critical(dusk_ri_mp2)
      if (!ex.failed()) la::axpy(L, 1.0, l);
    });
    ex.rethrow();
  });
  Li = la::gemm(*sp.C, true, L, false);
}

template <class R>
RiMp2Result run(const bite::Basis& orb, const bite::Basis& aux, const std::vector<RiMp2Spin>& spins, const RiMp2Options& opt) {
  const Root root = [&] { Timer tm("df_metric"); return Root(aux); }();
  const size_t na = aux.nbf(), ns = spins.size();
  const double bytes = opt.block_mb * 1048576.0 / 2;  // ao_blocks holds a block twice
  std::array<Space<R>, 2> S;
  std::array<std::vector<double>, 2> Boo;
  for (size_t s = 0; s < ns; ++s) {
    Space<R>& X = S[s];
    const RiMp2Spin& sp = spins[s];
    X.no = sp.nocc - sp.nfc, X.nv = sp.C->cols - sp.nocc;
    X.eo = sp.eps->data() + sp.nfc, X.ev = sp.eps->data() + sp.nocc;
    if (opt.density) X.Poo = Matrix(X.no, X.no), X.Pvv = Matrix(X.nv, X.nv);
    if (X.no == 0 || X.nv == 0) continue;
    // every thread holds the amplitudes of two units: at most 4 orbitals each, 1 GB in all
    const double pair_bytes = 2.0 * sizeof(R) * double(X.nv) * double(X.nv) * omp_get_max_threads();
    X.units = chains(X.eo, X.no, opt.density ? std::clamp((int)std::sqrt(1073741824.0 / pair_bytes), 1, 4) : 1);
    make_b(orb, root, sp, bytes, X, opt.lagrangian ? &Boo[s] : nullptr);
    if (opt.density) X.G.assign(X.B.size(), R(0));
  }
  RiMp2Result r;
  auto both = [&](size_t a, size_t b, double al, double be, double wt) {
    std::pair<double, double> e{0, 0};
    if (S[a].B.empty() || S[b].B.empty()) return e;
    e = sweep(S[a], S[b], al, be, wt, opt.density, na);
    if (opt.density) near_occupied(S[a], S[b], al, be, wt, na);
    if (opt.density && a != b) near_occupied(S[b], S[a], al, be, wt, na);
    return e;
  };
  if (ns == 1) {
    const auto [e, x] = both(0, 0, opt.c_ss + opt.c_os, opt.c_ss, 1.0);
    r.e_os = e, r.e_ss = e - x;
  } else {
    for (size_t s = 0; s < 2; ++s) {
      const auto [e, x] = both(s, s, 1.0, 1.0, opt.c_ss);
      r.e_ss += 0.5 * (e - x);
    }
    r.e_os = both(0, 1, 1.0, 0.0, opt.c_os).first;
  }
  if (!opt.density) return r;
  for (size_t s = 0; s < ns; ++s) {
    if (!S[s].B.empty()) density_from_lagrangian(S[s], na);
    r.Poo[s] = std::move(S[s].Poo), r.Pvv[s] = std::move(S[s].Pvv);
    if (!opt.lagrangian) continue;
    S[s].B = std::vector<R>();
    if (S[s].G.empty()) r.Li[s] = Matrix(orb.nbf(), S[s].no), r.La[s] = Matrix(spins[s].nocc, S[s].nv);
    else lagrangian(orb, root, spins[s], bytes, S[s], Boo[s], r.Li[s], r.La[s]);
  }
  return r;
}

}  // namespace

double ri_mp2_bytes(const bite::Basis& orb, const bite::Basis& aux, const std::vector<RiMp2Spin>& spins, const RiMp2Options& opt) {
  const double n = (double)orb.nbf(), na = (double)aux.nbf(), word = opt.single ? 4 : 8, nt = omp_get_max_threads();
  double half = 0, ov = 0, v2 = 0;
  for (const RiMp2Spin& sp : spins) {
    const double o = sp.nocc - sp.nfc, v = (double)sp.C->cols - sp.nocc;
    half = std::max(half, 8 * o * n * na + (opt.lagrangian ? 8 * o * sp.nocc * na : 0.0));
    ov += o * v * na, v2 = std::max(v2, v * v);
  }
  const double b = word * ov;
  return 16 * na * na + opt.block_mb * 1048576.0 + b + std::max(half, opt.density ? b : 0.0) + nt * v2 * (2 * word + (opt.density ? 16 : 0));
}

RiMp2Result ri_mp2(const bite::Basis& orb, const bite::Basis& aux, const std::vector<RiMp2Spin>& spins, const RiMp2Options& opt) {
  return opt.single ? run<float>(orb, aux, spins, opt) : run<double>(orb, aux, spins, opt);
}

}  // namespace dusk
