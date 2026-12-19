// Internal: dense tensors with labelled indices, einsum through gemm, and a reverse-mode tape.
// The CCSD residuals are typed once as a chain of einsum calls; the Lambda equations and the density are their
// derivatives (adjoint pass), so no second set of equations has to be typed in.
#pragma once

#include <algorithm>
#include <cstdio>
#include <exception>
#include <functional>
#include <cstddef>
#include <iterator>
#include <initializer_list>
#include <map>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/blas.hpp"
#include "core/linalg.hpp"
#include "core/omp_exceptions.hpp"
#include "core/timer.hpp"

namespace dusk::tn {

/// true: einsum, permute and the tape work as they were first written (einsum_reference below, one thread, a copy
/// per step). For the tests and bench/bench_post.cpp, which compare the two; not thread-safe, set it between calls.
inline bool reference_kernels = false;

struct Tensor {
  std::vector<std::size_t> dim;
  std::vector<double> d;
};

// Recycled storage for the large tensors of the tape. A tensor of a few MB in fresh memory costs a page fault per 4 KB
// on first use: on Windows allocating, touching and freeing 2.9 MB took 1.2 ms against 0.12 ms for writing it into
// reused memory (2026-12-05), and every iteration of the tape frees and allocates the same sizes again. Inside a
// PoolScope (cc(), mpn()) buffers of at least kPoolMin doubles that the tape frees are kept and handed out again by
// take(); the last scope to end frees them. Outside every scope take() and give() allocate and free as before.
// The pooled bytes have a cap (pool_budget: from Options::memory_mb, set by cc() and mpn() once they know what they
// hold; 0 before that); a buffer given back that would pass it is freed instead. pool_trim() frees pooled buffers before
// a stage that does not use the tape ((T)), so that stage gets what memory_mb leaves. pool_stats() has the peak of the
// last run. The pool is one per process: calls on several threads at once (two SCF objects) share it, and its cap is
// the smallest cap of the scopes open on any thread, so no call's pool passes that call's budget.
inline constexpr std::size_t kPoolMin = 32768;  // 256 KB
inline constexpr double kNoCap = 1e300;
struct PoolStats {
  double bytes = 0;      ///< pooled (free) bytes now
  double peak = 0;       ///< largest pooled bytes since the first of the open scopes began (kept after they end)
  double cap = kNoCap;   ///< pooled bytes allowed now (kNoCap: no cap)
  double cap_min = kNoCap;  ///< smallest cap pool_budget set since the first of the open scopes began
};
struct PoolScope;
struct Pool {
  std::mutex m;
  std::multimap<std::size_t, std::vector<double>> free;  // by size
  std::vector<const PoolScope*> open;  // the open scopes of every thread
  PoolStats s;
};
inline Pool& pool() {
  static Pool p;
  return p;
}
/// the innermost open PoolScope of this thread (nullptr: none)
inline PoolScope*& pool_current() {
  thread_local PoolScope* p = nullptr;
  return p;
}
/// frees pooled buffers, the largest first, until at most `bytes` stay pooled (lock held; the freed ones go to drop)
inline void pool_trim_locked(Pool& P, double bytes, std::vector<std::vector<double>>& drop) {
  while (P.s.bytes > bytes && !P.free.empty()) {
    auto it = std::prev(P.free.end());
    P.s.bytes -= 8.0 * double(it->first);
    drop.push_back(std::move(it->second));
    P.free.erase(it);
  }
}
/// Pool use within its scope; the open scopes share the buffers, the last to end frees them. Each scope has its own
/// cap: `cap` until pool_budget (on the scope's thread) sets it. The pool's cap is the smallest of the open scopes'
/// caps, so a nested scope only lowers it, and it is right again when a scope ends, in whatever order scopes on
/// different threads end. A scope ends on the thread that opened it (a local variable). verbosity >= 2
/// (Options::verbosity): the last scope to end prints the pool's peak and cap.
struct PoolScope {
  explicit PoolScope(int verbosity = 0, double cap = kNoCap) : cap_(cap), verbosity_(verbosity), prev_(pool_current()) {
    std::vector<std::vector<double>> over;  // freed outside the lock
    Pool& P = pool();
    std::lock_guard<std::mutex> l(P.m);
    if (P.open.empty()) P.s = PoolStats{};
    P.open.push_back(this);
    P.s.cap = std::min(P.s.cap, cap_);
    pool_trim_locked(P, P.s.cap, over);
    pool_current() = this;
  }
  ~PoolScope() {
    std::multimap<std::size_t, std::vector<double>> drop;  // freed outside the lock
    std::vector<std::vector<double>> over;
    Pool& P = pool();
    std::unique_lock<std::mutex> l(P.m);
    P.open.erase(std::find(P.open.begin(), P.open.end(), this));
    P.s.cap = cap_of_open(P);
    const bool last = P.open.empty();
    if (last) drop.swap(P.free), P.s.bytes = 0;
    else pool_trim_locked(P, P.s.cap, over);
    const PoolStats s = P.s;
    l.unlock();
    pool_current() = prev_;
    if (last && verbosity_ >= 2 && std::uncaught_exceptions() == 0) {
      if (s.cap_min < kNoCap)
        std::printf("     post-HF tape pool: peak %.1f MB, cap %.1f MB (half of what memory_mb leaves)\n", s.peak / 1048576.0,
                    s.cap_min / 1048576.0);
      else
        std::printf("     post-HF tape pool: peak %.1f MB, no cap\n", s.peak / 1048576.0);
    }
  }
  PoolScope(const PoolScope&) = delete;
  PoolScope& operator=(const PoolScope&) = delete;
  /// the smallest cap of the open scopes (lock held; kNoCap: none open)
  static double cap_of_open(const Pool& P) {
    double c = kNoCap;
    for (const PoolScope* q : P.open) c = std::min(c, q->cap_);
    return c;
  }

 private:
  friend void pool_budget(double, double);
  mutable double cap_;  // pool_budget sets it, also for a const scope
  int verbosity_;
  PoolScope* prev_;  // this thread's innermost scope before this one
};
/// Counts the pool against memory_mb: caps the pooled bytes at half of what `memory_bytes` (Options::memory_mb in
/// bytes) leaves after `held_bytes` (what the caller keeps: integral blocks, amplitudes, denominators); the other half
/// is for the tape's live intermediates. Sets the cap of this thread's innermost PoolScope (until it ends; no scope open
/// on this thread: nothing) and frees what is over the pool's cap.
// shortcut: half and half is a guess, the live intermediates are not measured; it bounds the pool, it does not
// guarantee the whole run fits memory_mb (the SCF's own holdings are not counted either)
inline void pool_budget(double memory_bytes, double held_bytes) {
  std::vector<std::vector<double>> drop;
  const PoolScope* const sc = pool_current();
  if (!sc) return;
  Pool& P = pool();
  std::lock_guard<std::mutex> l(P.m);
  sc->cap_ = std::max(0.0, memory_bytes - held_bytes) / 2;
  P.s.cap_min = std::min(P.s.cap_min, sc->cap_);
  P.s.cap = PoolScope::cap_of_open(P);
  pool_trim_locked(P, P.s.cap, drop);
}
/// frees pooled buffers until at most `bytes` stay pooled (the cap is unchanged)
inline void pool_trim(double bytes = 0) {
  std::vector<std::vector<double>> drop;
  Pool& P = pool();
  std::lock_guard<std::mutex> l(P.m);
  pool_trim_locked(P, bytes, drop);
}
inline PoolStats pool_stats() {
  std::lock_guard<std::mutex> l(pool().m);
  return pool().s;
}
/// n doubles, a recycled buffer of that size when the pool has one; zero = false: its old contents are left (for an
/// output that is written whole)
inline std::vector<double> take(std::size_t n, bool zero = true) {
  if (n >= kPoolMin) {
    Pool& P = pool();
    std::unique_lock<std::mutex> l(P.m);
    const auto it = P.free.find(n);
    if (it != P.free.end()) {
      std::vector<double> x = std::move(it->second);
      P.free.erase(it);
      P.s.bytes -= 8.0 * double(n);
      l.unlock();
      if (zero) std::fill(x.begin(), x.end(), 0.0);
      return x;
    }
  }
  return std::vector<double>(n, 0.0);
}
/// hand a buffer that is no longer needed to the pool (inside a PoolScope and within the cap; otherwise it is freed)
inline void give(std::vector<double>&& x) {
  if (x.capacity() < kPoolMin) return;
  std::vector<double> drop = std::move(x);
  Pool& P = pool();
  std::lock_guard<std::mutex> l(P.m);
  const double b = 8.0 * double(drop.size());
  if (!P.open.empty() && drop.size() >= kPoolMin && P.s.bytes + b <= P.s.cap) {
    P.s.bytes += b, P.s.peak = std::max(P.s.peak, P.s.bytes);
    P.free.emplace(drop.size(), std::move(drop));
  }
}
/// a copy of x in a buffer from take()
inline std::vector<double> copy_of(const std::vector<double>& x) {
  std::vector<double> y = take(x.size(), false);
  std::copy(x.begin(), x.end(), y.begin());
  return y;
}

inline Tensor make(std::vector<std::size_t> dim, double v = 0.0) {
  std::size_t n = 1;
  for (auto x : dim) n *= x;
  Tensor t{std::move(dim), take(n)};
  if (v != 0.0) std::fill(t.d.begin(), t.d.end(), v);
  return t;
}

/// x *= a and y += a x, threaded for large vectors; one exception guard per chunk of kElemChunk elements.
inline constexpr std::ptrdiff_t kElemChunk = 32768;
inline void scale(std::vector<double>& x, double a) {
  if (a == 1.0) return;
  double* p = x.data();
  const std::ptrdiff_t n = (std::ptrdiff_t)x.size();
  OmpExceptions ex;
#pragma omp parallel for schedule(static) if (n >= 262144)
  for (std::ptrdiff_t c = 0; c < (n + kElemChunk - 1) / kElemChunk; ++c) ex.run([&] {
    omp_fault_point(9);
    const std::ptrdiff_t hi = std::min(n, (c + 1) * kElemChunk);
    for (std::ptrdiff_t i = c * kElemChunk; i < hi; ++i) p[i] *= a;
  });
  ex.rethrow();
}
inline void axpy(double a, const std::vector<double>& x, std::vector<double>& y) {
  const double* px = x.data();
  double* py = y.data();
  const std::ptrdiff_t n = (std::ptrdiff_t)y.size();
  OmpExceptions ex;
#pragma omp parallel for schedule(static) if (n >= 262144)
  for (std::ptrdiff_t c = 0; c < (n + kElemChunk - 1) / kElemChunk; ++c) ex.run([&] {
    omp_fault_point(9);
    const std::ptrdiff_t hi = std::min(n, (c + 1) * kElemChunk);
    for (std::ptrdiff_t i = c * kElemChunk; i < hi; ++i) py[i] += a * px[i];
  });
  ex.rethrow();
}

/// Result C with axes in the order `to`; `from` labels the axes of A. C(to) = A(from).
// shortcut: tiles only between the input's last axis and the output's last axis, the other axes are walked in output
// order, upgrade with fully blocked transposes when permutations show in a profile again
inline Tensor permute(const Tensor& A, const std::string& from, const std::string& to) {
  if (from == to) return A;
  Timer tm("tn_permute");
  const std::size_t r = from.size();
  if (to.size() != r || r > 8) throw std::logic_error("tn::permute: rank mismatch");
  std::vector<std::size_t> stride(r, 1), cs(r), dim(r);
  for (std::size_t k = r; k-- > 1;) stride[k - 1] = stride[k] * A.dim[k];
  for (std::size_t k = 0; k < r; ++k) {
    const auto p = from.find(to[k]);
    if (p == std::string::npos) throw std::logic_error("tn::permute: label mismatch");
    cs[k] = stride[p];
    dim[k] = A.dim[p];
  }
  Tensor C;
  C.dim = dim;
  C.d = take(A.d.size(), false);
  const std::size_t n = C.d.size();
  if (n == 0) return C;
  const std::size_t last = dim[r - 1], ls = cs[r - 1];
  if (reference_kernels) {
    std::vector<std::size_t> idx(r, 0);
    std::size_t off = 0;
    for (std::size_t o = 0; o < n; o += last) {
      for (std::size_t j = 0; j < last; ++j) C.d[o + j] = A.d[off + j * ls];
      for (std::size_t k = r - 1; k-- > 0;) {
        off += cs[k];
        if (++idx[k] < dim[k]) break;
        off -= cs[k] * dim[k];
        idx[k] = 0;
      }
    }
    return C;
  }
  const double* a = A.d.data();
  double* c = C.d.data();
  if (ls != 1) {
    // the input's last axis (output position q) is not the output's last: for each value of the other axes a 2-D
    // transpose between the two, in tiles of 16 x 16, so that every cache line read or written is used whole (the
    // slab loop below reads one element per cache line in that case)
    std::size_t q = 0;
    while (to[q] != from[r - 1]) ++q;
    std::size_t os[8], ax[8], na = 0, outer = 1;
    os[r - 1] = 1;
    for (std::size_t k = r - 1; k-- > 0;) os[k] = os[k + 1] * dim[k + 1];
    for (std::size_t k = 0; k + 1 < r; ++k)
      if (k != q) ax[na++] = k, outer *= dim[k];
    constexpr std::size_t T = 16;
    const std::size_t nx = dim[r - 1], ny = dim[q], nty = (ny + T - 1) / T, oq = os[q];
    OmpExceptions ex;
#pragma omp parallel for schedule(static) if (n >= 262144)
    for (std::ptrdiff_t w = 0; w < (std::ptrdiff_t)(outer * nty); ++w) ex.run([&] {
      omp_fault_point(10);
      std::size_t rest = (std::size_t)w / nty, bi = 0, bo = 0;
      for (std::size_t k = na; k-- > 0;) {
        const std::size_t x = rest % dim[ax[k]];
        rest /= dim[ax[k]];
        bi += x * cs[ax[k]], bo += x * os[ax[k]];
      }
      const std::size_t y0 = ((std::size_t)w % nty) * T, y1 = std::min(ny, y0 + T);
      for (std::size_t x0 = 0; x0 < nx; x0 += T) {
        const std::size_t x1 = std::min(nx, x0 + T);
        for (std::size_t y = y0; y < y1; ++y) {
          const double* src = a + bi + y;
          double* dst = c + bo + y * oq;
          for (std::size_t x = x0; x < x1; ++x) dst[x] = src[x * ls];
        }
      }
    });
    ex.rethrow();
    return C;
  }
  // one slab per value of the first output axis; inside it an odometer over the axes between the first and the last
  const std::size_t slab = n / dim[0];
  OmpExceptions ex;
#pragma omp parallel for schedule(static) if (n >= 262144 && dim[0] > 1)
  for (std::ptrdiff_t s = 0; s < (std::ptrdiff_t)dim[0]; ++s) ex.run([&] {
    omp_fault_point(10);
    std::size_t idx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    std::size_t off = (std::size_t)s * cs[0];
    const std::size_t o0 = (std::size_t)s * slab;
    for (std::size_t o = o0; o < o0 + slab; o += last) {
      if (ls == 1) std::copy(a + off, a + off + last, c + o);
      else
        for (std::size_t j = 0; j < last; ++j) c[o + j] = a[off + j * ls];
      for (std::size_t k = r - 1; k-- > 1;) {
        off += cs[k];
        if (++idx[k] < dim[k]) break;
        off -= cs[k] * dim[k];
        idx[k] = 0;
      }
    }
  });
  ex.rethrow();
  return C;
}

/// The first version: both operands and the result are permuted copies, one gemm in between.
inline Tensor einsum_reference(const std::string& spec, const Tensor& A, const Tensor* B, double alpha) {
  const auto arrow = spec.find("->");
  const std::string sc = spec.substr(arrow + 2);
  Tensor C;
  if (!B) {
    C = permute(A, spec.substr(0, arrow), sc);
  } else {
    const auto comma = spec.find(',');
    const std::string sa = spec.substr(0, comma), sb = spec.substr(comma + 1, arrow - comma - 1);
    std::string fa, fb, k;
    for (char ch : sa) {
      const bool inb = sb.find(ch) != std::string::npos, inc = sc.find(ch) != std::string::npos;
      if (inb && inc) throw std::logic_error("tn::einsum: batch label in " + spec);
      if (inc) fa += ch;
      else if (inb) k += ch;
      else throw std::logic_error("tn::einsum: summed label in " + spec);
    }
    for (char ch : sb)
      if (sc.find(ch) != std::string::npos) fb += ch;
      else if (sa.find(ch) == std::string::npos) throw std::logic_error("tn::einsum: summed label in " + spec);
    if (fa.size() + fb.size() != sc.size()) throw std::logic_error("tn::einsum: output labels in " + spec);
    auto dimof = [&](char ch) { const auto p = sa.find(ch); return p != std::string::npos ? A.dim[p] : B->dim[sb.find(ch)]; };
    std::size_t m = 1, kk = 1, n = 1;
    for (char ch : fa) m *= dimof(ch);
    for (char ch : k) kk *= dimof(ch);
    for (char ch : fb) n *= dimof(ch);
    Matrix Am, Bm;
    Am.rows = m, Am.cols = kk, Am.a = permute(A, sa, fa + k).d;
    Bm.rows = kk, Bm.cols = n, Bm.a = permute(*B, sb, k + fb).d;
    Matrix Cm;
    {
      Timer tm("tn_gemm");
      Cm = la::gemm(Am, false, Bm, false);
    }
    for (char ch : fa) C.dim.push_back(dimof(ch));
    for (char ch : fb) C.dim.push_back(dimof(ch));
    C.d = std::move(Cm.a);
    C = permute(C, fa + fb, sc);
  }
  if (alpha != 1.0)
    for (double& x : C.d) x *= alpha;
  return C;
}

/// alpha * einsum("<a>,<b>-><c>", A, B); with B == nullptr a plain permutation "<a>-><c>". Every label is a free
/// label of one operand (in the output) or contracted between both; no label is shared by both operands and the output.
/// One dgemm. An operand that already is a matrix [free][contracted] or [contracted][free] goes into it as it is
/// (transposition flag), the result is written in place when the output order is that of the product; of the two
/// operand orders and the two orders of the contracted labels the one that copies the fewest elements is taken.
inline Tensor einsum(const std::string& spec, const Tensor& A, const Tensor* B, double alpha) {
  if (reference_kernels) return einsum_reference(spec, A, B, alpha);
  const auto arrow = spec.find("->");
  const std::string sc = spec.substr(arrow + 2);
  if (!B) {
    Tensor C = permute(A, spec.substr(0, arrow), sc);
    scale(C.d, alpha);
    return C;
  }
  const auto comma = spec.find(',');
  const std::string sa = spec.substr(0, comma), sb = spec.substr(comma + 1, arrow - comma - 1);
  std::string fa, fb, ka, kb;  // free labels of A and B, contracted labels in the order of A and of B
  for (char ch : sa) {
    const bool inb = sb.find(ch) != std::string::npos, inc = sc.find(ch) != std::string::npos;
    if (inb && inc) throw std::logic_error("tn::einsum: batch label in " + spec);
    if (inc) fa += ch;
    else if (inb) ka += ch;
    else throw std::logic_error("tn::einsum: summed label in " + spec);
  }
  for (char ch : sb)
    if (sc.find(ch) != std::string::npos) fb += ch;
    else if (sa.find(ch) == std::string::npos) throw std::logic_error("tn::einsum: summed label in " + spec);
    else kb += ch;
  if (fa.size() + fb.size() != sc.size()) throw std::logic_error("tn::einsum: output labels in " + spec);
  auto dimof = [&](char ch) { const auto p = sa.find(ch); return p != std::string::npos ? A.dim[p] : B->dim[sb.find(ch)]; };
  auto count = [&](const std::string& s) {
    std::size_t x = 1;
    for (char ch : s) x *= dimof(ch);
    return x;
  };
  const std::size_t na = count(fa), nb = count(fb), kk = count(ka);
  // a plan: rows from X (A, or B if swap), columns from the other operand, contracted labels in the order k
  struct Plan {
    bool swap;
    const std::string* k;
    std::size_t cost;  // elements copied by permutations
  };
  auto cost_of = [&](bool swap, const std::string& k) {
    const std::string &sx = swap ? sb : sa, &sy = swap ? sa : sb, &fx = swap ? fb : fa, &fy = swap ? fa : fb;
    std::size_t c = 0;
    if (sx != fx + k && sx != k + fx) c += (swap ? B->d.size() : A.d.size());
    if (sy != k + fy && sy != fy + k) c += (swap ? A.d.size() : B->d.size());
    if (sc != fx + fy) c += na * nb;
    return c;
  };
  Plan best{false, &ka, cost_of(false, ka)};
  for (const Plan& p : {Plan{false, &kb, 0}, Plan{true, &ka, 0}, Plan{true, &kb, 0}}) {
    const std::size_t c = cost_of(p.swap, *p.k);
    if (c < best.cost) best = {p.swap, p.k, c};
  }
  const Tensor &X = best.swap ? *B : A, &Y = best.swap ? A : *B;
  const std::string &sx = best.swap ? sb : sa, &sy = best.swap ? sa : sb, &fx = best.swap ? fb : fa, &fy = best.swap ? fa : fb;
  const std::string& k = *best.k;
  const std::size_t m = best.swap ? nb : na, n = best.swap ? na : nb;

  Tensor C;
  for (char ch : fx) C.dim.push_back(dimof(ch));
  for (char ch : fy) C.dim.push_back(dimof(ch));
  C.d = take(m * n, m * n * kk == 0);
  if (m * n * kk != 0) {
    Tensor xc, yc;  // permuted copies, where needed
    const double *px = X.d.data(), *py = Y.d.data();
    bool tx = false, ty = false;  // stored transposed: X as [k][fx], Y as [fy][k]
    if (sx == fx + k) tx = false;
    else if (sx == k + fx) tx = true;
    else xc = permute(X, sx, fx + k), px = xc.d.data();
    if (sy == k + fy) ty = false;
    else if (sy == fy + k) ty = true;
    else yc = permute(Y, sy, k + fy), py = yc.d.data();
    Timer tm("tn_gemm");
    cblas_dgemm(CblasRowMajor, tx ? CblasTrans : CblasNoTrans, ty ? CblasTrans : CblasNoTrans, (int)m, (int)n, (int)kk, alpha, px,
                (int)(tx ? m : kk), py, (int)(ty ? kk : n), 0.0, C.d.data(), (int)n);
    give(std::move(xc.d)), give(std::move(yc.d));
  }
  if (sc != fx + fy) {
    Tensor P = permute(C, fx + fy, sc);
    give(std::move(C.d));
    C = std::move(P);
  }
  return C;
}

// A constant tensor not held in memory: slices(k0, nk) gives the rows k0 .. k0+nk-1 of its first axis as a tensor
// [nk][...]; `batch` rows are read at a time.
struct Streamed {
  std::vector<std::size_t> dim;
  std::function<Tensor(std::size_t, std::size_t)> slices;
  std::size_t batch = 1;
  // or (slices unset) made per slice from the same slices of `base`: read() gives them either way, and
  // Tape::ein_streamed reads the base once for all constants made from it
  std::shared_ptr<const Streamed> base;
  std::function<Tensor(const Tensor&)> derive;
};
inline Tensor read(const Streamed& S, std::size_t k0, std::size_t nk) {
  return S.base ? S.derive(read(*S.base, k0, nk)) : S.slices(k0, nk);
}

// The rows k0 .. k0+nk-1 of axis `axis` of X, and their sum back into `out` (the inverse).
inline Tensor slice_axis(const Tensor& X, std::size_t axis, std::size_t k0, std::size_t nk) {
  std::size_t outer = 1, inner = 1;
  for (std::size_t d = 0; d < axis; ++d) outer *= X.dim[d];
  for (std::size_t d = axis + 1; d < X.dim.size(); ++d) inner *= X.dim[d];
  std::vector<std::size_t> dim = X.dim;
  dim[axis] = nk;
  Tensor Y = make(dim);
  for (std::size_t o = 0; o < outer; ++o)
    std::copy_n(X.d.data() + (o * X.dim[axis] + k0) * inner, nk * inner, Y.d.data() + o * nk * inner);
  return Y;
}
inline void add_axis(Tensor& out, std::size_t axis, std::size_t k0, const Tensor& part) {
  std::size_t outer = 1, inner = 1;
  for (std::size_t d = 0; d < axis; ++d) outer *= out.dim[d];
  for (std::size_t d = axis + 1; d < out.dim.size(); ++d) inner *= out.dim[d];
  const std::size_t nk = part.dim[axis];
  for (std::size_t o = 0; o < outer; ++o) {
    const double* s = part.d.data() + o * nk * inner;
    double* d = out.d.data() + (o * out.dim[axis] + k0) * inner;
    for (std::size_t m = 0; m < nk * inner; ++m) d[m] += s[m];
  }
}

// einsum(spec, C, X) for a streamed C, one batch of its first axis at a time: the batch's share of X (if X carries
// that index) and of the output (if the output carries it, else the shares are summed).
// its output (zero) for C of shape cdim, and the share of the batch Ck (rows k0.. of C) added into it
inline Tensor streamed_out(const std::string& spec, const std::vector<std::size_t>& cdim, const Tensor& X) {
  const std::size_t comma = spec.find(','), arrow = spec.find("->");
  const std::string sa = spec.substr(0, comma), sb = spec.substr(comma + 1, arrow - comma - 1), sc = spec.substr(arrow + 2);
  std::vector<std::size_t> od;
  for (char L : sc) od.push_back(sa.find(L) != std::string::npos ? cdim[sa.find(L)] : X.dim[sb.find(L)]);
  return make(od);
}
inline void streamed_add(const std::string& spec, const Tensor& Ck, std::size_t k0, const Tensor& X, Tensor& out) {
  const std::size_t comma = spec.find(','), arrow = spec.find("->");
  const std::string sb = spec.substr(comma + 1, arrow - comma - 1), sc = spec.substr(arrow + 2);
  const std::size_t xa = sb.find(spec[0]), oa = sc.find(spec[0]), nk = Ck.dim[0];
  Tensor Xk;
  if (xa != std::string::npos) Xk = slice_axis(X, xa, k0, nk);
  const Tensor part = einsum(spec, Ck, xa != std::string::npos ? &Xk : &X, 1.0);
  if (oa == std::string::npos) axpy(1.0, part.d, out.d);
  else add_axis(out, oa, k0, part);
}
inline Tensor streamed_einsum(const std::string& spec, const Streamed& C, const Tensor& X) {
  Timer tm("tn_streamed");
  Tensor out = streamed_out(spec, C.dim, X);
  for (std::size_t k0 = 0; k0 < C.dim[0]; k0 += C.batch) {
    const std::size_t nk = std::min(C.batch, C.dim[0] - k0);
    streamed_add(spec, read(C, k0, nk), k0, X, out);
  }
  return out;
}

/// Values of every intermediate and the recorded operations; backward() fills g with d(out)/d(var) for the leaves
/// (variables made by leaf() / stream_leaf()). The gradient of an operation's result is given back as soon as that
/// operation's backward step has used it (it is complete then: only operations recorded later read the result), so
/// after backward() g of every non-leaf variable is empty.
struct Tape {
  struct Op {
    std::string spec;
    int a, b, out;
    double alpha;
    std::vector<std::pair<int, double>> terms;  // non-empty: out = sum coef * v[var]
    std::function<Tensor(const Tensor&)> adjoint;  // set: out = F(v[a]) for a linear F (lin), g[a] += F^T(g[out])
    std::function<void(Tape&)> custom;              // set: the whole backward step of this op (ein_streamed)
    std::vector<int> outs;                          // custom: its results
  };
  std::vector<Tensor> v, g;
  std::vector<char> nograd;  // leaves whose derivative is not wanted (the integrals)
  // set by backward(): the variable depends on a leaf whose derivative is wanted. Results of operations on the integrals
  // alone (permuted or combined copies of them) are not, and their derivatives are not formed (the spin-blocked
  // residual has many such copies; their derivatives were outer products of o v^3 in every Lambda iteration)
  std::vector<char> live;
  std::map<int, std::shared_ptr<const Streamed>> streamed;  // constants not in memory (v[id] empty), see stream_leaf
  std::vector<Op> ops;

  int leaf(Tensor t, bool grad = true) {
    v.push_back(std::move(t));
    nograd.resize(v.size(), 0);
    nograd.back() = !grad;
    return static_cast<int>(v.size()) - 1;
  }
  /// bytes of the values held (every variable; after the constants are loaded: the integral blocks in memory)
  double bytes() const {
    double b = 0;
    for (const Tensor& x : v) b += 8.0 * double(x.d.size());
    return b;
  }
  /// forget everything recorded after the first `base` variables (the constants)
  void reset(std::size_t base) {
    for (std::size_t k = base; k < v.size(); ++k) give(std::move(v[k].d));
    v.resize(base);
    nograd.resize(base);
    ops.clear();
    for (Tensor& x : g) give(std::move(x.d));
    g.clear();
    frozen_nograd_.clear();
  }
  /// A constant read in slices of its first axis instead of held (integrals on disk): ein() with it as one operand
  /// streams it (streamed_einsum) and records a lin node whose adjoint streams it again. No perm() of it.
  int stream_leaf(std::shared_ptr<const Streamed> s) {
    const int id = leaf(Tensor{}, false);
    streamed[id] = std::move(s);
    return id;
  }
  int ein(const std::string& spec, int a, int b, double alpha = 1.0) {
    recording();
    if (streamed.count(a) || (b >= 0 && streamed.count(b))) {
      if (b < 0 || (streamed.count(a) && streamed.count(b))) throw std::logic_error("tn::Tape::ein: unsupported use of a streamed constant");
      const std::size_t comma = spec.find(','), arrow = spec.find("->");
      std::string sa = spec.substr(0, comma), sb = spec.substr(comma + 1, arrow - comma - 1);
      const std::string sc = spec.substr(arrow + 2);
      int s = a, x = b;
      if (!streamed.count(a)) std::swap(sa, sb), s = b, x = a;  // the streamed operand first
      const std::string fwd = sa + "," + sb + "->" + sc, adj = sa + "," + sc + "->" + sb;
      const std::shared_ptr<const Streamed> S = streamed.at(s);
      auto scaled = [alpha](Tensor t) {
        if (alpha != 1.0) scale(t.d, alpha);
        return t;
      };
      return lin(x, [S, fwd, scaled](const Tensor& X) { return scaled(streamed_einsum(fwd, *S, X)); },
                 [S, adj, scaled](const Tensor& G) { return scaled(streamed_einsum(adj, *S, G)); });
    }
    Tensor c = tn::einsum(spec, v[a], b >= 0 ? &v[b] : nullptr, alpha);
    const int o = leaf(std::move(c), true);
    ops.push_back({spec, a, b, o, alpha, {}, {}, {}, {}});
    return o;
  }
  int perm(const std::string& spec, int a, double alpha = 1.0) { return ein(spec, a, -1, alpha); }
  /// out = F(v[a]) for a linear map F given as a function (for operands that are not tensors in memory, e.g. integrals
  /// read from disk); `adjoint` is F^T for the backward pass (F itself when F is symmetric).
  int lin(int a, const std::function<Tensor(const Tensor&)>& F, std::function<Tensor(const Tensor&)> adjoint) {
    recording();
    const int o = leaf(F(v[a]), true);
    ops.push_back({"", a, -1, o, 1.0, {}, std::move(adjoint), {}, {}});
    return o;
  }
  struct StreamTerm {
    int c;             // a constant, streamed or in memory
    std::string spec;  // "c,x->out", c first
    int x;
  };
  /// ein(spec, c, x) for each term. The streamed constants among them must share one base stream (Streamed::base);
  /// their terms are done in one pass through it, forward and adjoint, so each batch is read once for all of them.
  std::vector<int> ein_streamed(const std::vector<StreamTerm>& terms) {
    recording();
    std::vector<int> out(terms.size());
    std::vector<std::size_t> grp;
    std::shared_ptr<const Streamed> root;
    for (std::size_t t = 0; t < terms.size(); ++t) {
      if (!streamed.count(terms[t].c)) {
        out[t] = ein(terms[t].spec, terms[t].c, terms[t].x);
        continue;
      }
      std::shared_ptr<const Streamed> r = streamed.at(terms[t].c);
      while (r->base) r = r->base;
      if (root && r != root) throw std::logic_error("tn::Tape::ein_streamed: streamed constants of different streams");
      root = r;
      grp.push_back(t);
    }
    if (grp.empty()) return out;
    // one pass over the root's batches for the contractions spec[w](C[w], X[w]) added into res[w]; per batch every
    // derived constant is made once
    auto pass = [root](const std::vector<const Streamed*>& C, const std::vector<std::string>& spec,
                       const std::vector<const Tensor*>& X, std::vector<Tensor>& res) {
      Timer timer("tn_streamed");
      for (std::size_t k0 = 0; k0 < root->dim[0]; k0 += root->batch) {
        const std::size_t nk = std::min(root->batch, root->dim[0] - k0);
        std::map<const Streamed*, Tensor> made;
        made[root.get()] = read(*root, k0, nk);
        std::function<const Tensor&(const Streamed*)> get = [&](const Streamed* S) -> const Tensor& {
          auto it = made.find(S);
          if (it != made.end()) return it->second;
          Tensor d = S->derive(get(S->base.get()));
          return made[S] = std::move(d);
        };
        for (std::size_t w = 0; w < C.size(); ++w) streamed_add(spec[w], get(C[w]), k0, *X[w], res[w]);
      }
    };
    std::vector<const Streamed*> C;
    std::vector<std::string> spec;
    std::vector<const Tensor*> X;
    std::vector<int> xs;
    std::vector<Tensor> res;
    for (std::size_t t : grp) {
      C.push_back(streamed.at(terms[t].c).get());
      spec.push_back(terms[t].spec);
      X.push_back(&v[terms[t].x]);
      xs.push_back(terms[t].x);
      res.push_back(streamed_out(terms[t].spec, C.back()->dim, v[terms[t].x]));
    }
    pass(C, spec, X, res);
    std::vector<int> outs;
    for (std::size_t w = 0; w < grp.size(); ++w) outs.push_back(out[grp[w]] = leaf(std::move(res[w]), true));
    // backward: g[x] += the adjoint contraction with g[out], again in one pass
    std::vector<std::shared_ptr<const Streamed>> keep;  // the Streamed pointers above stay valid with the op
    for (std::size_t t : grp) keep.push_back(streamed.at(terms[t].c));
    ops.push_back({"", -1, -1, -1, 1.0, {}, {}, [keep, spec, xs, outs, pass](Tape& T) {
      std::vector<const Streamed*> Ca;
      std::vector<std::string> sa;
      std::vector<const Tensor*> G;
      std::vector<int> to;
      std::vector<Tensor> r;
      for (std::size_t w = 0; w < keep.size(); ++w) {
        if (T.g[outs[w]].d.empty() || T.nograd[xs[w]]) continue;
        const std::string& s = spec[w];
        const std::size_t comma = s.find(','), arrow = s.find("->");
        sa.push_back(s.substr(0, comma) + "," + s.substr(arrow + 2) + "->" + s.substr(comma + 1, arrow - comma - 1));
        Ca.push_back(keep[w].get());
        G.push_back(&T.g[outs[w]]);
        to.push_back(xs[w]);
        r.push_back(streamed_out(sa.back(), keep[w]->dim, T.g[outs[w]]));
      }
      if (!Ca.empty()) {
        pass(Ca, sa, G, r);
        for (std::size_t w = 0; w < r.size(); ++w) T.acc(to[w], std::move(r[w]));
      }
      for (int o : outs) T.release_grad(o);  // complete and used: nothing reads it again
    }, outs});
    return out;
  }
  int add(std::initializer_list<std::pair<int, double>> terms) { return sum(std::vector<std::pair<int, double>>(terms)); }
  /// add() for a list made at run time (at least one term)
  int sum(const std::vector<std::pair<int, double>>& terms) {
    recording();
    Timer tm("tn_add");
    Tensor c;
    if (reference_kernels) {
      c = make(v[terms.begin()->first].dim);
      for (const auto& [var, coef] : terms) {
        if (v[var].d.size() != c.d.size()) throw std::logic_error("tn::Tape::add: shape mismatch");
        for (std::size_t i = 0; i < c.d.size(); ++i) c.d[i] += coef * v[var].d[i];
      }
    } else {
      bool first = true;
      for (const auto& [var, coef] : terms) {
        if (first) {
          c.dim = v[var].dim, c.d = copy_of(v[var].d);  // the first term is copied, not added to zeros
          scale(c.d, coef);
          first = false;
          continue;
        }
        if (v[var].d.size() != c.d.size()) throw std::logic_error("tn::Tape::add: shape mismatch");
        axpy(coef, v[var].d, c.d);
      }
    }
    const int o = leaf(std::move(c), true);
    ops.push_back({"", -1, -1, o, 1.0, terms, {}, {}, {}});
    return o;
  }

  /// g[var] += t (in backward)
  void acc(int var, Tensor&& t) {
    if (nograd[var] || !live[var]) return;
    if (g[var].d.empty()) g[var] = std::move(t);
    else if (reference_kernels) for (std::size_t i = 0; i < t.d.size(); ++i) g[var].d[i] += t.d[i];
    else axpy(1.0, t.d, g[var].d), give(std::move(t.d));
  }
  /// Gives back the values of operation results that no backward step reads, for a tape whose recording is finished
  /// and that is only differentiated from now on (the Lambda iterations and the density pass hold every intermediate
  /// of the last residual). backward() reads values only in two-operand contractions, the one operand's value for the
  /// other's gradient; a result used only in sums, permutations, linear maps and streamed contractions, or only with
  /// operands that never get a gradient (the multipliers, the integrals), is not read again. Leaves keep their values.
  /// Until reset(): no more recording, and no leaf's nograd may be switched off (both throw std::logic_error).
  /// Returns the bytes given back.
  double release_unread_values() {
    mark_live();
    std::vector<char> result(v.size(), 0), read(v.size(), 0);
    for (const Op& op : ops) {
      if (op.custom) {
        for (int o : op.outs) result[o] = 1;
        continue;
      }
      result[op.out] = 1;
      if (!op.terms.empty() || op.adjoint || op.b < 0) continue;
      if (!nograd[op.a] && live[op.a]) read[op.b] = 1;  // g[a] += go (x) v[b]
      if (!nograd[op.b] && live[op.b]) read[op.a] = 1;  // g[b] += v[a] (x) go
    }
    double freed = 0;
    for (std::size_t k = 0; k < v.size(); ++k)
      if (result[k] && !read[k] && !v[k].d.empty()) {
        freed += 8.0 * double(v[k].d.size());
        give(std::move(v[k].d));
        v[k].d = std::vector<double>();  // also when it was too small for the pool
      }
    frozen_nograd_ = nograd;
    return freed;
  }
  /// gives back the gradient of `var` (in backward, once its last reader is done)
  void release_grad(int var) {
    give(std::move(g[var].d));
    g[var] = Tensor{};
  }
  /// `out` must be a scalar. Afterwards g holds the gradients of the leaves only (see the struct).
  void backward(int out) {
    Timer tm("tn_backward");  // its exclusive time: the sums of gradients
    for (Tensor& x : g) give(std::move(x.d));
    g.assign(v.size(), Tensor{});
    g[out] = make({}, 1.0);
    for (std::size_t k = 0; k < frozen_nograd_.size(); ++k)
      if (frozen_nograd_[k] && !nograd[k])
        throw std::logic_error("tn::Tape::backward: a leaf's derivative switched on after release_unread_values");
    mark_live();
    // ops in reverse order: when op n is reached every reader of its result (all recorded after it) has added to
    // g[op.out], and op n is the last to read it; it is given back right after, which bounds the gradients held at once
    // by those of the results not yet reached instead of all of them (the Lambda iterations' peak)
    for (std::size_t n = ops.size(); n-- > 0;) {
      const Op& op = ops[n];
      if (op.custom) {
        op.custom(*this);  // gives back its results' gradients itself
        continue;
      }
      if (g[op.out].d.empty()) continue;
      backward_step(op);
      release_grad(op.out);
    }
  }

 private:
  std::vector<char> frozen_nograd_;  // nograd when release_unread_values ran (empty: it did not since reset)
  void recording() const {
    if (!frozen_nograd_.empty()) throw std::logic_error("tn::Tape: recording after release_unread_values");
  }
  /// live from nograd: a leaf is live when its derivative is wanted, a result when one of its inputs is live
  void mark_live() {
    live.assign(v.size(), 0);
    for (std::size_t k = 0; k < v.size(); ++k) live[k] = !nograd[k];
    for (const Op& op : ops) {  // in recording order
      if (op.custom || op.out < 0) continue;
      bool any = false;
      for (const auto& [var, coef] : op.terms) any = any || live[var];
      if (op.terms.empty()) any = live[op.a] || (op.b >= 0 && live[op.b]);
      live[op.out] = any;
    }
  }
  /// the adjoint of one recorded operation (not a custom one): g[inputs] += ... g[op.out]
  void backward_step(const Op& op) {
    const Tensor& go = g[op.out];
    if (!op.terms.empty()) {
      for (const auto& [var, coef] : op.terms) {
        if (reference_kernels) {
          Tensor t = go;
          for (double& x : t.d) x *= coef;
          acc(var, std::move(t));
        } else if (!nograd[var] && live[var]) {  // no temporary: the scaled gradient goes straight into g[var]
          if (g[var].d.empty()) g[var].dim = go.dim, g[var].d = copy_of(go.d), scale(g[var].d, coef);
          else axpy(coef, go.d, g[var].d);
        }
      }
      return;
    }
    if (op.adjoint) {
      if (!nograd[op.a] && live[op.a]) acc(op.a, op.adjoint(go));
      return;
    }
    const auto arrow = op.spec.find("->");
    const std::string sc = op.spec.substr(arrow + 2);
    if (op.b < 0) {
      if (live[op.a]) acc(op.a, tn::einsum(sc + "->" + op.spec.substr(0, arrow), go, nullptr, op.alpha));
      return;
    }
    const auto comma = op.spec.find(',');
    const std::string sa = op.spec.substr(0, comma), sb = op.spec.substr(comma + 1, arrow - comma - 1);
    if (!nograd[op.a] && live[op.a]) acc(op.a, tn::einsum(sc + "," + sb + "->" + sa, go, &held(op.b), op.alpha));
    if (!nograd[op.b] && live[op.b]) acc(op.b, tn::einsum(sa + "," + sc + "->" + sb, held(op.a), &go, op.alpha));
  }
  /// v[k] for a backward step; throws when it was given back (release_unread_values and this step disagree on what
  /// backward reads: a missing value would otherwise be read as an empty buffer)
  const Tensor& held(int k) const {
    std::size_t n = 1;
    for (std::size_t x : v[k].dim) n *= x;
    if (v[k].d.size() != n) throw std::logic_error("tn::Tape::backward: reads a value given back by release_unread_values");
    return v[k];
  }
};

}  // namespace dusk::tn
