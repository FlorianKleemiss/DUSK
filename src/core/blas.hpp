#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

#if defined(DUSK_BLAS_MKL)
#include <mkl.h>
#define DUSK_LAPACK(name) name##_
namespace dusk::blas {
/// Thread count of the calling thread only; returns the value to hand back to restore it.
inline int set_num_threads_local(int n) { return mkl_set_num_threads_local(n); }
inline void set_num_threads(int n) { mkl_set_num_threads(n); }
}  // namespace dusk::blas
#elif defined(DUSK_BLAS_ACCELERATE)
#include <Accelerate/Accelerate.h>
#define DUSK_LAPACK(name) name##_
namespace dusk::blas {
// shortcut: Accelerate's thread count is left alone (never built or timed on macOS), revisit with the first macOS timing
inline int set_num_threads_local(int) { return 0; }
inline void set_num_threads(int) {}
}  // namespace dusk::blas
#else
#include <cblas.h>
#include <lapack.h>
#include <mutex>
#define DUSK_LAPACK(name) LAPACK_##name  // lapack.h's macros append the hidden string lengths
#include <omp.h>
#if defined(DUSK_OPENBLAS_THREADS)  // configure check: openblas_get_num_threads links (any OpenBLAS)
namespace dusk::blas {
// OpenBLAS's count is one global (openblas_set_num_threads_local, 0.3.27+, is no more local), and the setter is not
// thread-safe (heap corruption when a team calls it at once); inside a parallel region OpenBLAS runs on the calling thread
// anyway (both builds check omp_in_parallel): a no-op there, and for the 0 such a call returned.
inline int set_num_threads_local(int n) {
  if (n <= 0 || omp_in_parallel()) return 0;
  static std::mutex one;  // several SCFs in one process, each on a thread of its own (dusk/path.hpp)
  const std::lock_guard<std::mutex> lock(one);
  const int old = openblas_get_num_threads();
  if (old != n) openblas_set_num_threads(n);
  return old;
}
inline void set_num_threads(int n) { openblas_set_num_threads(n); }
}  // namespace dusk::blas
#else  // a cblas without OpenBLAS's thread functions: its threads are left alone
namespace dusk::blas {
inline int set_num_threads_local(int) { return 0; }
inline void set_num_threads(int) {}
}  // namespace dusk::blas
#endif
#if defined(DUSK_OPENBLAS_CALLBACK)  // configure check: openblas_set_threads_callback_function (OpenBLAS 0.3.27+)
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <thread>
namespace dusk::blas::detail {
// The pthreads build of OpenBLAS keeps its own pool next to libgomp's. Each side's idle threads spin after their work
// (libgomp ~ms, OpenBLAS with sched_yield), so a threaded BLAS call between two of DUSK's OpenMP regions waits for cpus
// held by spinning OpenMP threads and the other way round: 16 threads on 16 cpus, 300 rounds of a small region plus a
// 300^3 dgemm took 19-25 s, 0.12 s with this (docs/performance.md, 2026-12-19). This hands OpenBLAS's jobs to libgomp's
// team instead, as MKL shares Intel OpenMP's. The jobs of one call wait on each other, so each needs its own thread:
// from inside a parallel region (OpenBLAS 0.3.34's pthreads build threads there too) or with a smaller team (OMP_DYNAMIC,
// OMP_THREAD_LIMIT) they run on std::threads. One call at a time: job i of every call runs OpenBLAS's exec_threads(i),
// which uses the process-global blas_thread_buffer[i] and thread_status[i] (driver/others/blas_server.c, 0.3.34), so two
// calls at once would share packing buffers (unserialised, alanine PBE on 2 threads did not converge before the region
// guards below existed). DUSK's own regions set the count to 1 first (blas::ThreadScope), so none of DUSK's calls comes
// here concurrently; the mutex makes a host program's concurrent calls safe (one after the other).
// Threaded OpenBLAS calls that came from inside a parallel region (diagnostic, tests): those take the lock above and start
// std::threads, which inherit the calling thread's affinity (with OMP_PROC_BIND all on its one core).
inline std::atomic<long> nested_calls{0};
inline void openblas_jobs_on_openmp(int /*sync*/, openblas_dojob_callback dojob, int numjobs, std::size_t size, void* jobs,
                                    int data) {
  const auto job = [&](int i) { dojob(i, static_cast<char*>(jobs) + static_cast<std::size_t>(i) * size, data); };
  if (numjobs <= 1) {
    if (numjobs == 1) job(0);
    return;
  }
  static std::mutex one_call;
  if (omp_in_parallel()) ++nested_calls;  // a threaded BLAS call from inside a parallel region (none from DUSK's own)
  const std::lock_guard<std::mutex> lock(one_call);
  bool done = false;
  if (!omp_in_parallel()) {
#pragma omp parallel num_threads(numjobs)
    if (omp_get_num_threads() == numjobs) {
      job(omp_get_thread_num());
      if (omp_get_thread_num() == 0) done = true;
    }
  }
  if (done) return;
  std::vector<std::thread> pool;
  pool.reserve(static_cast<std::size_t>(numjobs) - 1);
  for (int i = 1; i < numjobs; ++i) pool.emplace_back(job, i);
  job(0);
  for (auto& t : pool) t.join();
}
// pthreads build only (openblas_get_parallel: 0 sequential, 1 pthreads, 2 OpenMP); DUSK_OPENBLAS_POOL=1 keeps OpenBLAS's
// own pool (e.g. for a host program that installs its own callback).
inline bool install_openblas_on_openmp() {
  if (openblas_get_parallel() != 1) return false;
  const char* keep = std::getenv("DUSK_OPENBLAS_POOL");
  if (keep && *keep && *keep != '0') return false;
  openblas_set_threads_callback_function(&openblas_jobs_on_openmp);
  return true;
}
}  // namespace dusk::blas::detail
#endif
#endif

namespace dusk::blas {
/// Runs the parallel jobs of a pthreads OpenBLAS (0.3.27+) on OpenMP threads instead of OpenBLAS's own pool, which
/// otherwise competes for the cpus with libgomp's spinning threads (config B: alanine PBE RI 3x, CCSD(T) 20x faster,
/// docs/performance.md). Process-wide and for good (OpenBLAS cannot hand back a host's callback), so the library never
/// does it by itself: DUSK's own programs and tests call it at start-up (src/core/program_init.cpp), a host program
/// opts in by calling it or with DUSK_OPENBLAS_OPENMP=1 in the environment. Once, thread-safe; true when installed;
/// false for MKL, Accelerate, OpenBLAS's OpenMP or sequential build, an OpenBLAS < 0.3.27 and DUSK_OPENBLAS_POOL=1.
inline bool openblas_on_openmp() {
#if defined(DUSK_OPENBLAS_CALLBACK)
  static const bool on = detail::install_openblas_on_openmp();
  return on;
#else
  return false;
#endif
}
namespace detail {
inline bool env_opt_in(const char* name) {
  const char* v = std::getenv(name);
  return v && *v && *v != '0';
}
inline const bool openblas_on_openmp_by_env = env_opt_in("DUSK_OPENBLAS_OPENMP") && openblas_on_openmp();
}  // namespace detail
}  // namespace dusk::blas

namespace dusk::blas {
/// BLAS thread count n for the scope (n <= 0: left alone), the old one restored at its end; the one guard for every
/// BLAS. MKL: the calling thread's own count (mkl_set_num_threads_local), so also per thread inside a parallel region
/// (`ThreadScope one(1);` there keeps MKL sequential). OpenBLAS: its one global count, from serial code only (inside a
/// parallel region a no-op; OpenBLAS is sequential there by itself). Accelerate and other BLAS: no-op.
class ThreadScope {
 public:
  explicit ThreadScope(int n) : set_(n > 0), old_(set_ ? set_num_threads_local(n) : 0) {}
  ~ThreadScope() {
    if (set_) set_num_threads_local(old_);
  }
  ThreadScope(const ThreadScope&) = delete;
  ThreadScope& operator=(const ThreadScope&) = delete;

 private:
  bool set_;
  int old_;
};
}  // namespace dusk::blas

// LAPACK by its Fortran symbols, the one interface MKL, OpenBLAS and Accelerate share (Accelerate has no LAPACKE).
// Matrices are row-major like the rest of DUSK; every function returns LAPACK's info (0 = success).
namespace dusk::blas {

// 64-byte aligned scratch memory for the column-major copies and the work space, as LAPACKE does it: MKL is
// bit-identical from run to run only when the alignment of its arguments stays the same.
struct Aligned {
  double* p;
  explicit Aligned(std::size_t n)
      : p(static_cast<double*>(::operator new(std::max<std::size_t>(n, 1) * sizeof(double), std::align_val_t(64)))) {}
  ~Aligned() { ::operator delete(p, std::align_val_t(64)); }
  Aligned(const Aligned&) = delete;
  Aligned& operator=(const Aligned&) = delete;
};

/// Eigenvalues of the symmetric n x n matrix a, ascending in w; for jobz 'V' the eigenvectors replace a (columns).
inline int syevd(char jobz, int n, double* a, double* w) {
  const std::size_t N = (std::size_t)n;
  const int ld = std::max(1, n);
  Aligned t(N * N);
  std::copy(a, a + N * N, t.p);  // read as column-major, the row-major upper triangle is "L"
  int info = 0, lwork = -1, liwork = -1, iq = 0;
  double q = 0.0;
  DUSK_LAPACK(dsyevd)(&jobz, "L", &n, t.p, &ld, w, &q, &lwork, &iq, &liwork, &info);
  if (info != 0) return info;
  lwork = (int)q, liwork = iq;
  Aligned work((std::size_t)lwork);
  std::vector<int> iwork(liwork);
  DUSK_LAPACK(dsyevd)(&jobz, "L", &n, t.p, &ld, w, work.p, &lwork, iwork.data(), &liwork, &info);
  if (jobz == 'V' && info == 0)
    for (std::size_t i = 0; i < N; ++i)
      for (std::size_t j = 0; j < N; ++j) a[i * N + j] = t.p[j * N + i];
  return info;
}

/// Replaces the n x n matrix a = U s W^T by its orthogonal polar factor U W^T.
inline int polar(int n, double* a) {
  if (n == 0) return 0;
  const std::size_t N = (std::size_t)n;
  Aligned t(N * N), u(N * N), vt(N * N), s(N);
  std::copy(a, a + N * N, t.p);  // read as column-major: a^T, whose polar factor is the transpose
  std::vector<int> iwork(8 * N);
  int info = 0, lwork = -1;
  double q = 0.0;
  DUSK_LAPACK(dgesdd)("A", &n, &n, t.p, &n, s.p, u.p, &n, vt.p, &n, &q, &lwork, iwork.data(), &info);
  if (info != 0) return info;
  lwork = (int)q;
  Aligned work((std::size_t)lwork);
  DUSK_LAPACK(dgesdd)("A", &n, &n, t.p, &n, s.p, u.p, &n, vt.p, &n, work.p, &lwork, iwork.data(), &info);
  if (info == 0) cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, u.p, n, vt.p, n, 0.0, a, n);
  return info;
}

/// Minimum-norm least squares min |a x - b| for the m x n matrix a; b has max(m, n) entries, x is its first n.
inline int gelss(int m, int n, const double* a, double* b, double rcond) {
  const std::size_t M = (std::size_t)m, N = (std::size_t)n, nb = std::max(M, N);
  Aligned at(M * N), bt(nb), s(std::min(M, N));
  for (std::size_t i = 0; i < M; ++i)
    for (std::size_t j = 0; j < N; ++j) at.p[j * M + i] = a[i * N + j];
  std::copy(b, b + nb, bt.p);
  const int one = 1, lda = std::max(1, m), ldb = std::max(1, (int)nb);
  int rank = 0, info = 0, lwork = -1;
  double q = 0.0;
  DUSK_LAPACK(dgelss)(&m, &n, &one, at.p, &lda, bt.p, &ldb, s.p, &rcond, &rank, &q, &lwork, &info);
  if (info != 0) return info;
  lwork = (int)q;
  Aligned work((std::size_t)lwork);
  DUSK_LAPACK(dgelss)(&m, &n, &one, at.p, &lda, bt.p, &ldb, s.p, &rcond, &rank, work.p, &lwork, &info);
  std::copy(bt.p, bt.p + nb, b);
  return info;
}

/// Solves a x = b for n x n matrices; x replaces b, a is left alone.
inline int gesv(int n, const double* a, double* b) {
  if (n == 0) return 0;
  const std::size_t N = (std::size_t)n;
  Aligned at(N * N), bt(N * N);
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = 0; j < N; ++j) at.p[j * N + i] = a[i * N + j], bt.p[j * N + i] = b[i * N + j];
  std::vector<int> piv(N);
  int info = 0;
  DUSK_LAPACK(dgesv)(&n, &n, at.p, &n, piv.data(), bt.p, &n, &info);
  for (std::size_t i = 0; i < N; ++i)
    for (std::size_t j = 0; j < N; ++j) b[i * N + j] = bt.p[j * N + i];
  return info;
}

}  // namespace dusk::blas
