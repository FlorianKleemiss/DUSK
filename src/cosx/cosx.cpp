#include "cosx/cosx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <omp.h>

#include <bite/grid.hpp>

#include "core/blas.hpp"
#include "core/linalg.hpp"
#include "core/omp_exceptions.hpp"
#include "core/timer.hpp"
#include "dft/grid.hpp"

namespace dusk {
namespace {

bite::ExecOptions cosx_exec(const Options& opt, double omega) {
  bite::ExecOptions e;
  e.nthreads = opt.threads;
  e.screening.threshold = opt.integral_threshold;
  e.omega = omega;
  return e;
}

// the plan's pair data within a quarter of memory_mb (bite rebuilds the pairs beyond it per call, same results)
std::size_t plan_budget(const Options& opt) { return static_cast<std::size_t>(0.25 * opt.memory_mb * 1048576.0); }

// points per batch: X, F and G (npts x nbf each) within an eighth of memory_mb, 64 .. 8192
std::size_t batch_points(const Options& opt, std::size_t nbf) {
  const double per_point = 3.0 * 8.0 * (double)std::max<std::size_t>(nbf, 1);
  const double n = 0.125 * opt.memory_mb * 1048576.0 / per_point;
  return static_cast<std::size_t>(std::clamp(n, 64.0, 8192.0));
}

// AO values of points [p0, p0 + np) into X (np x nbf, row-major), threads over chunks of 64 points
void ao_rows(const bite::Basis& basis, const double* xyz, std::size_t np, double* X, int threads) {
  constexpr std::size_t kChunk = 64;
  const std::size_t n = basis.nbf(), nc = (np + kChunk - 1) / kChunk;
  OmpExceptions ex;
#pragma omp parallel for num_threads(threads) schedule(dynamic)
  for (std::ptrdiff_t c = 0; c < (std::ptrdiff_t)nc; ++c)
    ex.run([&] {
      const std::size_t a = (std::size_t)c * kChunk, m = std::min(kChunk, np - a);
      bite::ao_values(basis, m, xyz + 3 * a, 0, X + a * n);
    });
  ex.rethrow();
}

// F = W X Dl (rows of X in chunks of 64) and K~ += X^T G (columns of K~ in blocks of 32): sequential dgemms in our own
// parallel region, as the XC code does. A threaded BLAS call between the OpenMP regions of ao_rows and bite made the
// COSX tests 10x slower with OpenBLAS + libgomp (config B) in a 16-cpu job (threads contending); fixed block sizes also
// make the result independent of the thread count.
void weighted_rows(const double* X, const double* Dl, const double* w, std::size_t nb, std::size_t n, double* F,
                   int threads) {
  constexpr std::size_t kChunk = 64;
  const std::ptrdiff_t nc = (std::ptrdiff_t)((nb + kChunk - 1) / kChunk);
  blas::ThreadScope serial_blas(1);  // BLAS sequential in our region (OpenBLAS: one global count)
#pragma omp parallel num_threads(threads)
  {
    const int saved = blas::set_num_threads_local(1);
#pragma omp for schedule(static)
    for (std::ptrdiff_t c = 0; c < nc; ++c) {
      const std::size_t a = (std::size_t)c * kChunk, m = std::min(kChunk, nb - a);
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)m, (int)n, (int)n, 1.0, X + a * n, (int)n, Dl, (int)n,
                  0.0, F + a * n, (int)n);
      for (std::size_t g = a; g < a + m; ++g)
        for (std::size_t k = 0; k < n; ++k) F[g * n + k] *= w[g];
    }
    blas::set_num_threads_local(saved);
  }
}

void add_xt_g(const double* X, const double* G, std::size_t nb, std::size_t n, double* Kt, int threads) {
  constexpr std::size_t kCols = 32;
  const std::ptrdiff_t nblk = (std::ptrdiff_t)((n + kCols - 1) / kCols);
  blas::ThreadScope serial_blas(1);  // BLAS sequential in our region (OpenBLAS: one global count)
#pragma omp parallel num_threads(threads)
  {
    const int saved = blas::set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
    for (std::ptrdiff_t b = 0; b < nblk; ++b) {
      const std::size_t c0 = (std::size_t)b * kCols, m = std::min(kCols, n - c0);
      cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)m, (int)nb, 1.0, X, (int)n, G + c0, (int)n, 1.0,
                  Kt + c0, (int)n);
    }
    blas::set_num_threads_local(saved);
  }
}

}  // namespace

CosxBuilder::CosxBuilder(const bite::Basis& basis, std::vector<double> points, std::vector<double> weights,
                         const Options& opt, double omega, std::unique_ptr<JKBuilder> j,
                         std::shared_ptr<const bite::PointPotentialPlan> plan)
    : basis_(basis),
      xyz_(std::move(points)),
      w_(std::move(weights)),
      exec_(cosx_exec(opt, omega)),
      threads_(opt.threads > 0 ? opt.threads : omp_get_max_threads()),
      batch_(batch_points(opt, basis.nbf())),
      fit_(opt.cosx_overlap_fit),
      plan_(plan ? std::move(plan)
                 : std::make_shared<const bite::PointPotentialPlan>(basis, false, cosx_exec(opt, 0.0), plan_budget(opt))),
      j_(std::move(j)) {
  if (xyz_.size() != 3 * w_.size()) throw std::invalid_argument("CosxBuilder: 3 coordinates per weight expected");
  if (!fit_) return;
  Timer tm("cosx_overlap_fit");
  blas::ThreadScope bt(opt.threads);
  // S_n = X^T W X over the grid; P = S_n^-1 S
  const std::size_t n = basis_.nbf(), np = w_.size();
  Matrix Sn(n, n);
  std::vector<double> X(batch_ * n), WX(batch_ * n);
  for (std::size_t p0 = 0; p0 < np; p0 += batch_) {
    const std::size_t nb = std::min(batch_, np - p0);
    ao_rows(basis_, &xyz_[3 * p0], nb, X.data(), threads_);
    for (std::size_t g = 0; g < nb; ++g)
      for (std::size_t m = 0; m < n; ++m) WX[g * n + m] = w_[p0 + g] * X[g * n + m];
    cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)n, (int)n, (int)nb, 1.0, X.data(), (int)n, WX.data(), (int)n,
                1.0, Sn.data(), (int)n);
  }
  bite::ExecOptions e = cosx_exec(opt, 0.0);
  P_ = Matrix(n, n);
  P_.a = bite::overlap(basis_, e);
  const Matrix S = P_;
  if (blas::gesv((int)n, Sn.data(), P_.data()) != 0)
    throw std::runtime_error("COSX overlap fit: the overlap on the grid is singular (raise cosx_grid_level or set "
                             "cosx_overlap_fit = false)");
  // conditioning: P = S_n^-1 S amplifies a density component by up to 1 / lambda_min, lambda the eigenvalues of
  // Y^T S_n Y with Y^T S Y = 1 (all 1 for an exact quadrature of the overlap). Measured lambda_min: 0.99 (water,
  // alanine def2-SVP, level 1), 0.98 (water aug-cc-pVTZ, level 1), 0.89 (its coarse grid); a grid with fewer points
  // than functions gives ~0 (and an LU that need not meet a zero pivot)
  constexpr double kFitMinEigen = 1e-2;
  std::vector<double> lam;
  const Matrix Y = la::orthogonalizer(S, 1e-10);
  la::eigh(la::gemm(la::gemm(Y, true, Sn, false), false, Y, false), lam);
  fit_eig_[0] = lam.front(), fit_eig_[1] = lam.back();
  if (!(fit_eig_[0] >= kFitMinEigen))
    throw std::runtime_error("COSX overlap fit: the overlap on the grid is ill-conditioned (smallest eigenvalue " +
                             std::to_string(fit_eig_[0]) + " relative to S; raise cosx_grid_level or set "
                             "cosx_overlap_fit = false)");
}

CosxBuilder::~CosxBuilder() = default;

Matrix CosxBuilder::left(const Matrix& D, bool transposed) const {
  if (fit_ && !response_) return la::gemm(P_, false, D, transposed);
  if (!transposed) return D;
  Matrix t(D.cols, D.rows);
  for (std::size_t i = 0; i < D.rows; ++i)
    for (std::size_t j = 0; j < D.cols; ++j) t(j, i) = D(i, j);
  return t;
}

void CosxBuilder::ktilde(const std::vector<Matrix>& Dl, std::vector<Matrix>& Kt) const {
  const std::size_t n = basis_.nbf(), np = w_.size(), nd = Dl.size();
  Kt.assign(nd, Matrix(n, n));
  if (n == 0) return;
  blas::ThreadScope bt(exec_.nthreads);
  std::vector<double> X(batch_ * n), F(batch_ * n), G(batch_ * n);
  for (std::size_t p0 = 0; p0 < np; p0 += batch_) {
    const std::size_t nb = std::min(batch_, np - p0);
    const double* pts = &xyz_[3 * p0];
    {
      Timer tm("cosx_ao");
      ao_rows(basis_, pts, nb, X.data(), threads_);
    }
    for (std::size_t s = 0; s < nd; ++s) {
      {
        Timer tm("cosx_dgemm");
        // F = W X (P D)
        weighted_rows(X.data(), Dl[s].data(), &w_[p0], nb, n, F.data(), threads_);
      }
      {
        Timer tm("cosx_potential");
        // G[g][v] = sum_t A_g[v][t] F[g][t]
        bite::contract_point_potential(*plan_, nb, pts, F.data(), G.data(), exec_);
      }
      Timer tm("cosx_dgemm");
      // K~ += X^T G
      add_xt_g(X.data(), G.data(), nb, n, Kt[s].data(), threads_);
    }
  }
}

void CosxBuilder::j_build(const std::vector<Matrix>& D, std::vector<Matrix>* J, bool nonsymmetric) {
  if (!J) return;
  if (!j_) throw std::logic_error("CosxBuilder: J requested from a builder without a J builder");
  if (!nonsymmetric) {
    j_->build(D, J, nullptr);
    return;
  }
  // J depends on the symmetric part only
  std::vector<Matrix> Ds(D);
  for (Matrix& d : Ds)
    for (std::size_t i = 0; i < d.rows; ++i)
      for (std::size_t j = 0; j < i; ++j) d(i, j) = d(j, i) = 0.5 * (d(i, j) + d(j, i));
  j_->build(Ds, J, nullptr);
}

void CosxBuilder::build(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K) {
  j_build(D, J, false);
  if (!K) return;
  if (coarse_on_ && !response_) return coarse_->build(D, nullptr, K);
  Timer tm("cosx_k");
  const std::size_t n = basis_.nbf();
  std::vector<Matrix> Dl, Kt;
  for (const Matrix& d : D) Dl.push_back(left(d, false));
  ktilde(Dl, Kt);
  K->assign(D.size(), Matrix(n, n));
  for (std::size_t s = 0; s < D.size(); ++s)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) (*K)[s](i, j) = 0.5 * (Kt[s](i, j) + Kt[s](j, i));
}

void CosxBuilder::build_nonsymmetric(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K) {
  j_build(D, J, true);
  if (!K) return;
  Timer tm("cosx_k");
  const std::size_t n = basis_.nbf();
  std::vector<Matrix> Dl, Kt;
  for (const Matrix& d : D) {
    Dl.push_back(left(d, false));
    Dl.push_back(left(d, true));
  }
  ktilde(Dl, Kt);
  K->assign(D.size(), Matrix(n, n));
  for (std::size_t s = 0; s < D.size(); ++s)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) (*K)[s](i, j) = 0.5 * (Kt[2 * s](i, j) + Kt[2 * s + 1](j, i));
}

namespace {

// Speed settings of make_cosx in units of Options::integral_threshold, measured on sucrose def2-SVP HF, level 1, RI-J
// (docs/cosx.md "Cost"). kPrune: points with |w| max_u chi_u^2 below it are dropped (8 % of the points, energy
// 6e-10 Eh). kKScreen: the |A| |F| screening of bite's contraction for K (energy 9e-9 Eh, 11 % less time; the COSX
// error against exact K is 1.2e-4 Eh). kCoarseScreen: the same on the coarse grid of the schedule (the final grid
// reconverges; coarse builds 0.6 instead of 0.9 of the time at 1e-12, final energy unchanged to 1e-8). kCoarseRadial:
// the coarse grid below level 2 has level 1's angular rules and pruning with that many radial points per atom
// (level 1: 30 for H-He, 40 for Li-Ne)
constexpr double kPrune = 100, kKScreen = 10, kCoarseScreen = 1000;
constexpr int kCoarseRadial = 20;
// kPrune and kKScreen are divided by the grid's size relative to level 1: their energy error is a sum over the points
// (dropped points, screened point-pair terms), so it grows with the grid. With level 1's values on all levels, water
// def2-SVP HF at level 5 (637k points, level 1 6.5k) was 3.9e-9 Eh off (exact-K error of the grid 1.0e-10, test
// slow-cosx); scaled, -9.9e-11. Grid size relative to level 1, levels 2-5: water 2.6, 4.9, 10.3, 98; alanine 2.5, 4.7,
// 9.8, 93
constexpr double kLevelPoints[5] = {1, 2.5, 5, 10, 100};

// Drops the points whose terms in K~ are all small: |w_g| max_u chi_u(r_g)^2 < eps (a term of K~_uv is
// X_gu sum_t A_g[v][t] w_g (X P D)_gt). Returns the number dropped.
std::size_t prune_points(const bite::Basis& basis, std::vector<double>& xyz, std::vector<double>& w, double eps,
                         const Options& opt) {
  const std::size_t n = basis.nbf(), np = w.size(), batch = batch_points(opt, n);
  if (eps <= 0 || n == 0) return 0;
  const int threads = opt.threads > 0 ? opt.threads : omp_get_max_threads();
  std::vector<double> X(batch * n);
  std::vector<char> keep(np);
  for (std::size_t p0 = 0; p0 < np; p0 += batch) {
    const std::size_t nb = std::min(batch, np - p0);
    ao_rows(basis, &xyz[3 * p0], nb, X.data(), threads);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (std::ptrdiff_t g = 0; g < (std::ptrdiff_t)nb; ++g) {
      double m = 0;
      for (std::size_t u = 0; u < n; ++u) m = std::max(m, std::abs(X[g * n + u]));
      keep[p0 + g] = std::abs(w[p0 + g]) * m * m >= eps;
    }
  }
  std::size_t k = 0;
  for (std::size_t g = 0; g < np; ++g)
    if (keep[g]) {
      for (int x = 0; x < 3; ++x) xyz[3 * k + x] = xyz[3 * g + x];
      w[k++] = w[g];
    }
  xyz.resize(3 * k), w.resize(k);
  return np - k;
}

}  // namespace

std::unique_ptr<JKBuilder> make_cosx(const Molecule& mol, const bite::Basis& basis, const bite::Basis* aux,
                                     const Options& opt, double omega) {
  const int level = opt.cosx_grid_level;
  if (level < 1 || level > 5) throw std::invalid_argument("cosx_grid_level must be 1..5, got " + std::to_string(level));
  std::size_t dropped = 0;
  auto grid = [&](int lev, int radial) {
    Timer tm("cosx_grid");
    dft::Grid g = dft::make_grid(mol, lev, opt.threads, radial);
    dropped += prune_points(basis, g.xyz, g.w, kPrune * opt.integral_threshold / kLevelPoints[lev - 1], opt);
    return g;
  };
  dft::Grid g = grid(level, 0);
  const std::size_t npts = g.size();
  Options fo = opt;  // options of the builders: the overlap fit is dropped when the final grid cannot carry it
  auto build = [&]() {
    std::unique_ptr<JKBuilder> j;
    if (omega == 0) {  // RI-J with an auxiliary basis, else the exact J that Auto picks without one
      Options o = opt;
      o.jk = aux ? JKMethod::RI : JKMethod::Auto;
      j = make_jk(basis, aux, o, 0.0);
    }
    return std::make_unique<CosxBuilder>(basis, g.xyz, g.w, fo, omega, std::move(j));
  };
  std::unique_ptr<CosxBuilder> cx;
  try {
    cx = build();
  } catch (const std::runtime_error& e) {
    if (!fo.cosx_overlap_fit) throw;
    // an ill-conditioned or singular grid overlap (very diffuse functions on a coarse grid): K without the fit
    std::printf("     COSX warning: %s; continuing without the overlap fit (cosx_overlap_fit = false)\n", e.what());
    fo.cosx_overlap_fit = false;
    cx = build();
  }
  cx->set_k_threshold(kKScreen * opt.integral_threshold / kLevelPoints[level - 1]);
  std::size_t ncoarse = 0;
  // the coarse grid of the schedule: one level down, below level 1 level 1 with fewer radial points
  if (opt.cosx_grid_schedule && omega == 0) {
    dft::Grid c = grid(std::max(1, level - 1), level == 1 ? kCoarseRadial : 0);
    ncoarse = c.w.size();
    try {
      auto cc = std::make_unique<CosxBuilder>(basis, std::move(c.xyz), std::move(c.w), fo, omega, nullptr, cx->plan());
      cc->set_k_threshold(kCoarseScreen * opt.integral_threshold);
      cx->set_coarse(std::move(cc));
    } catch (const std::runtime_error& e) {  // the fit of the coarse grid failed: no schedule
      if (opt.verbosity >= 1) std::printf("     COSX: no coarse grid (%s)\n", e.what());
      ncoarse = 0;
    }
  }
  if (opt.verbosity >= 2)
    std::printf("     COSX exchange%s: %zu grid points (level %d), coarse grid %zu points, %zu dropped, overlap fit %s (grid "
                "overlap eigenvalues %.3f .. %.3f, coarse %.3f .. %.3f), J %s; plan %zu MB, %zu of %zu pairs kept\n",
                omega != 0 ? " (range-separated)" : "", npts, level, ncoarse, dropped, cx->fitted() ? "on" : "off",
                cx->fit_eigen()[0], cx->fit_eigen()[1], cx->coarse() ? cx->coarse()->fit_eigen()[0] : 0.0,
                cx->coarse() ? cx->coarse()->fit_eigen()[1] : 0.0,
                omega != 0 ? "not built" : aux ? "RI" : "four-index", cx->plan_bytes() >> 20, cx->plan_cached_pairs(),
                cx->plan_pairs());
  return cx;
}

}  // namespace dusk
