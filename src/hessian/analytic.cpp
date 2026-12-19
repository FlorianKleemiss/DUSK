// Analytic Hessian of the closed-shell SCF energy (dusk/hessian.hpp; formulas, BITE functions and limits:
// docs/hessian-analytic.md). Layout of pyscf's hessian.rhf: the second derivative at fixed density, the skeleton
// derivative Fock matrices of the 3N coordinates, and the coupled-perturbed equations for the orbital response.
#include "dusk/hessian.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <bite/derivatives.hpp>
#include <bite/ecp.hpp>
#include <bite/hessians.hpp>

#include "core/blas.hpp"
#include "core/linalg.hpp"
#include "core/omp_exceptions.hpp"
#include "core/scratch.hpp"
#include "dusk/ecp.hpp"
#include "dusk/response.hpp"
#include "hessian/analytic_context.hpp"
#include "integrals/jk_builders.hpp"

namespace dusk {
namespace {

// Orbitals that diagonalise the occupied and the virtual block of the converged Fock matrix (the SCF's own are
// canonical only up to its convergence, and not at all after a level-shifted or second-order last step)
struct Orbitals {
  std::size_t n = 0, no = 0, nv = 0;
  Matrix C, Co, Cv;         ///< n x n (occupied first), n x no, n x nv
  std::vector<double> eps;  ///< n
};

Orbitals pseudo_canonical(const Wavefunction& wf) {
  Orbitals o;
  o.n = wf.nbf, o.no = static_cast<std::size_t>(wf.nalpha), o.nv = o.n - o.no;
  const std::size_t n = o.n, no = o.no, nv = o.nv;
  const Matrix F = la::gemm(la::gemm(wf.C[0], true, wf.F[0], false), false, wf.C[0], false);
  o.C = Matrix(n, n), o.Co = Matrix(n, no), o.Cv = Matrix(n, nv), o.eps.assign(n, 0.0);
  for (int blk = 0; blk < 2; ++blk) {
    const std::size_t off = blk ? no : 0, m = blk ? nv : no;
    if (m == 0) continue;
    Matrix B(m, m);
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < m; ++j) B(i, j) = 0.5 * (F(off + i, off + j) + F(off + j, off + i));
    std::vector<double> w;
    const Matrix V = la::eigh(B, w);
    for (std::size_t k = 0; k < m; ++k) {
      o.eps[off + k] = w[k];
      for (std::size_t mu = 0; mu < n; ++mu) {
        double s = 0;
        for (std::size_t j = 0; j < m; ++j) s += wf.C[0](mu, off + j) * V(j, k);
        o.C(mu, off + k) = s;
        (blk ? o.Cv(mu, k) : o.Co(mu, k)) = s;
      }
    }
  }
  return o;
}

// "rss X MB, peak Y MB" of the process (Linux: VmRSS, VmHWM of /proc/self/status), for the verbosity output; else ""
std::string rss_text() {
#if defined(__linux__)
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return "";
  char line[256];
  long rss = -1, hwm = -1;
  while (std::fgets(line, sizeof line, f)) {
    std::sscanf(line, "VmRSS: %ld kB", &rss);
    std::sscanf(line, "VmHWM: %ld kB", &hwm);
  }
  std::fclose(f);
  char buf[64];
  std::snprintf(buf, sizeof buf, "  rss %ld MB, peak %ld MB", rss / 1024, hwm / 1024);
  return buf;
#else
  return "";
#endif
}

// C^T A Co: the (all MOs) x (occupied) block of an AO matrix
Matrix mo_block(const Orbitals& o, const Matrix& A) { return la::gemm(la::gemm(o.C, true, A, false), false, o.Co, false); }

void add_scaled(std::vector<double>& H, double f, const std::vector<double>& t) {
  for (std::size_t i = 0; i < H.size(); ++i) H[i] += f * t[i];
}

// G[3 A + x] += cj dJ[P]/dR_{A,x} + ck dK[P]/dR_{A,x} at fixed P (symmetric), J[P]_mn = sum (mn|ls) P_ls,
// K[P]_ml = sum (mn|ls) P_ns, the integrals differentiated with respect to every centre on atom A; operator omega as
// bite::ExecOptions::omega. Unique shell quartets, the twelve blocks of bite::DerivEngine::coulomb per quartet, the
// blocks of centres on one atom added, each digested for the eight images of the quartet. A quartet is skipped when the
// rigorous bound 4 max(Qd_ab Q_cd, Q_ab Qd_cd) max|P| of its contribution to any element is below `threshold`.
// Memory: G.size() n^2 doubles per thread; the thread count is reduced until that fits `budget_bytes`
// (std::invalid_argument when one thread's exceed `limit_bytes`).
void add_jk_deriv_exact(const bite::Basis& basis, const Matrix& P, double cj, double ck, double omega, double threshold,
                        int threads, double budget_bytes, double limit_bytes, std::vector<Matrix>& G) {
  const std::size_t n = basis.nbf(), nsh = basis.nshell(), n3 = G.size();
  bite::ExecOptions e;
  e.nthreads = threads, e.omega = omega;
  std::vector<bite::ShellPair> all;
  for (std::uint32_t i = 0; i < nsh; ++i)
    for (std::uint32_t j = 0; j <= i; ++j) all.push_back({i, j});
  // pair factors: Q_ab the Schwarz factor, Qd_ab that of the differentiated pair (the auxiliary basis is not used)
  const bite::Coulomb3cDerivBounds bnd = bite::coulomb_3c_deriv_bounds(basis, all, basis, e);
  double pmax = 0, qmax = 0, qdmax = 0;
  for (double v : P.a) pmax = std::max(pmax, std::abs(v));
  for (std::size_t k = 0; k < all.size(); ++k) qmax = std::max(qmax, bnd.pair_q[k]), qdmax = std::max(qdmax, bnd.pair_qd[k]);
  const double thr = std::isfinite(threshold) && threshold > 0 ? threshold : 0.0;
  std::vector<std::size_t> kept;
  for (std::size_t k = 0; k < all.size(); ++k)
    if (thr == 0 || 4 * pmax * std::max(bnd.pair_qd[k] * qmax, bnd.pair_q[k] * qdmax) >= thr) kept.push_back(k);

  int nt = threads > 0 ? threads : omp_get_max_threads();
  const double per_thread = 8.0 * static_cast<double>(n3) * static_cast<double>(n * n);
  if (per_thread > limit_bytes)
    throw std::invalid_argument("hessian_analytic: the derivative Fock matrices of one thread (" +
                                std::to_string(static_cast<long long>(per_thread / 1048576.0)) +
                                " MB) do not fit 3/4 of Options::memory_mb");
  nt = std::max(1, std::min<int>(nt, static_cast<int>(budget_bytes / per_thread)));
  std::vector<std::vector<double>> acc(nt);
  OmpExceptions ex;
#pragma omp parallel num_threads(nt)
  {
    std::vector<double>& A = acc[omp_get_thread_num()];
    std::optional<bite::DerivEngine> eng;
    std::vector<double> sum;
    ex.run([&] {
      A.assign(n3 * n * n, 0.0);
      eng.emplace(basis.angular());
    });
#pragma omp for schedule(static, 1)  // fixed pair -> thread map: same bits every run (dynamic: 3e-14 run to run)
    for (std::ptrdiff_t ib = static_cast<std::ptrdiff_t>(kept.size()) - 1; ib >= 0; --ib) ex.run([&] {
      const std::size_t kb = kept[ib];
      const bite::ShellView sa = basis.shell(all[kb].i), sb = basis.shell(all[kb].j);
      const std::size_t na = sa.nfunc, nb = sb.nfunc, oa = sa.offset, ob = sb.offset;
      for (std::size_t ik = 0; ik <= static_cast<std::size_t>(ib); ++ik) {
        const std::size_t kk = kept[ik];
        if (thr != 0 && 4 * pmax * std::max(bnd.pair_qd[kb] * bnd.pair_q[kk], bnd.pair_q[kb] * bnd.pair_qd[kk]) < thr) continue;
        const bite::ShellView sc = basis.shell(all[kk].i), sd = basis.shell(all[kk].j);
        const int atom[4] = {sa.atom, sb.atom, sc.atom, sd.atom};
        if (atom[0] == atom[1] && atom[0] == atom[2] && atom[0] == atom[3]) continue;  // translational invariance
        const std::size_t nc = sc.nfunc, nd = sd.nfunc, oc = sc.offset, od = sd.offset, nq = na * nb * nc * nd;
        const std::span<const double> d = eng->coulomb(sa, sb, sc, sd, omega);  // [centre][xyz][a][b][c][d]
        const double s = (all[kb].i == all[kb].j ? 0.5 : 1.0) * (all[kk].i == all[kk].j ? 0.5 : 1.0) * (kb == kk ? 0.5 : 1.0);
        for (int cen = 0; cen < 4; ++cen) {
          bool first = true;
          int same = 0;
          for (int c2 = 0; c2 < 4; ++c2) {
            if (atom[c2] != atom[cen]) continue;
            if (c2 < cen) first = false;
            ++same;
          }
          if (!first) continue;  // this atom was done with its first centre
          for (int x = 0; x < 3; ++x) {
            const double* g = d.data() + static_cast<std::size_t>(cen * 3 + x) * nq;
            if (same > 1) {
              sum.assign(g, g + nq);
              for (int c2 = cen + 1; c2 < 4; ++c2)
                if (atom[c2] == atom[cen]) {
                  const double* g2 = d.data() + static_cast<std::size_t>(c2 * 3 + x) * nq;
                  for (std::size_t q = 0; q < nq; ++q) sum[q] += g2[q];
                }
              g = sum.data();
            }
            double* F = A.data() + (3 * static_cast<std::size_t>(atom[cen]) + x) * n * n;
            const double* p = P.a.data();
            for (std::size_t a = 0; a < na; ++a)
              for (std::size_t b = 0; b < nb; ++b) {
                const std::size_t mu = oa + a, nu = ob + b;
                double jab = 0;
                for (std::size_t c = 0; c < nc; ++c)
                  for (std::size_t dd = 0; dd < nd; ++dd) {
                    const std::size_t la = oc + c, si = od + dd;
                    const double v = s * g[((a * nb + b) * nc + c) * nd + dd];
                    jab += v * p[la * n + si];
                    F[la * n + si] += 2 * cj * v * p[mu * n + nu];
                    const double kv = ck * v;
                    F[mu * n + la] += kv * p[nu * n + si];
                    F[nu * n + la] += kv * p[mu * n + si];
                    F[mu * n + si] += kv * p[nu * n + la];
                    F[nu * n + si] += kv * p[mu * n + la];
                  }
                F[mu * n + nu] += 2 * cj * jab;
              }
          }
        }
      }
    });
  }
  ex.rethrow();
  // the loop wrote one of each pair of mirror-image updates: G += A + A^T
  for (std::size_t k = 0; k < n3; ++k)
    for (int t = 0; t < nt; ++t) {
      const double* F = acc[t].data() + k * n * n;
      double* g = G[k].a.data();
      for (std::size_t m = 0; m < n; ++m)
        for (std::size_t l = 0; l < n; ++l) g[m * n + l] += F[m * n + l] + F[l * n + m];
    }
}

// Runs [first, last) of consecutive indices with atom_of[i] == atom
std::vector<std::pair<std::size_t, std::size_t>> atom_runs(const std::vector<int>& atom_of, int atom) {
  std::vector<std::pair<std::size_t, std::size_t>> runs;
  for (std::size_t i = 0; i < atom_of.size();) {
    if (atom_of[i] != atom) {
      ++i;
      continue;
    }
    std::size_t j = i;
    while (j < atom_of.size() && atom_of[j] == atom) ++j;
    runs.push_back({i, j});
    i = j;
  }
  return runs;
}

std::vector<int> function_atoms(const bite::Basis& b) {
  std::vector<int> a(b.nbf(), 0);
  for (std::size_t s = 0; s < b.nshell(); ++s) {
    const bite::ShellView sv = b.shell(s);
    for (int f = 0; f < sv.nfunc; ++f) a[sv.offset + f] = sv.atom;
  }
  return a;
}

// The two-electron parts of the density-fitted energy (docs/hessian-analytic.md, "Density fitting"):
//   E_J = 1/2 gamma M^-1 gamma, gamma_P = sum P_mn (mn|P);   E_K = -ax sum_ij b^ij M^-1 b^ij, b^ij_P = (ij|P),
// differentiated exactly (the auxiliary functions move, M^-1 is differentiated). Adds the second derivative at fixed
// orbitals to H (3N x 3N) and the skeleton derivative J^x - ax/2 K^x to Fmo (nmo x nocc MO blocks, one per coordinate).
// with_k = false: the Coulomb part only. With c^pq = M^-1 b^pq and r^ij,x = b^ij,x - M^x c^ij:
//   second derivative of q(b) = b M^-1 b:   2 c b^xy - c M^xy c + 2 r^y M^-1 r^x
//   J^x_pj = b^pj,x c + c^pj r^x_J,   K^x_pj = 2 sum_i (b^pi,x c^ij + c^pi r^ij,x)
// Memory: the dense ip1 tensors d(mn|P)/dA (3 nbf^2 naux doubles, two alive at a time), c^pi (nbf nocc naux) and
// r^ij,x M^-1/2 for all coordinates (3N nocc^2 naux); std::invalid_argument when they exceed budget_bytes.
void add_ri_parts(const bite::Basis& basis, RIBuilder& ri, const Orbitals& orb, const Matrix& P, double ax, bool with_k,
                  int threads, double budget_bytes, std::vector<double>& H, std::vector<Matrix>& Fmo) {
  if (ri.fit_info().ndropped != 0)
    throw std::invalid_argument("hessian_analytic: the auxiliary basis is linearly dependent (" + std::to_string(ri.fit_info().ndropped) +
                                " directions of the fitting metric were dropped); the Hessian of that fit is not implemented");
  const bite::DensityFitter& fit = ri.fitter();
  const bite::Basis& aux = fit.aux();
  const bite::ExecOptions ef = fit.options().exec;
  const std::size_t n = orb.n, no = orb.no, na = fit.naux(), n3 = Fmo.size(), nat = n3 / 3, noo = no * no;
  const int natom = static_cast<int>(nat);
  const double need = 8.0 * (2.0 * 3 * n * n * na + 6.0 * n * no * na + static_cast<double>(n3 + 3) * noo * na + 3.0 * na * na);
  if (need > budget_bytes)
    throw std::invalid_argument("hessian_analytic: the density-fitted derivative tensors (" +
                                std::to_string(static_cast<long long>(need / 1048576.0)) +
                                " MB, dense in this version) do not fit 3/4 of Options::memory_mb");
  const int nt = threads > 0 ? threads : omp_get_max_threads();
  const blas::ThreadScope blas_threads(threads);  // threads > 0: BLAS as the SCF
  const std::span<const double> X = fit.inverse_root();  // X X^T = M^-1
  const int ina = static_cast<int>(na), in = static_cast<int>(n), ino = static_cast<int>(no);

  // c^pi = M^-1 (pi|.) for every MO p and occupied i, from the tensor of the energy; c^ij are its first no^2 rows
  std::vector<double> cpi(n * no * na);
  {
    std::vector<double> bt;
    ri.fitted_pairs(orb.C, bt);  // [(p n + q) naux + Q] = (pq|.) X
    for (std::size_t p = 0; p < n; ++p)
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, ino, ina, ina, 1.0, bt.data() + p * n * na, ina, X.data(), ina, 0.0,
                  cpi.data() + p * no * na, ina);
  }
  const double* coo = cpi.data();
  std::vector<double> c(na, 0.0);  // M^-1 gamma
  for (std::size_t i = 0; i < no; ++i)
    for (std::size_t q = 0; q < na; ++q) c[q] += 2 * coo[(i * no + i) * na + q];

  // ---- second-derivative integrals at fixed orbitals: 2 c b^xy - c M^xy c per quadratic form ----
  std::vector<double> t(n3 * n3);
  bite::coulomb_3c_hessian(basis, aux, P.a.data(), c.data(), natom, t.data(), ef);
  add_scaled(H, 1.0, t);
  bite::coulomb_2c_hessian(aux, c.data(), c.data(), natom, t.data(), ef);
  add_scaled(H, -0.5, t);
  if (with_k) {
    // the weight of (mn|P)^xy is not a product D x c: one call per occupied pair i >= j, D^ij = C_i C_j^T
    Matrix Dij(n, n);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        for (std::size_t m = 0; m < n; ++m)
          for (std::size_t l = 0; l < n; ++l) Dij(m, l) = orb.Co(m, i) * orb.Co(l, j);
        const double w = i == j ? 1.0 : 2.0;
        const double* cij = coo + (i * no + j) * na;
        bite::coulomb_3c_hessian(basis, aux, Dij.a.data(), cij, natom, t.data(), ef);
        add_scaled(H, -2 * ax * w, t);
        bite::coulomb_2c_hessian(aux, cij, cij, natom, t.data(), ef);
        add_scaled(H, ax * w, t);
      }
  }

  // ---- first-derivative integrals (dense ip1 tensors), half-transformed ----
  // O[x][mu][q][P] = sum_nu d(mu nu|P)/dA_mu C(nu, q);  Aa[x][p][i][P] = sum C(mu, p) Co(nu, i) d(mu nu|P)/dA_P
  std::vector<double> O(3 * n * n * na), Aa(3 * n * no * na);
  {
    const std::vector<double> d3 = bite::coulomb_3c_deriv_orb(basis, aux, ef);  // [3][mu][nu][P]
    for (std::size_t xm = 0; xm < 3 * n; ++xm)
      cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, in, ina, in, 1.0, orb.C.a.data(), in, d3.data() + xm * n * na, ina, 0.0,
                  O.data() + xm * n * na, ina);
  }
  {
    const std::vector<double> d3 = bite::coulomb_3c_deriv_aux(basis, aux, ef);  // [3][mu][nu][P]
    std::vector<double> half(n * no * na);
    for (int x = 0; x < 3; ++x) {
      for (std::size_t m = 0; m < n; ++m)
        cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, ino, ina, in, 1.0, orb.Co.a.data(), ino, d3.data() + (x * n + m) * n * na,
                    ina, 0.0, half.data() + m * no * na, ina);
      cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, in, static_cast<int>(no * na), in, 1.0, orb.C.a.data(), in, half.data(),
                  static_cast<int>(no * na), 0.0, Aa.data() + x * n * no * na, static_cast<int>(no * na));
    }
  }
  const std::vector<double> dM = bite::coulomb_2c_deriv(aux, ef);  // [3][P][Q], d/dA_P
  // T1[x][ij][P] = sum_Q c^ij_Q dM[x][P][Q]
  std::vector<double> T1(3 * noo * na);
  for (int x = 0; x < 3; ++x)
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(noo), ina, ina, 1.0, coo, ina, dM.data() + x * na * na, ina,
                0.0, T1.data() + x * noo * na, ina);

  const std::vector<int> ao_atom = function_atoms(basis), aux_atom = function_atoms(aux);
  std::vector<double> bx(n * no * na), rx(noo * na), Rt(n3 * noo * na), rJt(n3 * na), rJ(na), J(n * no), K(n * no);
  for (std::size_t a = 0; a < nat; ++a) {
    const auto ao_runs = atom_runs(ao_atom, static_cast<int>(a)), aux_runs = atom_runs(aux_atom, static_cast<int>(a));
    for (int x = 0; x < 3; ++x) {
      const std::size_t k = 3 * a + x;
      // b^pi,x = (pi|P)^x: the orbital centres of the atom through p and through i, and its auxiliary functions
      {
        const blas::ThreadScope serial(1);
#pragma omp parallel for schedule(static) num_threads(nt)
        for (std::ptrdiff_t pp = 0; pp < static_cast<std::ptrdiff_t>(n); ++pp) {
          const std::size_t p = static_cast<std::size_t>(pp);
          double* row = bx.data() + p * no * na;
          std::fill(row, row + no * na, 0.0);
          for (const auto& [m0, m1] : ao_runs)
            for (std::size_t m = m0; m < m1; ++m) {
              const double* om = O.data() + (x * n + m) * n * na;
              cblas_daxpy(static_cast<int>(no * na), orb.C(m, p), om, 1, row, 1);
              for (std::size_t i = 0; i < no; ++i) cblas_daxpy(ina, orb.Co(m, i), om + p * na, 1, row + i * na, 1);
            }
          const double* ap = Aa.data() + (x * n + p) * no * na;
          for (const auto& [q0, q1] : aux_runs)
            for (std::size_t i = 0; i < no; ++i)
              for (std::size_t q = q0; q < q1; ++q) row[i * na + q] += ap[i * na + q];
        }
      }
      // r^ij,x = b^ij,x - M^x c^ij,  (M^x c)_P = [P on the atom] sum_Q dM[P][Q] c_Q + sum_{Q on the atom} dM[Q][P] c_Q
      std::copy(bx.begin(), bx.begin() + noo * na, rx.begin());
      for (const auto& [q0, q1] : aux_runs) {
        for (std::size_t ij = 0; ij < noo; ++ij)
          for (std::size_t q = q0; q < q1; ++q) rx[ij * na + q] -= T1[(x * noo + ij) * na + q];
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(noo), ina, static_cast<int>(q1 - q0), -1.0, coo + q0, ina,
                    dM.data() + (x * na + q0) * na, ina, 1.0, rx.data(), ina);
      }
      std::fill(rJ.begin(), rJ.end(), 0.0);
      for (std::size_t i = 0; i < no; ++i)
        for (std::size_t q = 0; q < na; ++q) rJ[q] += 2 * rx[(i * no + i) * na + q];
      // skeleton derivative Fock matrix, MO block
      cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(n * no), ina, 1.0, bx.data(), ina, c.data(), 1, 0.0, J.data(), 1);
      cblas_dgemv(CblasRowMajor, CblasNoTrans, static_cast<int>(n * no), ina, 1.0, cpi.data(), ina, rJ.data(), 1, 1.0, J.data(), 1);
      for (std::size_t i = 0; i < n * no; ++i) Fmo[k].a[i] += J[i];
      if (with_k) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, in, ino, static_cast<int>(no * na), 2.0, bx.data(), static_cast<int>(no * na), coo,
                    static_cast<int>(no * na), 0.0, K.data(), ino);
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, in, ino, static_cast<int>(no * na), 2.0, cpi.data(), static_cast<int>(no * na),
                    rx.data(), static_cast<int>(no * na), 1.0, K.data(), ino);
        for (std::size_t i = 0; i < n * no; ++i) Fmo[k].a[i] -= 0.5 * ax * K[i];
      }
      // r X for the cross terms r^y M^-1 r^x
      cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(noo), ina, ina, 1.0, rx.data(), ina, X.data(), ina, 0.0,
                  Rt.data() + k * noo * na, ina);
      cblas_dgemv(CblasRowMajor, CblasTrans, ina, ina, 1.0, X.data(), ina, rJ.data(), 1, 0.0, rJt.data() + k * na, 1);
    }
  }
  // cross terms: E_J: r_J^y M^-1 r_J^x;  E_K: -2 ax sum_ij r^ij,y M^-1 r^ij,x
  std::vector<double> gram(n3 * n3);
  cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(n3), static_cast<int>(n3), ina, 1.0, rJt.data(), ina, rJt.data(), ina,
              0.0, gram.data(), static_cast<int>(n3));
  add_scaled(H, 1.0, gram);
  if (with_k) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, static_cast<int>(n3), static_cast<int>(n3), static_cast<int>(noo * na), 1.0, Rt.data(),
                static_cast<int>(noo * na), Rt.data(), static_cast<int>(noo * na), 0.0, gram.data(), static_cast<int>(n3));
    add_scaled(H, -2 * ax, gram);
  }
}

// R[dP] = J[dP] - ax/2 K[dP] (+ fxc) of the SCF's own builders for the total density changes dP = 2 X, as nmo x nocc
// MO blocks (response_products: restricted singlet, trial = the alpha change)
// Each trial is scaled to max|X| = 1 for the product and the result scaled back (the products are linear in X): the J/K
// builders screen with an absolute threshold on |D| x integral bound (Options::integral_threshold), so the shrinking
// CG directions of the late iterations would otherwise lose most of their integrals. Without the scaling alanine
// def2-TZVP HF with recomputed integrals (memory_mb 1000) stalled at a residual of 1.3e-8 for 60 iterations.
// Memory (Options::memory_mb): the trials go in batches of at most `batch` (the trial matrices of one batch and their
// products are what this adds to the J/K builders' own buffers); trial(t) makes trial t when its batch comes. The
// batches change only the screening maxima of the J/K builders (block maxima over the densities of one call).
template <class MakeTrial>
std::vector<Matrix> mo_response(SCF& scf, const Result& r, const Orbitals& orb, std::size_t count, std::size_t batch,
                                MakeTrial&& trial) {
  std::vector<Matrix> out(count);
  batch = std::max<std::size_t>(batch, 1);
  for (std::size_t b0 = 0; b0 < count; b0 += batch) {
    const std::size_t nb = std::min(batch, count - b0);
    std::vector<Matrix> X(nb);
    std::vector<double> scale(nb, 1.0);
    for (std::size_t t = 0; t < nb; ++t) {
      X[t] = trial(b0 + t);
      const double m = la::maxabs(X[t]);
      if (m > 0) {
        scale[t] = m;
        for (double& v : X[t].a) v /= m;
      }
    }
    ResponseProducts rp = response_products(scf, r, X, ResponseSpin::Singlet);
    X.clear(), X.shrink_to_fit();
    for (std::size_t t = 0; t < nb; ++t) {
      Matrix R = std::move(rp.J[t]);
      la::axpy(R, -1.0, rp.K[t]);
      la::axpy(R, 1.0, rp.fxc[t]);
      rp.K[t] = Matrix(), rp.fxc[t] = Matrix();
      for (double& v : R.a) v *= scale[t];
      out[b0 + t] = mo_block(orb, R);
    }
  }
  return out;
}

// Gives the free pages of the heap back to the system (glibc keeps what its per-thread arenas freed; the peak of the
// next part of the Hessian would come on top). Elsewhere nothing.
void trim_heap() {
#if defined(__GLIBC__)
  malloc_trim(0);
#endif
}

// X = Cv U Co^T + Co U^T Cv^T (half the density change of the virtual-occupied rotation U, nv x no)
Matrix vo_trial(const Orbitals& orb, const Matrix& U) {
  const Matrix h = la::gemm(la::gemm(orb.Cv, false, U, false), false, orb.Co, true);
  Matrix X(orb.n, orb.n);
  for (std::size_t m = 0; m < orb.n; ++m)
    for (std::size_t l = 0; l < orb.n; ++l) X(m, l) = h(m, l) + h(l, m);
  return X;
}

}  // namespace

HessianResult hessian_analytic(SCF& scf, const Result& r, const HessianAnalyticOptions& ho) {
  const auto refuse = [](const std::string& what) { throw std::invalid_argument("hessian_analytic: " + what); };
  if (!(ho.cphf_tolerance > 0) || !std::isfinite(ho.cphf_tolerance)) refuse("cphf_tolerance must be > 0");
  if (ho.cphf_max_iterations < 1) refuse("cphf_max_iterations must be >= 1");
  if (ho.cphf_batch < 0) refuse("cphf_batch must be >= 0");
  const AnalyticHessianContext ctx = analytic_hessian_context(scf, r);
  const Molecule& mol = ctx.mol;
  const bite::Basis& basis = ctx.basis;
  FockModel& model = ctx.model;
  if (mol.atoms.empty()) refuse("no atoms");
  if (dft::XC* xc = model.xc()) {
    const dft::Functional& f = xc->functional();
    if (f.family > 1 || f.laplacian) refuse("meta-GGA functionals are not implemented (LDA, GGA and their hybrids; else hessian_fd)");
    if (f.vv10_b != 0) refuse("VV10 non-local correlation is not implemented (hessian_fd)");
  }
  // J and K as the builders of the run computed them (as SCF::gradient): four-index integrals, or density fitting
  RIBuilder* ri = dynamic_cast<RIBuilder*>(model.jk());
  RIBuilder* ri_sr = model.exchange_short() != 0 ? dynamic_cast<RIBuilder*>(model.jk_short()) : nullptr;
  if (ri_sr)
    refuse("density-fitted short-range exchange (a range-separated hybrid with jk = RI) is not implemented; use exact "
           "integrals (jk = Direct or Stored) or hessian_fd");
  const bool k_fitted = ri && model.exchange_full() != 0;
  const auto t_start = std::chrono::steady_clock::now();
  auto t0 = t_start;
  const auto lap = [&](const char* what) {
    trim_heap();
    if (ho.verbosity > 0)
      std::printf("hessian_analytic: %-28s %9.2f s%s\n", what, seconds_since(t0), rss_text().c_str()), std::fflush(stdout);
    t0 = std::chrono::steady_clock::now();
  };

  const std::size_t nat = mol.atoms.size(), n3 = 3 * nat, n = basis.nbf(), nn = n * n;
  const int natom = static_cast<int>(nat);
  const Orbitals orb = pseudo_canonical(r.wfn);
  const std::size_t no = orb.no, nv = orb.nv;
  bite::ExecOptions e;
  e.nthreads = ctx.opt.threads;
  e.screening.threshold = ctx.opt.integral_threshold;
  const double ax = model.exchange_full(), bx = model.exchange_short(), omega = model.exchange_omega();
  // Memory (docs/hessian-analytic.md, "Memory"): what the SCF object keeps (J/K tensors, the XC object's AO cache and
  // buffers, the SCF matrices) is taken off memory_mb; 3/4 of the rest bounds each large work array of the Hessian (the
  // thread counts of the derivative Fock and XC accumulators, BITE's pair views of the four-index second derivatives,
  // the dense RI tensors). A part is refused only when one thread's arrays exceed 3/4 of memory_mb (as before). The
  // CPHF trials go in batches whose matrices fit 1/4 of memory_mb (the J/K builders' buffers take the other 3/4).
  const double mb = 1048576.0, limit = 0.75 * ctx.opt.memory_mb * mb;
  double held = 0;
  {
    const FockModel::MemoryPlan& plan = model.memory_plan();
    held = plan.jk + plan.jk_sr + plan.scf;
    if (const dft::XC* xc = model.xc()) held += static_cast<double>(xc->ao_cache_bytes() + xc->buffer_bytes());
  }
  const double budget = 0.75 * std::max(0.0, ctx.opt.memory_mb * mb - held);
  // per trial: the trial and its scaled copy, J, K, fxc of response_products and their sum (doubles of nbf^2)
  const std::size_t cphf_batch =
      ho.cphf_batch > 0 ? static_cast<std::size_t>(ho.cphf_batch)
                        : std::max<std::size_t>(1, static_cast<std::size_t>(0.25 * ctx.opt.memory_mb * mb / (8.0 * 10.0 * static_cast<double>(n * n))));
  e.buffer_bytes = static_cast<std::size_t>(std::max(budget, 64.0 * mb));
  if (ho.verbosity > 0)
    std::printf("hessian_analytic: memory_mb %.0f, kept by the SCF %.0f MB, work arrays %.0f MB, CPHF batches of %zu of %zu\n",
                ctx.opt.memory_mb, held / mb, budget / mb, cphf_batch, n3), std::fflush(stdout);

  const Matrix P = r.wfn.total_density();
  Matrix W = la::gemm(la::gemm(r.wfn.D[0], false, r.wfn.F[0], false), false, r.wfn.D[0], false);
  for (double& v : W.a) v *= 2;
  std::vector<bite::PointCharge> nuclei;
  for (std::size_t i = 0; i < nat; ++i) nuclei.push_back({mol.z_eff(i), mol.atoms[i].position});

  // ---- (1) second derivative at fixed density ----
  std::vector<double> H(n3 * n3, 0.0), t(n3 * n3, 0.0);
  for (std::size_t a = 0; a < nat; ++a)
    for (std::size_t b = 0; b < a; ++b) {
      const auto &p = mol.atoms[a].position, &q = mol.atoms[b].position;
      const double d[3] = {p[0] - q[0], p[1] - q[1], p[2] - q[2]};
      const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2], rr = std::sqrt(r2), zz = mol.z_eff(a) * mol.z_eff(b);
      for (int x = 0; x < 3; ++x)
        for (int y = 0; y < 3; ++y) {
          const double v = zz * (3 * d[x] * d[y] / (r2 * r2 * rr) - (x == y ? 1.0 / (r2 * rr) : 0.0));
          H[(3 * a + x) * n3 + 3 * a + y] += v, H[(3 * b + x) * n3 + 3 * b + y] += v;
          H[(3 * a + x) * n3 + 3 * b + y] -= v, H[(3 * b + x) * n3 + 3 * a + y] -= v;
        }
    }
  bite::kinetic_hessian(basis, P.a.data(), natom, t.data(), e);
  add_scaled(H, 1.0, t);
  bite::nuclear_hessian(basis, nuclei, P.a.data(), {}, natom, t.data(), e);
  add_scaled(H, 1.0, t);
  bite::overlap_hessian(basis, W.a.data(), natom, t.data(), e);
  add_scaled(H, -1.0, t);
  if (!ctx.ecp.empty()) {
    bite::ecp_hessian(basis, ctx.ecp, P.a.data(), natom, t.data(), e);
    add_scaled(H, 1.0, t);
  }
  lap("one-electron second deriv.");
  {
    const double cj = 0.5, ck = -0.25 * ax, cs = -0.25 * bx;
    const bool j4 = !ri, k4 = ax != 0 && !k_fitted;
    if (j4 || k4) {
      bite::coulomb_4c_hessian(basis, 1, P.a.data(), P.a.data(), j4 ? &cj : nullptr, k4 ? &ck : nullptr, natom, t.data(), e);
      add_scaled(H, 1.0, t);
    }
    if (bx != 0) {
      bite::ExecOptions es = e;
      es.omega = -omega;
      bite::coulomb_4c_hessian(basis, 1, P.a.data(), P.a.data(), nullptr, &cs, natom, t.data(), es);
      add_scaled(H, 1.0, t);
    }
  }
  lap("two-electron second deriv.");

  // ---- skeleton derivative matrices F^x = h^x + G^x[P] and S^x, as nmo x nocc MO blocks ----
  std::vector<Matrix> Fmo(n3), Smo(n3);
  {
    const std::vector<int> ao_atom = function_atoms(basis);
    std::vector<Matrix> Fx(n3, Matrix(n, n));
    {
      const std::vector<double> dS = bite::overlap_deriv(basis, e), dT = bite::kinetic_deriv(basis, e);  // [3][mu][nu], d/dA_mu
      Matrix Sx(n, n);
      for (std::size_t a = 0; a < nat; ++a)
        for (int x = 0; x < 3; ++x) {
          std::fill(Sx.a.begin(), Sx.a.end(), 0.0);
          Matrix& F = Fx[3 * a + x];
          for (std::size_t mu = 0; mu < n; ++mu) {
            if (ao_atom[mu] != static_cast<int>(a)) continue;
            for (std::size_t nu = 0; nu < n; ++nu) {
              const double s = dS[(x * n + mu) * n + nu], k = dT[(x * n + mu) * n + nu];
              Sx(mu, nu) += s, Sx(nu, mu) += s;
              F(mu, nu) += k, F(nu, mu) += k;
            }
          }
          Smo[3 * a + x] = mo_block(orb, Sx);
        }
    }
    std::vector<int> atoms(nat);
    for (std::size_t a = 0; a < nat; ++a) atoms[a] = static_cast<int>(a);
    {
      const std::vector<double> dV = bite::nuclear_deriv_atoms(basis, nuclei, {}, atoms, e);  // [atom][3][mu][nu]
      for (std::size_t k = 0; k < n3; ++k)
        for (std::size_t i = 0; i < nn; ++i) Fx[k].a[i] += dV[k * nn + i];
    }
    if (!ctx.ecp.empty()) {
      const std::vector<double> dU = bite::ecp_deriv_atoms(basis, ctx.ecp, atoms, e);
      for (std::size_t k = 0; k < n3; ++k)
        for (std::size_t i = 0; i < nn; ++i) Fx[k].a[i] += dU[k * nn + i];
    }
    lap("one-electron first deriv.");
    if (dft::XC* xc = model.xc()) {  // E_xc^xy and V_xc^x at fixed density, the grid held fixed
      const double per_thread = 8.0 * (static_cast<double>(n3 + 3) * static_cast<double>(nn) + static_cast<double>(n3 * n3));
      xc->hessian(mol, r.wfn.D[0], per_thread <= limit ? std::max(budget, per_thread) : budget, H, Fx);
      lap("XC second derivatives");
    }
    const double cj = ri ? 0.0 : 1.0, ck = k_fitted ? 0.0 : -0.5 * ax;
    if (cj != 0 || ck != 0) add_jk_deriv_exact(basis, P, cj, ck, 0.0, ctx.opt.integral_threshold, ctx.opt.threads, budget, limit, Fx);
    if (bx != 0) add_jk_deriv_exact(basis, P, 0.0, -0.5 * bx, -omega, ctx.opt.integral_threshold, ctx.opt.threads, budget, limit, Fx);
    lap("derivative Fock matrices");
    for (std::size_t k = 0; k < n3; ++k) Fmo[k] = mo_block(orb, Fx[k]);
  }
  if (ri) {
    add_ri_parts(basis, *ri, orb, P, ax, k_fitted, ctx.opt.threads, budget, H, Fmo);
    lap("density-fitted J/K parts");
  }

  // ---- coupled-perturbed equations, all 3N right-hand sides ----
  // fixed part of the first-order density: dP_oo = -1/2 P S^y P = 2 X0, X0 = -Co S^y_oo Co^T
  std::vector<Matrix> R0;
  {
    R0 = mo_response(scf, r, orb, n3, cphf_batch, [&](std::size_t k) {
      Matrix Soo(no, no);
      for (std::size_t i = 0; i < no; ++i)
        for (std::size_t j = 0; j < no; ++j) Soo(i, j) = -Smo[k](i, j);
      return la::gemm(la::gemm(orb.Co, false, Soo, false), false, orb.Co, true);
    });
  }
  std::vector<Matrix> U(n3, Matrix(nv, no)), RU(n3, Matrix(n, no)), res(n3, Matrix(nv, no)), dir(n3);
  std::vector<double> rz(n3, 0.0);
  std::vector<std::size_t> active;
  Matrix z(nv, no), Ap(nv, no);
  for (std::size_t a = 0; a < nv; ++a)
    for (std::size_t i = 0; i < no; ++i)
      if (!(orb.eps[no + a] - orb.eps[i] > 0)) refuse("the orbital energies are not in aufbau order (occupied above virtual)");
  for (std::size_t k = 0; k < n3; ++k) {
    for (std::size_t a = 0; a < nv; ++a)
      for (std::size_t i = 0; i < no; ++i)
        res[k](a, i) = -(Fmo[k](no + a, i) - orb.eps[i] * Smo[k](no + a, i) + R0[k](no + a, i));
    dir[k] = Matrix(nv, no);
    for (std::size_t a = 0; a < nv; ++a)
      for (std::size_t i = 0; i < no; ++i) dir[k](a, i) = res[k](a, i) / (orb.eps[no + a] - orb.eps[i]);
    rz[k] = la::dot(res[k], dir[k]);
    if (la::maxabs(res[k]) >= ho.cphf_tolerance) active.push_back(k);
  }
  int iterations = 0;
  while (!active.empty() && nv > 0) {
    if (iterations == ho.cphf_max_iterations)
      throw std::runtime_error("hessian_analytic: the coupled-perturbed equations did not converge in " +
                               std::to_string(iterations) + " iterations (" + std::to_string(active.size()) +
                               " right-hand sides left; an unstable or nearly unstable reference?)");
    ++iterations;
    const std::vector<Matrix> Rp =
        mo_response(scf, r, orb, active.size(), cphf_batch, [&](std::size_t q) { return vo_trial(orb, dir[active[q]]); });
    std::vector<std::size_t> still;
    double worst = 0;
    for (std::size_t q = 0; q < active.size(); ++q) {
      const std::size_t k = active[q];
      for (std::size_t a = 0; a < nv; ++a)
        for (std::size_t i = 0; i < no; ++i) Ap(a, i) = (orb.eps[no + a] - orb.eps[i]) * dir[k](a, i) + Rp[q](no + a, i);
      const double pAp = la::dot(dir[k], Ap);
      if (!(pAp > 0))
        throw std::runtime_error("hessian_analytic: the orbital Hessian is not positive definite (an unstable reference); "
                                 "the coupled-perturbed equations cannot be solved");
      const double alpha = rz[k] / pAp;
      la::axpy(U[k], alpha, dir[k]);
      la::axpy(RU[k], alpha, Rp[q]);
      la::axpy(res[k], -alpha, Ap);
      const double rmax = la::maxabs(res[k]);
      worst = std::max(worst, rmax);
      if (rmax < ho.cphf_tolerance) continue;
      for (std::size_t a = 0; a < nv; ++a)
        for (std::size_t i = 0; i < no; ++i) z(a, i) = res[k](a, i) / (orb.eps[no + a] - orb.eps[i]);
      const double rz_new = la::dot(res[k], z), beta = rz_new / rz[k];
      rz[k] = rz_new;
      for (std::size_t i = 0; i < nv * no; ++i) dir[k].a[i] = z.a[i] + beta * dir[k].a[i];
      still.push_back(k);
    }
    if (ho.verbosity > 0)
      std::printf("hessian_analytic: CPHF iteration %2d, %3zu right-hand sides, max residual %.2e\n", iterations, active.size(), worst),
          std::fflush(stdout);
    active = std::move(still);
  }
  model.release_response();
  lap("coupled-perturbed equations");

  // ---- (2) response part: 4 F^x_pi U^y_pi - 4 S^x_pi U^y_pi eps_i - 2 S^x_ij eps^y_ij ----
  Matrix Hm(n3, n3);
  Hm.a = H;
  {
    Matrix Uf(n, no), E1(no, no);
    for (std::size_t y = 0; y < n3; ++y) {
      for (std::size_t j = 0; j < no; ++j)
        for (std::size_t i = 0; i < no; ++i) {
          Uf(j, i) = -0.5 * Smo[y](j, i);
          E1(i, j) = Fmo[y](i, j) + R0[y](i, j) + RU[y](i, j) - 0.5 * (orb.eps[i] + orb.eps[j]) * Smo[y](i, j);
        }
      for (std::size_t a = 0; a < nv; ++a)
        for (std::size_t i = 0; i < no; ++i) Uf(no + a, i) = U[y](a, i);
      for (std::size_t x = 0; x < n3; ++x) {
        double s = 0;
        for (std::size_t p = 0; p < n; ++p)
          for (std::size_t i = 0; i < no; ++i) s += 4 * (Fmo[x](p, i) - orb.eps[i] * Smo[x](p, i)) * Uf(p, i);
        for (std::size_t i = 0; i < no; ++i)
          for (std::size_t j = 0; j < no; ++j) s -= 2 * Smo[x](i, j) * E1(i, j);
        Hm(x, y) += s;
      }
    }
  }
  HessianResult out;
  for (std::size_t i = 0; i < n3; ++i)
    for (std::size_t j = 0; j < i; ++j) {
      out.asymmetry = std::max(out.asymmetry, 0.5 * std::abs(Hm(i, j) - Hm(j, i)));
      Hm(i, j) = Hm(j, i) = 0.5 * (Hm(i, j) + Hm(j, i));
    }
  out.molecule = mol;
  out.energy = r.energy;
  out.gradient = scf.gradient(r, false);
  out.hessian = std::move(Hm);
  out.evaluations = 1;
  out.cphf_iterations = iterations;
  out.scf = r;
  if (ho.verbosity > 0)
    std::printf("hessian_analytic: total %.2f s, %d CPHF iterations, asymmetry %.2e\n", seconds_since(t_start), iterations, out.asymmetry),
        std::fflush(stdout);
  return out;
}

HessianResult hessian_analytic(const Molecule& m, const std::string& basis, const Options& o, const HessianAnalyticOptions& ho) {
  Molecule m0 = m;
  m0.ncore.clear();  // set_ecp sets it again
  SCF scf(m0, load_basis(m0, basis), o);
  std::vector<bite::EcpCenter> ecp = load_ecp(m0, basis);
  if (!ecp.empty()) scf.set_ecp(std::move(ecp));
  const Result r = scf.run();
  return hessian_analytic(scf, r, ho);
}

}  // namespace dusk
