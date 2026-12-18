#include "x2c/x2c.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <bite/drivers.hpp>
#include <bite/relativistic.hpp>

#include "core/linalg.hpp"

namespace dusk {
namespace {

// exponents equal to 9 decimals are one primitive (pyscf's decontract_basis: numpy.unique(es.round(9)))
bool same_exponent(double a, double b) { return std::round(a * 1e9) == std::round(b * 1e9); }

// The decontracted basis: per atom (owner index and centre) and l one primitive shell per distinct exponent, and
// C (n_prim x nbf) with chi_mu = sum_p C(p, mu) phi_p, phi_p the primitive functions of `prim`.
struct Decontracted {
  bite::Basis prim;
  Matrix C;
};

Decontracted decontract(const bite::Basis& basis) {
  constexpr int L = bite::max_angular_momentum + 1;
  struct Site {
    int atom;
    std::array<double, 3> R;
    std::array<std::vector<double>, L> exps;   // distinct, descending
    std::array<std::vector<std::size_t>, L> shell;  // index of the primitive shell of exps[l][k]
  };
  std::vector<Site> sites;
  std::vector<std::size_t> site_of(basis.nshell());
  for (std::size_t i = 0; i < basis.nshell(); ++i) {
    const bite::ShellView v = basis.shell(i);
    const std::array<double, 3> R{v.center[0], v.center[1], v.center[2]};
    std::size_t s = 0;
    while (s < sites.size() && !(sites[s].atom == v.atom && sites[s].R == R)) ++s;
    if (s == sites.size()) sites.push_back({v.atom, R, {}, {}});
    site_of[i] = s;
    for (int p = 0; p < v.nprim; ++p) sites[s].exps[v.l].push_back(v.exps[p]);
  }
  std::vector<bite::Shell> shells;
  for (Site& s : sites)
    for (int l = 0; l < L; ++l) {
      auto& e = s.exps[l];
      std::sort(e.begin(), e.end(), std::greater<double>());
      e.erase(std::unique(e.begin(), e.end(), same_exponent), e.end());
      for (double a : e) {
        s.shell[l].push_back(shells.size());
        bite::Shell sh;
        sh.l = l;
        sh.center = s.R;
        sh.exponents = {a};
        sh.coefficients = {1.0};
        sh.ncontr = 1;
        sh.atom = s.atom;
        shells.push_back(std::move(sh));
      }
    }
  Decontracted d{bite::Basis(std::move(shells), basis.angular(), basis.normalization()), Matrix()};
  d.C = Matrix(d.prim.nbf(), basis.nbf());
  for (std::size_t i = 0; i < basis.nshell(); ++i) {
    const bite::ShellView v = basis.shell(i);
    const Site& s = sites[site_of[i]];
    for (int p = 0; p < v.nprim; ++p) {
      const auto& e = s.exps[v.l];
      const std::size_t k = std::find_if(e.begin(), e.end(), [&](double a) { return same_exponent(a, v.exps[p]); }) - e.begin();
      // the same normalisation mode on both sides: the ratio of the internal coefficients is the coefficient of the
      // (normalised, for Unit) primitive in the contracted function, the same for every component m
      const bite::ShellView pv = d.prim.shell(s.shell[v.l][k]);
      for (int c = 0; c < v.ncontr; ++c) {
        const double r = v.coefs[c * v.nprim + p] / pv.coefs[0];
        for (int m = 0; m < v.nfunc_per_contr; ++m) d.C(pv.offset + m, v.offset + c * v.nfunc_per_contr + m) += r;
      }
    }
  }
  return d;
}

Matrix square(std::size_t n, std::vector<double> v) {
  Matrix m(n, n);
  m.a = std::move(v);
  return m;
}

}  // namespace

Matrix x2c_core_hamiltonian(const bite::Basis& basis, std::span<const bite::PointCharge> nuclei, const Options& opt) {
  const double c = opt.light_speed;
  if (!(std::isfinite(c) && c > 0)) throw std::invalid_argument("X2C: Options::light_speed must be finite and > 0");
  const Decontracted d = decontract(basis);
  const bite::Basis& P = d.prim;
  const std::size_t np = P.nbf();
  bite::ExecOptions e;
  e.nthreads = opt.threads;
  e.screening.threshold = opt.integral_threshold;
  const Matrix S = square(np, bite::overlap(P, e)), T = square(np, bite::kinetic(P, e)),
               V = square(np, bite::nuclear(P, nuclei, e)), W = square(np, bite::pnucp(P, nuclei, e));

  // the metric diag(S, T / 2c^2) by canonical orthogonalisation of S and of T (scaled after, so that the threshold
  // refers to T); both are positive definite for a basis that is not linearly dependent
  constexpr double kDrop = 1e-14;
  const Matrix Xs = la::orthogonalizer(S, kDrop);
  Matrix Xt = la::orthogonalizer(T, kDrop);
  for (double& x : Xt.a) x *= std::sqrt(2.0) * c;
  const std::size_t ns = Xs.cols, nt = Xt.cols, n2 = ns + nt;
  Matrix Wm = T;  // W / 4c^2 - T
  for (std::size_t i = 0; i < Wm.a.size(); ++i) Wm.a[i] = W.a[i] * (0.25 / (c * c)) - T.a[i];
  const Matrix hLL = la::gemm(la::gemm(Xs, true, V, false), false, Xs, false);
  const Matrix hLS = la::gemm(la::gemm(Xs, true, T, false), false, Xt, false);
  const Matrix hSS = la::gemm(la::gemm(Xt, true, Wm, false), false, Xt, false);
  Matrix H(n2, n2);
  for (std::size_t i = 0; i < ns; ++i) {
    for (std::size_t j = 0; j < ns; ++j) H(i, j) = hLL(i, j);
    for (std::size_t j = 0; j < nt; ++j) H(i, ns + j) = H(ns + j, i) = hLS(i, j);
  }
  for (std::size_t i = 0; i < nt; ++i)
    for (std::size_t j = 0; j < nt; ++j) H(ns + i, ns + j) = hSS(i, j);
  std::vector<double> w;
  const Matrix Y = la::eigh(std::move(H), w);

  // electronic solutions: above -c^2 (the positronic ones lie near -2c^2); their large components A = Xs Y_L
  std::vector<std::size_t> el;
  for (std::size_t j = 0; j < n2; ++j)
    if (w[j] > -c * c) el.push_back(j);
  if (el.empty()) throw std::runtime_error("X2C: no electronic solution of the modified Dirac equation");
  const std::size_t ne = el.size();
  Matrix YL(ns, ne);
  std::vector<double> E(ne);
  for (std::size_t k = 0; k < ne; ++k) {
    E[k] = w[el[k]];
    for (std::size_t i = 0; i < ns; ++i) YL(i, k) = Y(i, el[k]);
  }
  const Matrix A = la::gemm(Xs, false, YL, false);  // np x ne
  const Matrix AtS = la::gemm(A, true, S, false);   // ne x np

  // renormalisation to the large-component metric: R = (A^T S A)^-1/2 A^T S, h = R^T E R
  std::vector<double> m;
  const Matrix U = la::eigh(la::gemm(AtS, false, A, false), m);
  Matrix Um(ne, ne);  // U m^-1/2 over the kept eigenvalues
  for (std::size_t k = 0; k < ne; ++k)
    if (m[k] > kDrop)
      for (std::size_t i = 0; i < ne; ++i) Um(i, k) = U(i, k) / std::sqrt(m[k]);
  const Matrix R = la::gemm(la::gemm(Um, false, U, true), false, AtS, false);  // ne x np
  Matrix ER = R;
  for (std::size_t k = 0; k < ne; ++k)
    for (std::size_t j = 0; j < np; ++j) ER(k, j) *= E[k];
  const Matrix h1 = la::gemm(R, true, ER, false);
  Matrix h = la::gemm(la::gemm(d.C, true, h1, false), false, d.C, false);
  for (std::size_t i = 0; i < h.rows; ++i)
    for (std::size_t j = 0; j < i; ++j) h(i, j) = h(j, i) = 0.5 * (h(i, j) + h(j, i));
  return h;
}

}  // namespace dusk
