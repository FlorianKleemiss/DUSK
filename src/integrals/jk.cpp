#include "integrals/jk.hpp"
#include "integrals/jk_builders.hpp"
#include "core/linalg.hpp"
#include "cosx/cosx.hpp"
#include "x2c/x2c.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <stdexcept>
#include <string>

#include <bite/drivers.hpp>
#include <bite/fock.hpp>

#include <omp.h>

namespace dusk {
namespace {

bite::ExecOptions exec(const Options& opt) {
  bite::ExecOptions e;
  e.nthreads = opt.threads;
  e.screening.threshold = opt.integral_threshold;
  // bite::build_jk's accumulation buffers within the J/K share of the limit (3/4, as RI and stored); at least one buffer
  // is always allowed and the results do not depend on it
  e.buffer_bytes = static_cast<std::size_t>(0.75 * opt.memory_mb * 1048576.0);
  return e;
}

Matrix wrap(const bite::Basis& b, std::vector<double> v) {
  Matrix m(b.nbf(), b.nbf());
  m.a = std::move(v);
  return m;
}

// bite::build_jk's chunk buffers (one J and K plane set each) in flight at most, per thread: a chunk starts only once
// the chunk this many places before it is folded. Alanine def2-TZVP B3LYP, 16 threads, the cap at 3/4 of memory_mb:
// 23 (RKS) and 32 (UKS) buffers were alive at the peak, i.e. 1.5-2 per thread
constexpr std::size_t kDirectBuffersPerThread = 4;

class DirectJK final : public JKBuilder {
 public:
  DirectJK(const bite::Basis& basis, const Options& opt, double omega, const BasisSymmetry* sym = nullptr)
      : basis_(basis), exec_(exec(opt)), threads_(opt.threads > 0 ? opt.threads : omp_get_max_threads()), images_(sym) {
    exec_.omega = omega;
  }

  void build(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K) override { run(D, J, K, exec_); }
  void build_nonsymmetric(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K) override {
    if (images_.order > 1) throw std::logic_error("DirectJK: a builder of the unique quartets takes symmetric densities only");
    bite::ExecOptions e = exec_;
    e.nonsymmetric_k = true;
    run(D, J, K, e);
  }
  /// The chunk buffers of a build of J and K for two densities (both spins), the most an SCF build holds
  std::size_t memory_bytes(std::size_t = 0) const override { return window_bytes(2, true, true); }
  std::size_t held_bytes() const override { return 0; }
  /// A smaller window of chunk buffers (never 0: bite always allows one buffer)
  void limit_memory(std::size_t bytes) override { exec_.buffer_bytes = std::min(exec_.buffer_bytes, std::max<std::size_t>(bytes, 1)); }

 private:
  // kDirectBuffersPerThread buffers a thread for nd densities, within the J/K share (exec_.buffer_bytes); results do
  // not depend on it (bite::ExecOptions::buffer_bytes)
  std::size_t window_bytes(std::size_t nd, bool J, bool K) const {
    const std::size_t n = basis_.nbf(), buf = ((J ? nd : 0) + (K ? nd : 0)) * n * n * sizeof(double);
    return std::min(exec_.buffer_bytes, kDirectBuffersPerThread * (std::size_t)std::max(threads_, 1) * buf);
  }
  void run(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K, bite::ExecOptions e) {
    const std::size_t n = basis_.nbf(), nd = D.size(), nn = n * n;
    e.buffer_bytes = window_bytes(nd, J != nullptr, K != nullptr);
    std::vector<double> d(nd * nn), j(J ? nd * nn : 0), k(K ? nd * nn : 0);
    for (std::size_t s = 0; s < nd; ++s) std::copy(D[s].a.begin(), D[s].a.end(), d.begin() + s * nn);
    const bite::ShellSymmetry sym = images_.get();
    bite::build_jk(basis_, nd, d.data(), J ? j.data() : nullptr, K ? k.data() : nullptr, e, &sym);
    auto split = [&](const std::vector<double>& v, std::vector<Matrix>& out) {
      out.assign(nd, Matrix(n, n));
      for (std::size_t s = 0; s < nd; ++s) std::copy(v.begin() + s * nn, v.begin() + (s + 1) * nn, out[s].a.begin());
    };
    if (J) split(j, *J);
    if (K) split(k, *K);
  }

  const bite::Basis& basis_;
  bite::ExecOptions exec_;
  int threads_;
  ShellImages images_;
};

class CallbackJK final : public JKBuilder {
 public:
  CallbackJK(std::function<void(const Matrix*, int, Matrix*, Matrix*)> fn, std::size_t n) : fn_(std::move(fn)), n_(n) {}

  void build(const std::vector<Matrix>& D, std::vector<Matrix>* J, std::vector<Matrix>* K) override {
    const std::size_t nd = D.size();
    if (nd == 0 || nd > 2) throw std::invalid_argument("external J/K builder: 1 or 2 densities expected");
    for (const Matrix& d : D)
      if (d.rows != n_ || d.cols != n_) throw std::invalid_argument("external J/K builder: density is not nbf x nbf");
    // the callback always gets J (the contract has it non-null); K only when requested
    std::vector<Matrix> j(nd, Matrix(n_, n_)), k(K ? nd : 0, Matrix(n_, n_));
    fn_(D.data(), (int)nd, j.data(), K ? k.data() : nullptr);
    auto check = [&](const std::vector<Matrix>& v, const char* what) {
      for (const Matrix& m : v)
        if (m.rows != n_ || m.cols != n_ || m.a.size() != n_ * n_)
          throw std::runtime_error(std::string("external J/K builder resized ") + what);
    };
    check(j, "J");
    check(k, "K");
    if (J) *J = std::move(j);
    if (K) *K = std::move(k);
  }

 private:
  std::function<void(const Matrix*, int, Matrix*, Matrix*)> fn_;
  std::size_t n_;
};

}  // namespace

void JKBuilder::build_nonsymmetric(const std::vector<Matrix>&, std::vector<Matrix>*, std::vector<Matrix>*) {
  throw std::invalid_argument("J/K of a non-symmetric density: the host builder of SCF::set_jk_builder takes symmetric "
                              "densities only");
}

OneElectron one_electron(const bite::Basis& basis, std::span<const bite::PointCharge> nuclei, const Options& opt) {
  const auto e = exec(opt);
  OneElectron oe{wrap(basis, bite::overlap(basis, e)), wrap(basis, bite::kinetic(basis, e)),
                 wrap(basis, bite::nuclear(basis, nuclei, e))};
  if (opt.relativity == Relativity::X2C) {  // T becomes h_X2C - V, so that T + V is the X2C Hamiltonian
    oe.T = x2c_core_hamiltonian(basis, nuclei, opt);
    la::axpy(oe.T, -1.0, oe.V);
  }
  return oe;
}

std::unique_ptr<JKBuilder> make_direct_jk(const bite::Basis& basis, const Options& opt, double omega,
                                          std::shared_ptr<const BasisSymmetry> sym) {
  return std::make_unique<DirectJK>(basis, opt, omega, sym.get());
}

std::unique_ptr<JKBuilder> make_callback_jk(std::function<void(const Matrix*, int, Matrix*, Matrix*)> fn, std::size_t nbf) {
  return std::make_unique<CallbackJK>(std::move(fn), nbf);
}

std::unique_ptr<JKBuilder> make_jk(const bite::Basis& basis, const bite::Basis* aux, const Options& opt,
                                   double omega, const Molecule* mol, bool background_save) {
  if (opt.jk == JKMethod::COSX) {
    if (mol) return make_cosx(*mol, basis, aux, opt, omega);
    Options o = opt;
    o.jk = JKMethod::Auto;
    return make_jk(basis, nullptr, o, omega);
  }
  const JKMethod m = resolve_jk_method(basis, aux != nullptr, opt, omega);
  if (m == JKMethod::RI && !aux) throw std::invalid_argument("JKMethod::RI needs an auxiliary basis: call SCF::set_aux_basis");
  // single-precision B: Options::ri_single_precision; the environment variable DUSK_RI_SINGLE (any value) also switches it on
  if (m == JKMethod::RI)
    return std::make_unique<RIBuilder>(basis, *aux, opt, omega, opt.ri_single_precision || std::getenv("DUSK_RI_SINGLE") != nullptr);
  // stored integrals over memory_mb (explicit Stored, or Auto without an auxiliary basis): on disk (SpilledJK) unless
  // spill is Never, then integral-direct; never an error
  if (m == JKMethod::Stored || (m == JKMethod::Direct && opt.jk == JKMethod::Auto)) {
    const std::size_t bytes = stored_jk_bytes(basis, opt, omega);
    if (static_cast<double>(bytes) > opt.memory_mb * 1048576.0) {
      if (opt.spill != Spill::Never)
        return std::make_unique<SpilledJK>(basis, opt, omega, bytes, std::make_unique<DirectJK>(basis, opt, omega));
      if (m == JKMethod::Stored && opt.verbosity >= 1)
        std::printf("     stored integrals need %zu MB, memory_mb is %g, spill is Never: integral-direct J/K\n", bytes >> 20,
                    opt.memory_mb);
      return std::make_unique<DirectJK>(basis, opt, omega);
    }
  }
  // shortcut: only the 1/r tensor goes to Options::eri_file; give the range-separated one a file of its own when needed
  if (m == JKMethod::Stored && !opt.eri_file.empty() && omega == 0) {
    const std::filesystem::path file(opt.eri_file);
    wait_eri_save(file);  // a builder of this process may still be writing it
    try {
      return std::make_unique<StoredJK>(basis, opt, file);
    } catch (const std::runtime_error& e) {  // missing, stale or corrupt: bite says why
      if (opt.verbosity >= 1) std::printf("     %s; computing the integrals\n", e.what());
    }
    auto jk = std::make_unique<StoredJK>(basis, opt);
    if (background_save)
      jk->save_background(file);
    else
      jk->save(file);
    return jk;
  }
  if (m == JKMethod::Stored) return std::make_unique<StoredJK>(basis, opt, omega);
  return std::make_unique<DirectJK>(basis, opt, omega);
}

}  // namespace dusk
