#include "scf/fock.hpp"

#include "cosx/cosx.hpp"

#include "core/blas.hpp"
#include "core/linalg.hpp"
#include "core/timer.hpp"
#include "integrals/jk_builders.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <span>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

#include <omp.h>

namespace dusk {

namespace {
constexpr double kMB = 1048576.0;
// Options for a builder that may hold `bytes` of the J/K share: the builders size themselves from 3/4 of
// Options::memory_mb (RI tensor or batches and Z, integral-direct buffers, COSX plan and batches within it), so they
// get the memory_mb whose 3/4 is their share (none left: 0, i.e. the smallest batches and buffers they allow)
Options with_jk_share(const Options& opt, double bytes) {
  Options o = opt;
  o.memory_mb = std::max(bytes, 0.0) / 0.75 / kMB;
  return o;
}
}  // namespace

std::unique_ptr<JKBuilder> FockModel::make_full(const bite::Basis* aux, const Options& opt, const Molecule* mol, bool save) const {
  if (one_tensor_)
    return std::make_unique<RIBuilder>(*basis_, *aux, opt, 0.0, opt.ri_single_precision || std::getenv("DUSK_RI_SINGLE") != nullptr,
                                       bx_ / ax_, omega_);
  return make_jk(*basis_, aux, opt, 0.0, mol, save);
}

FockModel::FockModel(const Molecule& mol, const bite::Basis& basis, const bite::Basis* aux, const Options& opt,
                     const Matrix& H, const std::vector<Term>& terms, bool unrestricted, JKCallback external_jk,
                     const bite::Basis* hessian_aux)
    : H_(H), terms_(terms), uhf_(unrestricted), enuc_(mol.nuclear_repulsion()), mol_(&mol), basis_(&basis), haux_(nullptr), opt_(opt) {
  const bool hooked = (bool)external_jk;
  hooked_ = hooked;
  // redundant when the Fock builds are RI already: then the response uses them (a host J/K hook is never RI)
  if (opt.hessian_df && hessian_aux && (hooked || resolve_jk_method(basis, aux != nullptr, opt, 0.0) != JKMethod::RI))
    haux_ = hessian_aux;
  opt_.jk = JKMethod::RI;
  // Kohn-Sham: exact exchange ax K(1/r) + bx K(erfc(omega r)/r), plus Vxc; HF is ax = 1
  std::string method_lc = opt.method;
  for (char& c : method_lc) c = (char)std::tolower((unsigned char)c);
  const bool ks = method_lc != "hf";
  dft::Functional fun;
  if (ks) {
    fun = dft::parse_functional(opt.method);
    ax_ = fun.alpha, bx_ = fun.beta;
    if (bx_ != 0 && hooked)
      throw std::invalid_argument("set_jk_builder: method '" + opt.method +
                                  "' has range-separated exact exchange, which needs a long-range K the external builder cannot give");
  }
  omega_ = -fun.omega;
  one_tensor_ = opt.ri_rsh_one_tensor && bx_ != 0 && ax_ > 0 && ax_ + bx_ > 0.05 * ax_ && aux && !hooked &&
                resolve_jk_method(basis, true, opt, 0.0) == JKMethod::RI;
  // One budget for the SCF stage (MemoryPlan): the J/K builders within 3/4 of memory_mb - the K(1/r) builder first, as
  // it always was, the K(erfc) builder of a range-separated hybrid from what it leaves -, the XC object what is left
  // of memory_mb after them and the SCF's own matrices
  plan_.total = opt.memory_mb * kMB;
  const double jk_share = 0.75 * plan_.total;
  // a range-separated hybrid with RI: both tensors in core if they fit the J/K share together, else half of it each
  // (the K(1/r) builder alone in core would leave the other too little: many passes of integral-direct RI)
  bool split = false;
  if (bx_ != 0 && !one_tensor_ && aux && !hooked && resolve_jk_method(basis, true, opt, 0.0) == JKMethod::RI) {
    Timer tm("jk_setup");
    split = (double)RIBuilder::in_core_bytes(basis, *aux, opt, 0.0) + (double)RIBuilder::in_core_bytes(basis, *aux, opt, -fun.omega) >
            jk_share;
  }
  {
    Timer tm("jk_setup");
    if (hooked) {  // SCF::set_jk_builder replaces every builder; what it cannot express is refused
      if (opt.jk == JKMethod::RI)
        throw std::invalid_argument("set_jk_builder: Options::jk = RI is DUSK's own density fitting and bypasses the external builder");
      if (opt.jk == JKMethod::COSX)
        throw std::invalid_argument("set_jk_builder: Options::jk = COSX is DUSK's own semi-numerical exchange and bypasses the external builder");
      jk_ = make_callback_jk(std::move(external_jk), basis.nbf());
    } else {
      // an eri_file computed here is written in the background; SCF::run waits for it (finish_eri_save)
      Options o = split ? with_jk_share(opt, jk_share / 2) : opt;
      if (ax_ == 0 && bx_ == 0 && o.jk == JKMethod::COSX) o.jk = JKMethod::Auto;  // no exact exchange: J alone, without the COSX grid
      jk_ = make_full(aux, o, &mol, true);
    }
  }
  plan_.jk = (double)jk_->memory_bytes();
  if (auto* cx = dynamic_cast<CosxBuilder*>(jk_.get()); cx && ks) cx->set_share(ax_);
  if (bx_ != 0 && !one_tensor_) {
    Timer tm("jk_setup");
    jk_sr_ = make_jk(basis, aux, with_jk_share(opt, split ? jk_share / 2 : jk_share - plan_.jk), omega_, &mol);
    plan_.jk_sr = (double)jk_sr_->memory_bytes();
  }
  // build_response's B Co (second-order steps; RI-K in core): only within what the builders leave of the J/K share
  if (ax_ != 0) {
    // the occupied columns of build_response's factors: both spins, or the alpha orbitals of a restricted reference
    const int ne = std::max(0, mol.nelectrons());
    const std::size_t r = (std::size_t)(unrestricted ? ne : std::max(0, (ne + mol.multiplicity - 1) / 2));
    const double with = (double)jk_->memory_bytes(r);
    if (with > plan_.jk && with + plan_.jk_sr <= jk_share) plan_.response = with - plan_.jk;
  }
  jk_->limit_memory((std::size_t)std::max(0.0, jk_share - plan_.jk_sr));
  // The chunk buffers of integral-direct Fock builds are free again when a Hessian product runs, but the fitting tensor
  // stays allocated during the next Fock build: these buffers get what it leaves, at least a quarter of their window
  // (one buffer a thread)
  if (haux_) {
    double window = 0;
    for (const JKBuilder* b : {jk_.get(), jk_sr_.get()})
      if (b) window = std::max(window, (double)b->memory_bytes() - (double)b->held_bytes());
    plan_.reserved = std::max(0.0, jk_share - (double)jk_->held_bytes() - (jk_sr_ ? (double)jk_sr_->held_bytes() : 0.0) - plan_.response);
    const Options o = with_jk_share(opt_, plan_.reserved);
    double need = (double)RIBuilder::in_core_bytes(basis, *haux_, o, 0.0);
    if (jk_sr_) need += (double)RIBuilder::in_core_bytes(basis, *haux_, o, omega_);
    if (need + window / 4 > plan_.reserved) {  // batches would recompute the tensor several times per product
      if (opt.verbosity >= 1)
        std::printf("     hessian_df needs %.0f MB, memory_mb leaves %.0f: exact Hessian products\n", need / kMB, plan_.reserved / kMB);
      haux_ = nullptr;
      plan_.reserved = 0;
    } else {
      for (JKBuilder* b : {jk_.get(), jk_sr_.get()})
        if (b && b->memory_bytes() > b->held_bytes()) b->limit_memory((std::size_t)((double)b->held_bytes() + plan_.reserved - need));
      plan_.jk = (double)jk_->memory_bytes(), plan_.jk_sr = jk_sr_ ? (double)jk_sr_->memory_bytes() : 0.0;
    }
  }
  // only integral-direct builders have working memory but hold none of it
  loose_ = opt.hessian_threshold > opt.integral_threshold && jk_->memory_bytes() > 0 && jk_->held_bytes() == 0;
  // DIIS pairs, the accumulated J, K, K(erfc), Vxc and the built density, orbitals, overlap and orthogonaliser (estimate)
  const double n = (double)basis.nbf(), nd = unrestricted ? 2.0 : 1.0;
  plan_.scf = 8.0 * n * n * (nd * (2.0 * std::max(opt.diis_size, 0) + 5.0) + 10.0);
  // no more than a quarter of the total, so that it takes little from the AO cache
  if (solvent_only() && opt.reference != Reference::RestrictedOpen)
    make_model(std::min(0.25 * plan_.total, plan_.total - plan_.jk - plan_.jk_sr - plan_.response - plan_.reserved - plan_.scf));
  if (ks) {
    // with the hessian_df tensor the J/K part is the whole share: `reserved` counts the Fock builds' buffers as free
    const double jk_all = haux_ ? jk_share : plan_.jk + plan_.jk_sr + plan_.response;
    plan_.xc = std::max(0.0, plan_.total - jk_all - plan_.scf - plan_.model);
    Timer tm("xc_setup");  // grid_build is timed inside
    xc_ = std::make_unique<dft::XC>(mol, basis, opt.method, opt.grid_level, opt.threads, (opt.xc_coarse_level > 0 && opt.xc_coarse_level < opt.grid_level ? 0.75 : 1.0) * plan_.xc / kMB,
                                       opt.grid_radial_points, opt.nl_grid_level, opt.incremental_fock, unrestricted,
                                       opt.grid_pruning);
  }
  if (auto* cx = dynamic_cast<CosxBuilder*>(jk_.get()); cx && cx->coarse() && ax_ != 0) {
    // the potentials of COSX's coarse grid: what is left of memory_mb (the coarse XC grid is built later, coarse_grid())
    const double xc = xc_ ? (double)(xc_->ao_cache_bytes() + xc_->buffer_bytes() + xc_->work_bytes()) + 0.25 * plan_.xc : 0.0;
    plan_.store = std::max(0.0, plan_.total - (double)cx->base_bytes() - plan_.jk_sr - plan_.response - plan_.reserved - plan_.scf - plan_.model - xc);
    cx->set_store((std::size_t)plan_.store);
  }
  if (opt.verbosity >= 2)
    std::printf("     memory_mb %.0f: J/K %.0f MB%s, response %.0f, reserved %.0f, SCF matrices %.0f, model Hessian %.0f, XC %.0f (AO cache %.0f, "
                "buffers %.0f, work %.0f), up to %.0f for the COSX potentials\n",
                opt.memory_mb, plan_.jk / kMB,
                jk_sr_ ? (" + K(erfc) " + std::to_string((long long)(plan_.jk_sr / kMB)) + " MB").c_str() : "",
                plan_.response / kMB, plan_.reserved / kMB, plan_.scf / kMB, plan_.model / kMB, plan_.xc / kMB,
                xc_ ? (double)xc_->ao_cache_bytes() / kMB : 0.0, xc_ ? (double)xc_->buffer_bytes() / kMB : 0.0,
                xc_ ? (double)xc_->work_bytes() / kMB : 0.0, plan_.store / kMB);
}

dft::XC* FockModel::active_xc() {
  if (coarse_xc && xc_) return coarse_grid();
  if (!coarse_response) xc_coarse_.reset();
  dvxc_.clear(), dexc_ = 0;
  return xc_.get();
}

dft::XC* FockModel::coarse_grid() {
  if (!xc_coarse_) {
    Timer tm("xc_setup");
    // without VV10: its grid is the same coarse one in both objects, so it would cost here what it costs there
    xc_coarse_ = std::make_unique<dft::XC>(*mol_, *basis_, opt_.method, opt_.xc_coarse_level, opt_.threads, 0.25 * plan_.xc / kMB, 0,
                                           -1, opt_.incremental_fock, uhf_, opt_.grid_pruning);
  }
  return xc_coarse_.get();
}

// J and K of the spin densities (from the orbitals Co if given, of a response density with Y); two equal ones (UHF at a
// closed-shell solution) take one build. Built together, single-precision K rounds them differently, and a run that stays
// at a spin-restricted saddle in double leaves it (Fe(II) complex under an XCW restraint: 5e-2 Eh).
// RI Fock builds: J of the total density alone, returned in J[0]
static void build_spins(JKBuilder& jk, const std::vector<Matrix>* Co, const std::vector<Matrix>& D, std::vector<Matrix>* J,
                        std::vector<Matrix>* K, const std::vector<Matrix>* Y = nullptr) {
  auto build = [&](const std::vector<Matrix>* C, const std::vector<Matrix>* y, const std::vector<Matrix>& d) {
    if (C && y) jk.build_response(*C, *y, d, J, K);
    else if (C) jk.build_occ(*C, d, J, K);
    else jk.build(d, J, K);
  };
  if (D.size() != 2) return build(Co, Y, D);
  if (D[0].a != D[1].a || (Co && (*Co)[0].a != (*Co)[1].a)) {
    if (Y || !J || !jk.prefers_orbitals()) return build(Co, Y, D);
    Matrix Dt = D[0];
    la::axpy(Dt, 1.0, D[1]);
    if (K) Co ? jk.build_occ(*Co, D, nullptr, K) : jk.build(D, nullptr, K);
    jk.build({std::move(Dt)}, J, nullptr);
    J->push_back(Matrix(D[0].rows, D[0].cols));
    return;
  }
  const std::vector<Matrix> C1(Co ? 1 : 0, Co ? (*Co)[0] : Matrix()), Y1(Y ? 1 : 0, Y ? (*Y)[0] : Matrix());
  build(Co ? &C1 : nullptr, Y ? &Y1 : nullptr, {D[0]});
  for (std::vector<Matrix>* m : {J, K})
    if (m) m->push_back(Matrix((*m)[0]));
}

double FockModel::build(const std::vector<Matrix>& D, bool full, std::vector<Matrix>& F,
                        std::map<std::string, double>* parts, bool with_terms, const std::vector<Matrix>* Cocc, double mix) {
  const int ns = (int)D.size();
  const std::size_t n = H_.rows;
  const double w = uhf_ ? 1.0 : 2.0;  // restricted: the stored spin density stands for both spins
  // the last K must be a K of all orbitals and at least of this build's precision
  const bool linear = mix > 0 && Cocc && (ax_ != 0 || jk_sr_) && Dbuilt_.size() == D.size() && !last_occ && (!kacc_low_ || low_precision_k);
  const dft::XC::Blend blend_xc{Cocc, &Dlast_, mix, false};
  const dft::XC::Blend* const bxc = mix > 0 && Cocc ? &blend_xc : nullptr;
  if (mix > 0 && !linear) Cocc = nullptr;
  const bool occ = Cocc && (ax_ != 0 || jk_sr_ || !jk_->incremental_coulomb()) && jk_->prefers_orbitals() && (!jk_sr_ || jk_sr_->prefers_orbitals());
  const bool xc_incremental = !full;  // the SCF's schedule of full rebuilds, whatever the J/K builder prefers
  // reuse_built: D is the density of the last build, whose J/K were a full double-precision build: keep them (and its
  // Vxc if that was a full evaluation)
  const bool mixed = std::exchange(mixed_, false);
  bool same = ((std::exchange(reuse_built, false) && jk_full_) || mixed) && Dbuilt_.size() == D.size();
  for (int s = 0; same && s < ns; ++s) same = D[s].a == Dbuilt_[s].a;
  const bool low = !same && low_precision_k && ax_ != 0 && jk_->set_low_precision(true);
  struct LowOff {  // the builder back in double after this build, also when it throws
    JKBuilder* jk;
    ~LowOff() { if (jk) jk->set_low_precision(false); }
  } low_off{low ? jk_.get() : nullptr};
  const bool part = !same && occ_only_k && occ && !linear && ax_ != 0 && jk_->set_occupied_only(true);
  struct OccOff {
    JKBuilder* jk;
    ~OccOff() { if (jk) jk->set_occupied_only(false); }
  } occ_off{part ? jk_.get() : nullptr};
  full = full || occ || last_occ || (kacc_low_ && !low);  // a double K after single-precision ones: not on top of them
  const bool diff = coarse_differences && !full && !same && !low && jk_->set_differences(true);
  struct DiffOff {
    JKBuilder* jk;
    ~DiffOff() { if (jk) jk->set_differences(false); }
  } diff_off{diff ? jk_.get() : nullptr};
  std::vector<Matrix> dd = same ? std::vector<Matrix>() : D, J, K, KS;
  if (occ && linear && !same)
    for (int s = 0; s < ns; ++s)
      for (std::size_t i = 0; i < dd[s].a.size(); ++i) dd[s].a[i] = (dd[s].a[i] - mix * Dbuilt_[s].a[i]) / (1 - mix);  // Cocc Cocc^T
  else if (!full && !same)
    for (int s = 0; s < ns; ++s) la::axpy(dd[s], -1.0, Dbuilt_[s]);
  if (!same) {
    Timer tm("jk_build");
    build_spins(*jk_, occ ? Cocc : nullptr, dd, &J, ax_ != 0 ? &K : nullptr);
    if (jk_sr_) build_spins(*jk_sr_, occ ? Cocc : nullptr, dd, nullptr, &KS);
  }
  last_low = same && mixed ? kacc_low_ : low;
  if (!same) last_occ = part;
  const bool blend = occ && linear;
  kacc_low_ = low || (kacc_low_ && (!full || same || blend));
  auto accumulate = [&](std::vector<Matrix>& acc, std::vector<Matrix>& part) {
    if (blend)
      for (std::size_t s = 0; s < part.size(); ++s)
        for (std::size_t i = 0; i < part[s].a.size(); ++i) acc[s].a[i] = mix * acc[s].a[i] + (1 - mix) * part[s].a[i];
    else if (full) acc = std::move(part);
    else for (std::size_t s = 0; s < part.size(); ++s) la::axpy(acc[s], 1.0, part[s]);
  };
  if (!same) {
    accumulate(Jacc_, J);
    accumulate(Kacc_, K);
    if (full) Dfine_.clear(), Kfine_.clear();
    accumulate(KSacc_, KS);
    Dbuilt_ = D;
    jk_full_ = full && !low && !part && (!blend || jk_full_);
  }
  double exc = exc_;
  if (xc_ && !(same && xc_full_ && !mixed)) {
    dft::XC* xc = active_xc();
    Timer tm("xc");
    exc_ = xc->evaluate(D, Vxc_, xc_incremental, xc != xc_.get() && single_xc, bxc);
    Dlast_ = D;
    if (xc != xc_.get()) {
      std::vector<Matrix> Vc = Vxc_;
      const double ec = exc_;
      // the correction to first order in D, so that the energy fits its Fock matrix (a constant left 6e-6 Eh at a commutator of 1e-4)
      // (perturbed runs keep the constant: SCF::Impl::run, `plain`)
      const double first = solvent_only() ? w : 0;
      for (std::size_t s = 0; s < dvxc_.size(); ++s) la::axpy(Vxc_[s], 1.0, dvxc_[s]), exc_ += first * la::dot(dvxc_[s], D[s]);
      exc_ += dexc_;
      if (std::exchange(correct_xc, false)) {
        xc_shift = std::move(Vxc_);
        exc_shift = -exc_;
        exc_ = xc_->evaluate(D, Vxc_, xc_incremental, single_xc);
        dexc_ = exc_ - ec, exc_shift += exc_;
        dvxc_ = Vxc_;
        for (std::size_t s = 0; s < Vc.size(); ++s) {
          la::axpy(dvxc_[s], -1.0, Vc[s]);
          dexc_ -= first * la::dot(dvxc_[s], D[s]);
          for (std::size_t k = 0; k < Vc[s].a.size(); ++k) xc_shift[s].a[k] = Vxc_[s].a[k] - xc_shift[s].a[k];
        }
        if (project) project(xc_shift);  // it goes to the stored Fock matrices, which are projected
      }
    }
    exc = exc_;
    xc_full_ = !xc_incremental;
  }
  Matrix Jt = Jacc_[0];
  if (uhf_) la::axpy(Jt, 1.0, Jacc_[1]); else la::axpy(Jt, 1.0, Jacc_[0]);
  F.assign(ns, Matrix());
  for (int s = 0; s < ns; ++s) {
    F[s] = H_;
    la::axpy(F[s], 1.0, Jt);
    if (ax_ != 0) la::axpy(F[s], -ax_, Kacc_[s]);
    if (jk_sr_) la::axpy(F[s], -bx_, KSacc_[s]);
    if (xc_) la::axpy(F[s], 1.0, Vxc_[s]);
  }
  ++builds;

  Matrix Dt = D[0];
  la::axpy(Dt, 1.0, D[uhf_ ? 1 : 0]);
  double e1 = 0, ex = 0;
  for (int s = 0; s < ns; ++s) {
    e1 += w * la::dot(D[s], H_);
    // K = Kf[Df] + Kc[D - Df]: Tr D K takes the coarse grid's error of a small change times all of D (476 atoms HF: 6e-6 Eh).
    // Tr Df Kf[D - Df] = Tr (D - Df) Kf[Df] is known on the final grid; only the quadratic term is left to the coarse one
    if (ax_ != 0) ex -= 0.5 * w * ax_ * (Kfine_.empty() ? la::dot(D[s], Kacc_[s])
                                                        : la::dot(D[s], Kfine_[s]) + la::dot(D[s], Kacc_[s]) - la::dot(Dfine_[s], Kacc_[s]));
    if (jk_sr_) ex -= 0.5 * w * bx_ * la::dot(D[s], KSacc_[s]);
  }
  double epert = 0, esolv = 0;
  bool solvent = false;
  if (with_terms) term_energies.clear();
  for (const auto& t : terms_) {
    if (!with_terms) break;
    Timer tm(t.solvent ? "solvent" : "perturbation_eval");
    Matrix Fp(n, n);
    t.p->exact_evaluation(exact_terms);
    const double e = t.p->evaluate(Dt, Fp);
    if (t.solvent) {
      solvent = true;
      esolv += t.strength * e;
    } else {
      term_energies.push_back(e);
      epert += t.strength * e;
    }
    for (int s = 0; s < ns; ++s) la::axpy(F[s], t.strength, Fp);
  }
  if (project) project(F);
  const double ec = 0.5 * la::dot(Dt, Jt);
  double E = enuc_ + e1 + ec + ex + exc + epert;
  if (solvent) E += esolv;
  if (parts) {
    *parts = {{"nuclear", enuc_}, {"one_electron", e1}, {"coulomb", ec}, {"exchange", ex}, {"xc", exc}, {"perturbation", epert}};
    if (solvent) (*parts)["solvent"] = esolv;
  }
  return E;
}

double FockModel::final_exchange(const std::vector<Matrix>& D, std::vector<Matrix>& F, std::vector<Matrix>& shift) {
  std::vector<Matrix> K;
  {
    Timer tm("jk_build");
    jk_->build(D, nullptr, &K);
  }
  double dE = 0;
  shift = std::move(Kacc_);
  for (std::size_t s = 0; s < K.size(); ++s) {
    la::axpy(shift[s], -1.0, K[s]);
    for (double& v : shift[s].a) v *= ax_;
    dE += 0.5 * (uhf_ ? 1.0 : 2.0) * la::dot(D[s], shift[s]);
  }
  if (project) project(shift);  // F and the stored Fock matrices, which it is added to, are projected
  for (std::size_t s = 0; s < K.size(); ++s) la::axpy(F[s], 1.0, shift[s]);
  Kacc_ = std::move(K);
  Dfine_ = D, Kfine_ = Kacc_;
  kacc_low_ = last_low = jk_full_ = false;
  return dE;
}

namespace {
// Slater's rules: n*^2 / Zeff (bohr) of the outermost s/p shell and, in the d block, of the d shell below it
std::vector<double> valence_radii(int Z) {
  const int order[][2] = {{1, 0}, {2, 0}, {2, 1}, {3, 0}, {3, 1}, {4, 0}, {3, 2}, {4, 1}, {5, 0}, {4, 2},
                          {5, 1}, {6, 0}, {4, 3}, {5, 2}, {6, 1}, {7, 0}, {5, 3}, {6, 2}, {7, 1}};
  int occ[8][4] = {}, left = std::max(Z, 1), nv = 1;
  for (const auto& o : order) {
    const int k = std::min(left, 4 * o[1] + 2);
    occ[o[0]][o[1]] = k, left -= k;
    if (k && o[1] < 2) nv = std::max(nv, o[0]);
  }
  const double nstar[] = {0, 1, 2, 3, 3.7, 4, 4.2, 4.3};
  auto shell = [&](int n) { return occ[n][0] + occ[n][1] + occ[n][2] + occ[n][3]; };
  double s = (nv == 1 ? 0.30 : 0.35) * (occ[nv][0] + occ[nv][1] - 1) + 0.85 * shell(nv - 1);
  for (int n = 1; n < nv - 1; ++n) s += shell(n);
  std::vector<double> r{nstar[nv] * nstar[nv] / (Z - s)};
  if (nv >= 4 && occ[nv - 1][2] && !occ[nv][1]) {
    double sd = 0.35 * (occ[nv - 1][2] - 1) + occ[nv - 1][0] + occ[nv - 1][1];
    for (int n = 1; n < nv - 1; ++n) sd += shell(n);
    r.push_back(nstar[nv - 1] * nstar[nv - 1] / (Z - sd));
  }
  return r;
}

// the Coulomb builder of model_response: plain RI in memory, single precision
constexpr double kModelThreshold = 1e-8;  // of its integrals
Options model_options(Options o) {
  o.jk = JKMethod::RI, o.ri_single_precision = true, o.spill = Spill::Never, o.verbosity = 0;
  o.integral_threshold = std::max(o.integral_threshold, kModelThreshold);
  return o;
}

bite::FitOptions fit_options(const Options& opt, double omega) {
  bite::FitOptions f;
  f.exec.nthreads = opt.threads, f.exec.omega = omega, f.exec.screening.threshold = std::max(opt.integral_threshold, kModelThreshold);
  return f;
}

std::vector<float> to_float(const Matrix& A) { return std::vector<float>(A.a.begin(), A.a.end()); }

// c = op(a) b + beta c, op(a) m x k
void sgemm(bool ta, std::size_t m, std::size_t n, std::size_t k, const float* a, const float* b, float beta, float* c) {
  cblas_sgemm(CblasRowMajor, ta ? CblasTrans : CblasNoTrans, CblasNoTrans, (int)m, (int)n, (int)k, 1.0f, a, (int)(ta ? m : k), b, (int)n, beta, c, (int)n);
}
}  // namespace

// K of model_response: the fitted tensor of a few functions per atom as full square matrices in single precision. RIBuilder
// clears and sums a private K per thread and product, which cost more than the products themselves here (a sixth of an iteration)
struct FockModel::ModelK {
  std::size_t n, np;
  std::vector<float> B, G;               // [mu][P][nu]; scratch of subtract
  std::vector<std::vector<float>> H, O;  // per spin B Co [mu][P][i] and Co^T B Co [P][i][j] of the orbitals C
  std::vector<Matrix> C;

  ModelK(const bite::Basis& basis, const bite::Basis& aux, const Options& opt, double omega) : n(basis.nbf()), np(aux.nbf()), B(n * n * np) {
    const bite::FitOptions f = fit_options(opt, omega);
    const bite::DensityFitter fit(aux, f);
    const std::vector<bite::ShellPair> pairs = bite::coulomb_3c_significant_pairs(basis, aux, f.exec);
    std::vector<double> T;
    std::vector<std::size_t> at;
    for (std::size_t p0 = 0, p1; p0 < pairs.size(); p0 = p1) {  // batches of about 64 MB
      std::size_t rows = 0;
      at.clear();
      for (p1 = p0; p1 < pairs.size() && rows * np * 8 < (64u << 20); ++p1) {
        at.push_back(rows * np);
        rows += (std::size_t)basis.shell(pairs[p1].i).nfunc * basis.shell(pairs[p1].j).nfunc;
      }
      T.resize(rows * np);
      fit.b_tensor_pairs(basis, std::span<const bite::ShellPair>(pairs).subspan(p0, p1 - p0), T.data());
#pragma omp parallel for schedule(static) num_threads(opt.threads > 0 ? opt.threads : omp_get_max_threads())
      for (std::ptrdiff_t p = (std::ptrdiff_t)p0; p < (std::ptrdiff_t)p1; ++p) {
        const auto si = basis.shell(pairs[p].i), sj = basis.shell(pairs[p].j);
        const double* row = T.data() + at[p - p0];
        for (std::size_t m = si.offset; m < (std::size_t)(si.offset + si.nfunc); ++m)
          for (std::size_t v = sj.offset; v < (std::size_t)(sj.offset + sj.nfunc); ++v, row += np)
            for (std::size_t q = 0; q < np; ++q) B[(m * np + q) * n + v] = B[(v * np + q) * n + m] = (float)row[q];
      }
    }
  }

  // [P][i][j] = (A^T H)_P, H [mu][P][j]
  std::vector<float> contract(const std::vector<float>& A, const std::vector<float>& h, std::size_t no) const {
    std::vector<float> t(no * np * no), r(np * no * no);
    sgemm(true, no, np * no, n, A.data(), h.data(), 0, t.data());
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t p = 0; p < np; ++p) std::copy_n(&t[(i * np + p) * no], no, &r[(p * no + i) * no]);
    return r;
  }

  /// R[s] -= factor K[Co Y^T + Y Co^T] Co for the first ns spins. With H = B Co and G = B Y: K Co = sum_P H (Y^T H) + G (Co^T H)
  void subtract(double factor, const std::vector<Matrix>& Co, const std::vector<Matrix>& Y, std::size_t ns, std::vector<Matrix>& R) {
    C.resize(Co.size()), H.resize(Co.size()), O.resize(Co.size());
    for (std::size_t s = 0; s < ns; ++s) {
      const std::size_t no = Co[s].cols;
      if (no == 0) continue;
      if (C[s].cols != no || C[s].a != Co[s].a) {
        const std::vector<float> c = to_float(Co[s]);
        C[s] = Co[s], H[s].resize(n * np * no);
        sgemm(false, n * np, no, n, B.data(), c.data(), 0, H[s].data());
        O[s] = contract(c, H[s], no);
      }
      const std::vector<float> y = to_float(Y[s]), A = contract(y, H[s], no);
      std::vector<float> K(n * no);
      G.resize(n * np * no);
      sgemm(false, n * np, no, n, B.data(), y.data(), 0, G.data());
      sgemm(false, n, no, np * no, H[s].data(), A.data(), 0, K.data());
      sgemm(false, n, no, np * no, G.data(), O[s].data(), 1, K.data());
      for (std::size_t i = 0; i < K.size(); ++i) R[s].a[i] -= factor * K[i];
    }
  }
};
FockModel::~FockModel() = default;

bool FockModel::solvent_only() const {
  return std::all_of(terms_.begin(), terms_.end(), [](const Term& t) { return t.solvent; });
}

// The model: exponents 0.2 / r^2 as in the "ris" papers (0.4, d functions for J and p functions for K changed the
// iteration counts of 14 open-shell cases by less than 5 %). At most `bytes` of memory
void FockModel::make_model(double bytes) {
  std::vector<bite::Shell> js, ks;
  for (std::size_t a = 0; a < mol_->atoms.size(); ++a)
    for (double r : valence_radii(mol_->atoms[a].Z))
      for (int l = 0; l <= (mol_->atoms[a].Z > 2 ? 1 : 0); ++l) {
        js.push_back({l, mol_->atoms[a].position, {0.2 / (r * r)}, {1.0}, 1, (int)a});
        if (l == 0) ks.push_back(js.back());
      }
  maux_j_ = std::make_unique<bite::Basis>(std::move(js), bite::Angular::Spherical);
  maux_k_ = std::make_unique<bite::Basis>(std::move(ks), bite::Angular::Spherical);
  const double n = (double)basis_->nbf(), k = 4 * n * n * (double)maux_k_->nbf() * ((ax_ != 0) + (bx_ != 0));
  const double j = (double)RIBuilder::in_core_bytes(*basis_, *maux_j_, model_options(opt_), 0.0);
  // J alone does for closed shells (one or two iterations more in HF, none for hybrids; radical cations took a third more).
  // With J integral-direct beyond that 476 atoms took 12 iterations of 1.1 times the length against 13 of DIIS: not worth it
  model_k_ = j + k <= bytes;
  if (model_k_) plan_.model = j + k;
  else if (!uhf_ && j <= bytes) plan_.model = j;
}

void FockModel::model_response(const std::vector<Matrix>& Co, const std::vector<Matrix>& Y, const std::vector<Matrix>& dD,
                               std::vector<Matrix>& dFCo) {
  if (!mj_) {
    Timer tm("jk_setup");
    mj_ = make_jk(*basis_, maux_j_.get(), with_jk_share(model_options(opt_), plan_.model));
    if (ax_ != 0 && model_k_) mk_ = std::make_unique<ModelK>(*basis_, *maux_k_, opt_, 0.0);
    if (bx_ != 0 && model_k_) mk_sr_ = std::make_unique<ModelK>(*basis_, *maux_k_, opt_, omega_);
  }
  Timer tm("model_response");
  const std::size_t ns = dD.size();
  Matrix dDt = dD[0];
  la::axpy(dDt, 1.0, dD[uhf_ ? 1 : 0]);
  std::vector<Matrix> J;
  mj_->build({std::move(dDt)}, &J, nullptr);
  const std::size_t own = ns == 2 && Co[0].a == Co[1].a && Y[0].a == Y[1].a ? 1 : ns;  // equal spins stay equal (build_spins)
  dFCo.clear();
  for (std::size_t s = 0; s < own; ++s) dFCo.push_back(la::gemm(J[0], false, Co[s], false));
  if (mk_) mk_->subtract(ax_, Co, Y, own, dFCo);
  if (mk_sr_) mk_sr_->subtract(bx_, Co, Y, own, dFCo);
  if (own < ns) dFCo.push_back(Matrix(dFCo[0]));
}

void FockModel::response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD, std::vector<Matrix>& dF, bool exact,
                         double xc_secant, const std::vector<Matrix>* Co, const std::vector<Matrix>* Y, bool terms) {
  const int ns = (int)D.size();
  // dD is symmetric (C_o kappa C_v^T + transpose), so the symmetric-density K of the JK builders applies
  std::vector<Matrix> J, K, KS, dV;
  const bool df = haux_ && !exact, own = !exact && (haux_ || loose_);
  if (own && !hjk_) {
    Timer tm("jk_setup");
    Options o = opt_;
    if (df) o = with_jk_share(opt_, plan_.reserved);  // within what the Fock builders left of the J/K share
    else o.jk = JKMethod::Direct, o.integral_threshold = opt_.hessian_threshold;
    hjk_ = make_full(haux_, o);
    if (jk_sr_) {
      if (df) o = with_jk_share(opt_, plan_.reserved - (double)hjk_->memory_bytes());
      hjk_sr_ = make_jk(*basis_, haux_, o, omega_);
    }
  }
  {
    Timer tm("jk_build");
    // Hessian products need a self-adjoint K (JKBuilder::set_response_mode); an exact step change keeps the Fock build's K
    const ResponseModeScope rm{exact ? nullptr : (own ? hjk_ : jk_).get(), exact ? nullptr : (own ? hjk_sr_ : jk_sr_).get()};
    JKBuilder* b = (own ? hjk_ : jk_).get();
    // RI only: for COSX set_low_precision means the coarse grid
    struct LowOff {
      JKBuilder* jk;
      ~LowOff() { if (jk) jk->set_low_precision(false); }
    } low_off{low_precision_response && !exact && (df || opt_.jk == JKMethod::RI) && b->set_low_precision(true) ? b : nullptr};
    build_spins(*b, Y ? Co : nullptr, dD, &J, ax_ != 0 ? &K : nullptr, Co ? Y : nullptr);
    if (jk_sr_) build_spins(*(own ? hjk_sr_ : jk_sr_), nullptr, dD, nullptr, &KS);
  }
  if (df) ++responses_df;
  if (xc_) {
    dft::XC* xc = coarse_response && !exact ? coarse_grid() : active_xc();
    Timer tm("xc_response");
    xc->response(D, dD, dV, xc_secant, Co, Y, nullptr, exact);  // exact: the first step's length
  }
  Matrix Jt = J[0];
  la::axpy(Jt, 1.0, J[uhf_ ? 1 : 0]);
  dF.assign(ns, Jt);
  for (int s = 0; s < ns; ++s) {
    if (ax_ != 0) la::axpy(dF[s], -ax_, K[s]);
    if (jk_sr_) la::axpy(dF[s], -bx_, KS[s]);
    if (xc_) la::axpy(dF[s], 1.0, dV[s]);
  }
  ++responses;
  if (terms) term_response(D, dD, dF);
  if (project) project(dF);
}

bool FockModel::occupied_response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD, const std::vector<Matrix>& Co,
                                  const std::vector<Matrix>* Y, bool low, bool coarse, std::vector<Matrix>& G) {
  const std::size_t ns = D.size(), n = H_.rows;
  if (hooked_ || project || (xc_ && !xc_->analytic_kernel())) return false;  // project needs whole matrices
  std::vector<Matrix> dF(ns, Matrix(n, n)), J, dV;
  if (term_response(D, dD, dF, false)) return false;
  auto exchange = [&](JKBuilder* jk, double w) {
    if (!jk || w == 0) return true;
    std::vector<Matrix> V;
    const bool ok = jk->exchange_occupied(Co, dD, Y, low, V);
    for (std::size_t s = 0; ok && s < ns; ++s) la::axpy(G[s], -w, V[s]);
    return ok;
  };
  G.clear();
  for (const Matrix& c : Co) G.emplace_back(n, c.cols);
  {
    Timer tm("jk_build");
    if (!jk_->prefers_orbitals() || !exchange(jk_.get(), ax_) || !exchange(jk_sr_.get(), bx_)) return false;
    jk_->build(dD, &J, nullptr);
  }
  term_response(D, dD, dF);
  if (xc_) {
    dft::XC* xc = coarse && opt_.xc_coarse_level > 0 ? coarse_grid() : xc_.get();
    Timer tm("xc_response");
    xc->response(D, dD, dV, 0, Y ? &Co : nullptr, Y);
  }
  Matrix Jt = J[0];
  la::axpy(Jt, 1.0, J[uhf_ ? 1 : 0]);
  for (std::size_t s = 0; s < ns; ++s) {
    la::axpy(dF[s], 1.0, Jt);
    if (xc_) la::axpy(dF[s], 1.0, dV[s]);
    la::axpy(G[s], 1.0, la::gemm(dF[s], false, Co[s], false));
  }
  ++responses;
  return true;
}

bool FockModel::term_response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD, std::vector<Matrix>& dF,
                              bool with_solvent) const {
  if (terms_.empty()) return false;
  const std::size_t n = H_.rows;
  Matrix Dt = D[0], dDt = dD[0];
  la::axpy(Dt, 1.0, D[uhf_ ? 1 : 0]);
  la::axpy(dDt, 1.0, dD[uhf_ ? 1 : 0]);
  bool any = false;
  for (const auto& t : terms_) {
    if (t.solvent && !with_solvent) continue;
    Timer tm(t.solvent ? "solvent_response" : "perturbation_response");
    Matrix F1(n, n);
    // false: no response available, the term counts as linear in D (zero second derivative)
    if (t.strength != 0 && t.p->response(Dt, dDt, F1)) {
      any = true;
      for (std::size_t s = 0; s < D.size(); ++s) la::axpy(dF[s], t.strength, F1);
    }
  }
  return any;
}

bool FockModel::solvent_response(const Matrix& Dt, const Matrix& dDt, Matrix& F1) const {
  const std::size_t n = H_.rows;
  bool any = false;
  for (const auto& t : terms_) {
    Matrix R(n, n);
    if (t.solvent && t.strength != 0 && t.p->response(Dt, dDt, R)) {
      any = true;
      la::axpy(F1, t.strength, R);
    }
  }
  return any;
}

bool FockModel::step_response(const std::vector<Matrix>& D, const std::vector<Matrix>& Dn, const std::vector<Matrix>& Co,
                              std::vector<Matrix>& dF, double xc_secant) {
  if (last_occ || !terms_.empty() || Dbuilt_.size() != D.size()) return false;
  const bool orb = jk_->prefers_orbitals() && (!jk_sr_ || jk_sr_->prefers_orbitals());
  const std::size_t ns = D.size();
  for (std::size_t s = 0; s < ns; ++s)
    if (D[s].a != Dbuilt_[s].a) return false;
  std::vector<Matrix> step = Dn, dV;
  for (std::size_t s = 0; s < ns; ++s) la::axpy(step[s], -1.0, D[s]);
  {
    Timer tm("jk_build");
    // the precision of Kacc_, also when the caller has switched the builder to single: mix_step adds the two
    const bool low = ax_ != 0 && jk_->set_low_precision(kacc_low_);
    build_spins(*jk_, orb ? &Co : nullptr, orb ? Dn : step, &dJ_, ax_ != 0 ? &dK_ : nullptr);
    if (low) jk_->set_low_precision(false);
    if (jk_sr_) build_spins(*jk_sr_, orb ? &Co : nullptr, orb ? Dn : step, nullptr, &dKS_);
  }
  for (std::size_t s = 0; orb && s < ns; ++s) {
    la::axpy(dJ_[s], -1.0, Jacc_[s]);
    if (ax_ != 0) la::axpy(dK_[s], -1.0, Kacc_[s]);
    if (jk_sr_) la::axpy(dKS_[s], -1.0, KSacc_[s]);
  }
  if (xc_) {
    dft::XC* xc = active_xc();
    Timer tm("xc_response");
    xc->response(D, step, dV, xc_secant, nullptr, nullptr, &Co, true);
  }
  Matrix Jt = dJ_[0];
  la::axpy(Jt, 1.0, dJ_[uhf_ ? 1 : 0]);
  dF.assign(ns, Jt);
  for (std::size_t s = 0; s < ns; ++s) {
    if (ax_ != 0) la::axpy(dF[s], -ax_, dK_[s]);
    if (jk_sr_) la::axpy(dF[s], -bx_, dKS_[s]);
    if (xc_) la::axpy(dF[s], 1.0, dV[s]);
  }
  ++responses;
  return true;
}

void FockModel::mix_step(double lambda, const std::vector<Matrix>& Dm) {
  for (std::size_t s = 0; s < Dm.size(); ++s) {
    la::axpy(Jacc_[s], lambda, dJ_[s]);
    if (ax_ != 0) la::axpy(Kacc_[s], lambda, dK_[s]);
    if (jk_sr_) la::axpy(KSacc_[s], lambda, dKS_[s]);
  }
  dJ_.clear(), dK_.clear(), dKS_.clear();
  Dbuilt_ = Dm;
  mixed_ = true;
}

void FockModel::release_response() {
  mixed_ = false;
  xc_coarse_.reset(), dvxc_.clear(), dexc_ = 0, correct_xc = false;
  mj_.reset(), mk_.reset(), mk_sr_.reset();
  for (JKBuilder* b : {jk_.get(), jk_sr_.get(), hjk_.get(), hjk_sr_.get()})
    if (b) b->release_response();
}

void FockModel::save_terms() {
  for (const auto& t : terms_) t.p->save();
}
void FockModel::restore_terms() {
  for (const auto& t : terms_) t.p->restore();
}

}  // namespace dusk
