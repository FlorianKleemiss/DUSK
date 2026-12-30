#include "scf/fock.hpp"

#include "cosx/cosx.hpp"

#include "core/linalg.hpp"
#include "core/timer.hpp"
#include "integrals/jk_builders.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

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
  if (opt.symmetry && !opt.stability_check && opt.broken_symmetry == 0 && !hooked && terms.empty() && fun.vv10_b == 0 && basis.angular() == bite::Angular::Spherical) {
    Timer tm("symmetry");
    if (auto s = find_symmetry(mol)) {
      sym_ = std::make_shared<const SymmetryMap>(basis, s);
      sym_mol_ = mol, sym_mol_.symmetry = s, mol_ = &sym_mol_;
      if (opt.verbosity >= 1) {
        std::size_t unique = 0;
        for (int o : s->orbit) unique += o > 0;
        std::printf("     symmetry: %zu operations, %zu of %zu atoms unique\n", s->order(), unique, mol.atoms.size());
      }
    }
  }
  // One budget for the SCF stage (MemoryPlan): the J/K builders within 3/4 of memory_mb - the K(1/r) builder first, as
  // it always was, the K(erfc) builder of a range-separated hybrid from what it leaves -, the XC object what is left
  // of memory_mb after them and the SCF's own matrices
  plan_.total = opt.memory_mb * kMB;
  const double jk_share = 0.75 * plan_.total;
  // a range-separated hybrid with RI: both tensors in core if they fit the J/K share together, else half of it each
  // (the K(1/r) builder alone in core would leave the other too little: many passes of integral-direct RI)
  bool split = false;
  if (bx_ != 0 && aux && !hooked && resolve_jk_method(basis, true, opt, 0.0) == JKMethod::RI) {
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
      jk_ = make_jk(basis, aux, o, 0.0, mol_, true);
    }
  }
  plan_.jk = (double)jk_->memory_bytes();
  if (auto* cx = dynamic_cast<CosxBuilder*>(jk_.get()); cx && ks) cx->set_share(ax_);
  if (bx_ != 0) {
    Timer tm("jk_setup");
    omega_ = -fun.omega;
    jk_sr_ = make_jk(basis, aux, with_jk_share(opt, split ? jk_share / 2 : jk_share - plan_.jk), omega_, mol_);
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
  if (ks) {
    // with the hessian_df tensor the J/K part is the whole share: `reserved` counts the Fock builds' buffers as free
    const double jk_all = haux_ ? jk_share : plan_.jk + plan_.jk_sr + plan_.response;
    plan_.xc = std::max(0.0, plan_.total - jk_all - plan_.scf);
    Timer tm("xc_setup");  // grid_build is timed inside
    xc_ = std::make_unique<dft::XC>(*mol_, basis, opt.method, opt.grid_level, opt.threads, (opt.xc_coarse_level > 0 && opt.xc_coarse_level < opt.grid_level ? 0.75 : 1.0) * plan_.xc / kMB,
                                       opt.grid_radial_points, opt.nl_grid_level, opt.incremental_fock, unrestricted,
                                       opt.grid_pruning);
  }
  if (opt.verbosity >= 2)
    std::printf("     memory_mb %.0f: J/K %.0f MB%s, response %.0f, reserved %.0f, SCF matrices %.0f, XC %.0f (AO cache %.0f, "
                "buffers %.0f, work %.0f)\n",
                opt.memory_mb, plan_.jk / kMB,
                jk_sr_ ? (" + K(erfc) " + std::to_string((long long)(plan_.jk_sr / kMB)) + " MB").c_str() : "",
                plan_.response / kMB, plan_.reserved / kMB, plan_.scf / kMB, plan_.xc / kMB,
                xc_ ? (double)xc_->ao_cache_bytes() / kMB : 0.0, xc_ ? (double)xc_->buffer_bytes() / kMB : 0.0,
                xc_ ? (double)xc_->work_bytes() / kMB : 0.0);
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
    xc_coarse_ = std::make_unique<dft::XC>(*mol_, *basis_, opt_.method, opt_.xc_coarse_level, opt_.threads, 0.25 * plan_.xc / kMB, 0,
                                           opt_.nl_grid_level, opt_.incremental_fock, uhf_, opt_.grid_pruning);
  }
  return xc_coarse_.get();
}

// J and K of the spin densities (from the orbitals Co if given); two equal ones (UHF at a closed-shell solution) take one
// build. Built together, single-precision K rounds them differently, and a run that stays at a spin-restricted saddle in
// double leaves it (Fe(II) complex under an XCW restraint: 5e-2 Eh)
static void build_spins(JKBuilder& jk, const std::vector<Matrix>* Co, const std::vector<Matrix>& D, std::vector<Matrix>* J,
                        std::vector<Matrix>* K) {
  auto build = [&](const std::vector<Matrix>* C, const std::vector<Matrix>& d) { C ? jk.build_occ(*C, d, J, K) : jk.build(d, J, K); };
  if (D.size() != 2 || D[0].a != D[1].a || (Co && (*Co)[0].a != (*Co)[1].a)) return build(Co, D);
  const std::vector<Matrix> C1(Co ? 1 : 0, Co ? (*Co)[0] : Matrix());
  build(Co ? &C1 : nullptr, {D[0]});
  for (std::vector<Matrix>* m : {J, K})
    if (m) m->push_back(Matrix((*m)[0]));
}

double FockModel::build(const std::vector<Matrix>& D, bool full, std::vector<Matrix>& F,
                        std::map<std::string, double>* parts, bool with_terms, const std::vector<Matrix>* Cocc) {
  const int ns = (int)D.size();
  const std::size_t n = H_.rows;
  const double w = uhf_ ? 1.0 : 2.0;  // restricted: the stored spin density stands for both spins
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
  const bool part = !same && occ_only_k && occ && ax_ != 0 && jk_->set_occupied_only(true);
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
  if (sym_ && !same) {
    std::vector<Matrix> Da = D;
    average(Da);
    for (int s = 0; s < ns; ++s)
      for (std::size_t k = 0; k < Da[s].a.size(); ++k) symmetry_error = std::max(symmetry_error, std::abs(Da[s].a[k] - D[s].a[k]));
  }
  std::vector<Matrix> dd = same ? std::vector<Matrix>() : D, J, K, KS;
  if (!full && !same)
    for (int s = 0; s < ns; ++s) la::axpy(dd[s], -1.0, Dbuilt_[s]);
  if (!same) {
    Timer tm("jk_build");
    build_spins(*jk_, occ ? Cocc : nullptr, occ ? D : dd, &J, ax_ != 0 ? &K : nullptr);
    if (jk_sr_) build_spins(*jk_sr_, occ ? Cocc : nullptr, occ ? D : dd, nullptr, &KS);
  }
  last_low = same && mixed ? kacc_low_ : low;
  if (!same) last_occ = part;
  kacc_low_ = low || (kacc_low_ && (!full || same));
  auto accumulate = [&](std::vector<Matrix>& acc, std::vector<Matrix>& part) {
    if (full) acc = std::move(part);
    else for (std::size_t s = 0; s < part.size(); ++s) la::axpy(acc[s], 1.0, part[s]);
  };
  if (!same) {
    accumulate(Jacc_, J);
    accumulate(Kacc_, K);
    if (full) Dfine_.clear(), Kfine_.clear();
    accumulate(KSacc_, KS);
    Dbuilt_ = D;
    jk_full_ = full && !low && !part;
  }
  double exc = exc_;
  if (xc_ && !(same && xc_full_ && !mixed)) {
    dft::XC* xc = active_xc();
    Timer tm("xc");
    exc_ = xc->evaluate(D, Vxc_, xc_incremental);
    average(Vxc_);
    if (xc != xc_.get()) {
      std::vector<Matrix> Vc = Vxc_;
      const double ec = exc_;
      for (std::size_t s = 0; s < dvxc_.size(); ++s) la::axpy(Vxc_[s], 1.0, dvxc_[s]);
      exc_ += dexc_;
      if (std::exchange(correct_xc, false)) {
        xc_shift = std::move(Vxc_);
        exc_ = xc_->evaluate(D, Vxc_, xc_incremental);
        average(Vxc_);
        dexc_ = exc_ - ec;
        dvxc_ = Vxc_;
        for (std::size_t s = 0; s < Vc.size(); ++s) {
          la::axpy(dvxc_[s], -1.0, Vc[s]);
          for (std::size_t k = 0; k < Vc[s].a.size(); ++k) xc_shift[s].a[k] = Vxc_[s].a[k] - xc_shift[s].a[k];
        }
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
  average(F);  // rounding errors without the symmetry would grow in DIIS (benzene PBE: 1e-8 Eh, 4 iterations more)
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
    la::axpy(F[s], 1.0, shift[s]);
  }
  Kacc_ = std::move(K);
  Dfine_ = D, Kfine_ = Kacc_;
  kacc_low_ = last_low = jk_full_ = false;
  return dE;
}

void FockModel::response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD0, std::vector<Matrix>& dF, bool exact,
                         double xc_secant, const std::vector<Matrix>* Co, const std::vector<Matrix>* Y, bool terms) {
  std::vector<Matrix> dDa;
  if (sym_) dDa = dD0, average(dDa), Co = Y = nullptr;  // the symmetric part of the trial
  const std::vector<Matrix>& dD = sym_ ? dDa : dD0;
  const int ns = (int)D.size();
  // dD is symmetric (C_o kappa C_v^T + transpose), so the symmetric-density K of the JK builders applies
  std::vector<Matrix> J, K, KS, dV;
  const bool df = haux_ && !exact, own = !exact && (haux_ || loose_);
  if (own && !hjk_) {
    Timer tm("jk_setup");
    Options o = opt_;
    if (df) o = with_jk_share(opt_, plan_.reserved);  // within what the Fock builders left of the J/K share
    else o.jk = JKMethod::Direct, o.integral_threshold = opt_.hessian_threshold;
    hjk_ = make_jk(*basis_, haux_, o);
    if (jk_sr_) {
      if (df) o = with_jk_share(opt_, plan_.reserved - (double)hjk_->memory_bytes());
      hjk_sr_ = make_jk(*basis_, haux_, o, omega_);
    }
  }
  {
    Timer tm("jk_build");
    // Hessian products need a self-adjoint K (JKBuilder::set_response_mode); an exact step change keeps the Fock build's K
    const ResponseModeScope rm{exact ? nullptr : (own ? hjk_ : jk_).get(), exact ? nullptr : (own ? hjk_sr_ : jk_sr_).get()};
    if (Co && Y) (own ? hjk_ : jk_)->build_response(*Co, *Y, dD, &J, ax_ != 0 ? &K : nullptr);
    else (own ? hjk_ : jk_)->build(dD, &J, ax_ != 0 ? &K : nullptr);
    if (jk_sr_) (own ? hjk_sr_ : jk_sr_)->build(dD, nullptr, &KS);
  }
  if (df) ++responses_df;
  if (xc_) {
    dft::XC* xc = coarse_response && !exact ? coarse_grid() : active_xc();
    Timer tm("xc_response");
    xc->response(D, dD, dV, xc_secant, Co, Y);
    average(dV);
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
    xc->response(D, step, dV, xc_secant);
    average(dV);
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
