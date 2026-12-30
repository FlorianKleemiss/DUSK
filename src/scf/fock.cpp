#include "scf/fock.hpp"

#include "core/linalg.hpp"
#include "core/symmetry.hpp"
#include "core/timer.hpp"
#include "cosx/cosx.hpp"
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
// the builder in double precision again, also when a build throws
struct LowOff {
  JKBuilder* jk;
  ~LowOff() { if (jk) jk->set_low_precision(false); }
};
// One atom's grid stands for the m equal atoms of its orbit, so its error adds up m times: C60 (m = 60) in def2-SVP was
// off by up to 0.9 mEh (PBE) and 4.9 mEh (HF COSX) at the default levels. Finer reduced grids from these m on (XC + 1;
// COSX + 1, above kHugeOrbit + 2), never above the highest level
constexpr std::size_t kLargeOrbit = 10, kHugeOrbit = 24;
constexpr int kHighestLevel = 5;
}  // namespace

FockModel::FockModel(const Molecule& mol, const bite::Basis& basis, const bite::Basis* aux, const Options& opt,
                     const Matrix& H, const std::vector<Term>& terms, bool unrestricted, JKCallback external_jk,
                     const bite::Basis* hessian_aux, bool symmetric)
    : mol_(mol), aux_(aux), H_(H), terms_(terms), uhf_(unrestricted), enuc_(mol.nuclear_repulsion()), basis_(&basis),
      haux_(nullptr), opt_(opt) {
  const bool hooked = (bool)external_jk;
  hooked_ = hooked;
  // redundant when the Fock builds are RI already: then the response uses them (a host J/K hook is never RI)
  if (opt.hessian_df && hessian_aux && (hooked || resolve_jk_method(basis, aux != nullptr, opt, 0.0) != JKMethod::RI))
    haux_ = hessian_aux;
  opt_.jk = JKMethod::RI;
  // Kohn-Sham: exact exchange ax K(1/r) + bx K(erfc(omega r)/r), plus Vxc; HF is ax = 1
  std::string method_lc = opt.method;
  for (char& c : method_lc) c = (char)std::tolower((unsigned char)c);
  const bool ks = ks_ = method_lc != "hf";
  cosx_ = !hooked && opt.jk == JKMethod::COSX;
  dft::Functional& fun = fun_;
  if (ks) {
    fun = dft::parse_functional(opt.method);
    ax_ = fun.alpha, bx_ = fun.beta;
    if (bx_ != 0 && hooked)
      throw std::invalid_argument("set_jk_builder: method '" + opt.method +
                                  "' has range-separated exact exchange, which needs a long-range K the external builder cannot give");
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
    } else if (!(cosx_ && symmetric)) {  // a COSX builder keeps nothing that the plan counts
      // an eri_file computed here is written in the background; SCF::run waits for it (finish_eri_save)
      jk_ = make_jk(basis, aux, split ? with_jk_share(opt, jk_share / 2) : opt, 0.0, &mol, true);
    }
  }
  plan_.jk = jk_ ? (double)jk_->memory_bytes() : 0.0;
  if (bx_ != 0) {
    Timer tm("jk_setup");
    omega_ = -fun.omega;
    if (!(cosx_ && symmetric)) {
      jk_sr_ = make_jk(basis, aux, with_jk_share(opt, split ? jk_share / 2 : jk_share - plan_.jk), omega_, &mol);
      plan_.jk_sr = (double)jk_sr_->memory_bytes();
    }
  }
  // build_response's B Co (second-order steps; RI-K in core): only within what the builders leave of the J/K share
  if (ax_ != 0 && jk_) {
    // the occupied columns of build_response's factors: both spins, or the alpha orbitals of a restricted reference
    const int ne = std::max(0, mol.nelectrons());
    const std::size_t r = (std::size_t)(unrestricted ? ne : std::max(0, (ne + mol.multiplicity - 1) / 2));
    const double with = (double)jk_->memory_bytes(r);
    if (with > plan_.jk && with + plan_.jk_sr <= jk_share) plan_.response = with - plan_.jk;
  }
  if (jk_) jk_->limit_memory((std::size_t)std::max(0.0, jk_share - plan_.jk_sr));
  // The chunk buffers of integral-direct Fock builds are free again when a Hessian product runs, but the fitting tensor
  // stays allocated during the next Fock build: these buffers get what it leaves, at least a quarter of their window
  // (one buffer a thread)
  if (haux_) {
    double window = 0;
    for (const JKBuilder* b : {jk_.get(), jk_sr_.get()})
      if (b) window = std::max(window, (double)b->memory_bytes() - (double)b->held_bytes());
    plan_.reserved = std::max(0.0, jk_share - (jk_ ? (double)jk_->held_bytes() : 0.0) - (jk_sr_ ? (double)jk_sr_->held_bytes() : 0.0) - plan_.response);
    const Options o = with_jk_share(opt_, plan_.reserved);
    double need = (double)RIBuilder::in_core_bytes(basis, *haux_, o, 0.0);
    if (bx_ != 0) need += (double)RIBuilder::in_core_bytes(basis, *haux_, o, omega_);
    if (need + window / 4 > plan_.reserved) {  // batches would recompute the tensor several times per product
      if (opt.verbosity >= 1)
        std::printf("     hessian_df needs %.0f MB, memory_mb leaves %.0f: exact Hessian products\n", need / kMB, plan_.reserved / kMB);
      haux_ = nullptr;
      plan_.reserved = 0;
    } else {
      for (JKBuilder* b : {jk_.get(), jk_sr_.get()})
        if (b && b->memory_bytes() > b->held_bytes()) b->limit_memory((std::size_t)((double)b->held_bytes() + plan_.reserved - need));
      plan_.jk = jk_ ? (double)jk_->memory_bytes() : 0.0, plan_.jk_sr = jk_sr_ ? (double)jk_sr_->memory_bytes() : 0.0;
    }
  }
  // only integral-direct builders have working memory but hold none of it
  loose_ = opt.hessian_threshold > opt.integral_threshold && jk_ && jk_->memory_bytes() > 0 && jk_->held_bytes() == 0;
  // DIIS pairs, the accumulated J, K, K(erfc), Vxc and the built density, orbitals, overlap and orthogonaliser (estimate)
  const double n = (double)basis.nbf(), nd = unrestricted ? 2.0 : 1.0;
  plan_.scf = 8.0 * n * n * (nd * (2.0 * std::max(opt.diis_size, 0) + 5.0) + 10.0);
  if (ks) {
    // with the hessian_df tensor the J/K part is the whole share: `reserved` counts the Fock builds' buffers as free
    const double jk_all = haux_ ? jk_share : plan_.jk + plan_.jk_sr + plan_.response;
    plan_.xc = std::max(0.0, plan_.total - jk_all - plan_.scf);
    if (!symmetric) xc();
  }
  if (opt.verbosity >= 2) {
    char xc_use[96] = "";  // a symmetric model has no XC object yet
    if (xc_ || !ks)  // HF: zeros
      std::snprintf(xc_use, sizeof xc_use, " (AO cache %.0f, buffers %.0f, work %.0f)",
                    xc_ ? (double)xc_->ao_cache_bytes() / kMB : 0.0, xc_ ? (double)xc_->buffer_bytes() / kMB : 0.0,
                    xc_ ? (double)xc_->work_bytes() / kMB : 0.0);
    std::printf("     memory_mb %.0f: J/K %.0f MB%s, response %.0f, reserved %.0f, SCF matrices %.0f, XC %.0f%s\n",
                opt.memory_mb, plan_.jk / kMB,
                bx_ != 0 ? (" + K(erfc) " + std::to_string((long long)(plan_.jk_sr / kMB)) + " MB").c_str() : "",
                plan_.response / kMB, plan_.reserved / kMB, plan_.scf / kMB, plan_.xc / kMB, xc_use);
  }
}

dft::XC* FockModel::xc(bool reduced) {
  if (!ks_) return nullptr;
  std::unique_ptr<dft::XC>& x = reduced ? xc_red_ : xc_;
  if (!x) {
    Timer tm("xc_setup");  // grid_build is timed inside
    dft::GridChoice choice;
    int level = opt_.grid_level, nl_level = opt_.nl_grid_level;
    if (reduced) {
      choice.symmetry = red_group_.get();
      ++reduced_setups;
      // the automatic VV10 grid stays that of Options::grid_level
      if (!nl_level) nl_level = dft::nl_grid_default(level);
      level = reduced_level(level, false, "XC");
    }
    x = std::make_unique<dft::XC>(mol_, *basis_, opt_.method, level, opt_.threads,
                                  (!reduced && coarse_level() ? 0.75 : 1.0) * plan_.xc / kMB,
                                  opt_.grid_radial_points, nl_level, opt_.incremental_fock, uhf_,
                                  opt_.grid_pruning, choice);
    if (reduced && opt_.verbosity >= 2)
      std::printf("     symmetry: XC on the %zu points of the unique atoms%s; AO cache %.0f MB, buffers %.0f, work %.0f\n",
                  x->grid().size(),
                  x->nl_grid().size() ? (", VV10 on " + std::to_string(x->nl_grid().size()) + " points").c_str() : "",
                  (double)x->ao_cache_bytes() / kMB, (double)x->buffer_bytes() / kMB, (double)x->work_bytes() / kMB);
  }
  // one AO cache at a time: the plan has memory for one
  dft::XC* other = (reduced ? xc_ : xc_red_).get();
  if (reduced != xc_last_red_ && other) other->suspend_ao_cache(true), x->suspend_ao_cache(false);
  xc_last_red_ = reduced;
  return x.get();
}

int FockModel::reduced_level(int level, bool cosx, const char* what) const {
  const std::vector<std::size_t>& sizes = red_group_->orbit_sizes();
  const std::size_t m = *std::max_element(sizes.begin(), sizes.end());
  if (m < kLargeOrbit || level < 1 || level >= kHighestLevel) return level;  // an invalid level stays invalid
  const int raised = std::min(kHighestLevel, level + (cosx && m > kHugeOrbit ? 2 : 1));
  if (opt_.verbosity >= 1)
    std::printf("     symmetry: %s grid level %d -> %d, %zu equal atoms share one atom's grid\n", what, level, raised, m);
  return raised;
}

JKBuilder* FockModel::jk(bool reduced) {
  if (!cosx_) return jk_.get();
  return cosx(reduced ? cx_red_ : jk_, reduced, 0.0, &cx_j_, cx_plan_);
}

JKBuilder* FockModel::jk_short(bool reduced) {
  if (!cosx_ || bx_ == 0) return jk_sr_.get();
  return cosx(reduced ? cx_sr_red_ : jk_sr_, reduced, omega_, nullptr, cx_sr_plan_);
}

JKBuilder* FockModel::cosx(std::unique_ptr<JKBuilder>& own, bool reduced, double omega, std::shared_ptr<JKBuilder>* j,
                           std::shared_ptr<const bite::PointPotentialPlan>& plan) {
  if (!own) {
    Timer tm("jk_setup");
    // the builder the constructor made for the whole grid (a model without a symmetry) has them already
    if (const auto* whole = static_cast<const CosxBuilder*>((omega == 0 ? jk_ : jk_sr_).get()); whole && !plan) {
      plan = whole->plan();
      if (j) *j = whole->shared_j();
    }
    Options o = cosx_options();
    if (reduced) {
      ++reduced_setups;
      o.cosx_grid_level = reduced_level(o.cosx_grid_level, true, omega == 0 ? "COSX" : "short-range COSX");
    }
    own = make_cosx(mol_, *basis_, aux_, o, omega, reduced ? red_group_.get() : nullptr, reduced ? red_sym_.get() : nullptr,
                    j ? *j : nullptr, plan);
    const auto* made = static_cast<const CosxBuilder*>(own.get());
    plan = made->plan();
    if (j) *j = made->shared_j();
  }
  return own.get();
}

Options FockModel::cosx_options() const {
  Options o = opt_;
  o.jk = JKMethod::COSX;  // opt_.jk is that of the hessian_df builders
  return o;
}

void FockModel::set_symmetry(std::shared_ptr<const BasisSymmetry> s, std::shared_ptr<const SymmetryGroup> g) {
  sym_ = std::move(s), group_ = std::move(g), averaged = false;
}

void FockModel::adopt_group() {
  if (!group_ || (red_group_ && same_operations(*group_, *red_group_))) return;
  xc_red_.reset(), cx_red_.reset(), cx_sr_red_.reset();
  if (red_group_) built_red_k_ = built_red_x_ = -1;
  if (xc_last_red_ && xc_) xc_->suspend_ao_cache(false);
  xc_last_red_ = false;
  red_group_ = group_, red_sym_ = sym_;
}

bool FockModel::reduced_run(const SymmetryGroup* run) const {
  if (!run || !reduced_quadratures) return false;
  if (!red_group_ || !same_operations(*run, *red_group_))
    throw std::logic_error("FockModel: the reduced quadratures belong to another symmetry group than the run");
  return true;
}

bool FockModel::made_full_objects() const { return (ks_ && xc_) || (cosx_ && (jk_ || jk_sr_)); }

bool FockModel::invariant(const std::vector<Matrix>& D) const {
  for (const Matrix& d : D)
    if (!(sym_->asymmetry(d, opt_.threads) <= kDensityAsymmetry)) return false;
  return true;
}

dft::XC* FockModel::active_xc(bool reduced) {
  if (coarse_xc && ks_ && !reduced) return coarse_grid();
  if (!coarse_response) xc_coarse_.reset();
  dvxc_.clear(), dexc_ = 0;
  return xc(reduced);
}

dft::XC* FockModel::coarse_grid() {
  if (!xc_coarse_) {
    Timer tm("xc_setup");
    xc_coarse_ = std::make_unique<dft::XC>(mol_, *basis_, opt_.method, opt_.xc_coarse_level, opt_.threads, 0.25 * plan_.xc / kMB, 0,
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

// response(): the reduced quadratures only for a step among the invariant densities
bool FockModel::reduced_step(const std::vector<Matrix>& D, const std::vector<Matrix>& dD) const {
  if (!(sym_ && group_ && reduced_quadratures && symmetric_response)) return false;
  Timer tm("symmetry");
  bool red = invariant(D);
  for (std::size_t s = 0; red && s < dD.size(); ++s)
    red = sym_->asymmetry(dD[s], opt_.threads) <= kDensityAsymmetry * la::maxabs(dD[s]);
  return red;
}

double FockModel::build(const std::vector<Matrix>& D, bool full, std::vector<Matrix>& F,
                        std::map<std::string, double>* parts, bool with_terms, const std::vector<Matrix>* Cocc) {
  const int ns = (int)D.size();
  const std::size_t n = H_.rows;
  const double w = uhf_ ? 1.0 : 2.0;  // restricted: the stored spin density stands for both spins
  bool inv = false;  // decides the quadratures here and the averaging below
  if (sym_) {
    Timer tm("symmetry");
    inv = invariant(D);
  }
  // the accumulated J/K and the incremental Vxc belong to one object: a switch between them forces a full pass
  const bool red = inv && group_ && reduced_quadratures;
  if (red) adopt_group();  // before built_red_* is read: another group's objects force a full build
  const bool k_switched = cosx_ && int(red) != built_red_k_, x_switched = ks_ && int(red) != built_red_x_;
  built_red_k_ = red && cosx_, built_red_x_ = red && ks_;
  full = full || k_switched;
  JKBuilder* const jk = this->jk(red);
  JKBuilder* const jk_sr = bx_ != 0 ? jk_short(red) : nullptr;
  const bool occ = Cocc && (ax_ != 0 || jk_sr || !jk->incremental_coulomb()) && jk->prefers_orbitals() && (!jk_sr || jk_sr->prefers_orbitals());
  const bool xc_incremental = !full && !x_switched;  // the SCF's schedule of full rebuilds, whatever the J/K builder prefers
  // reuse_built: D is the density of the last build, whose J/K were a full double-precision build: keep them (and its
  // Vxc if that was a full evaluation)
  const bool mixed = std::exchange(mixed_, false);
  bool same = ((std::exchange(reuse_built, false) && jk_full_) || mixed) && Dbuilt_.size() == D.size() && !k_switched;
  for (int s = 0; same && s < ns; ++s) same = D[s].a == Dbuilt_[s].a;
  const bool low = !same && low_precision_k && ax_ != 0 && jk->set_low_precision(true);
  const LowOff low_off{low ? jk : nullptr};
  const bool part = !same && occ_only_k && occ && ax_ != 0 && jk->set_occupied_only(true);
  struct OccOff {
    JKBuilder* jk;
    ~OccOff() { if (jk) jk->set_occupied_only(false); }
  } occ_off{part ? jk : nullptr};
  full = full || occ || last_occ || (kacc_low_ && !low);  // a double K after single-precision ones: not on top of them
  std::vector<Matrix> dd = same ? std::vector<Matrix>() : D, J, K, KS;
  if (!full && !same)
    for (int s = 0; s < ns; ++s) la::axpy(dd[s], -1.0, Dbuilt_[s]);
  if (!same) {
    Timer tm("jk_build");
    build_spins(*jk, occ ? Cocc : nullptr, occ ? D : dd, &J, ax_ != 0 ? &K : nullptr);
    if (jk_sr) build_spins(*jk_sr, occ ? Cocc : nullptr, occ ? D : dd, nullptr, &KS);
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
    accumulate(KSacc_, KS);
    Dbuilt_ = D;
    jk_full_ = full && !low && !part;
  }
  double exc = exc_;
  if (ks_ && !(same && xc_full_ && !mixed && !x_switched)) {
    dft::XC* xc = active_xc(red);
    Timer tm("xc");
    exc_ = xc->evaluate(D, Vxc_, xc_incremental);
    if (coarse_xc && !red) {
      std::vector<Matrix> Vc = Vxc_;
      const double ec = exc_;
      for (std::size_t s = 0; s < dvxc_.size(); ++s) la::axpy(Vxc_[s], 1.0, dvxc_[s]);
      exc_ += dexc_;
      if (std::exchange(correct_xc, false)) {
        xc_shift = std::move(Vxc_);
        exc_ = this->xc()->evaluate(D, Vxc_, xc_incremental);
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
    if (bx_ != 0) la::axpy(F[s], -bx_, KSacc_[s]);
    if (ks_) la::axpy(F[s], 1.0, Vxc_[s]);
  }
  ++builds;

  Matrix Dt = D[0];
  la::axpy(Dt, 1.0, D[uhf_ ? 1 : 0]);
  double e1 = 0, ex = 0;
  for (int s = 0; s < ns; ++s) {
    e1 += w * la::dot(D[s], H_);
    if (ax_ != 0) ex -= 0.5 * w * ax_ * la::dot(D[s], Kacc_[s]);
    if (bx_ != 0) ex -= 0.5 * w * bx_ * la::dot(D[s], KSacc_[s]);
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
  averaged = false;
  if (inv) {
    Timer tm("symmetry");
    symmetrise_matrices(F), averaged = true;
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

void FockModel::response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD, std::vector<Matrix>& dF, bool exact,
                         double xc_secant, const std::vector<Matrix>* Co, const std::vector<Matrix>* Y, bool terms) {
  const int ns = (int)D.size();
  // dD is symmetric (C_o kappa C_v^T + transpose), so the symmetric-density K of the JK builders applies
  std::vector<Matrix> J, K, KS, dV;
  const bool df = haux_ && !exact, own = !exact && (haux_ || loose_);
  const bool red = reduced_step(D, dD);
  if (red) adopt_group();
  JKBuilder* const main_jk = own ? nullptr : jk(red);
  JKBuilder* const main_sr = own || bx_ == 0 ? nullptr : jk_short(red);
  if (own && !hjk_) {
    Timer tm("jk_setup");
    Options o = opt_;
    if (df) o = with_jk_share(opt_, plan_.reserved);  // within what the Fock builders left of the J/K share
    else o.jk = JKMethod::Direct, o.integral_threshold = opt_.hessian_threshold;
    hjk_ = make_jk(*basis_, haux_, o);
    if (bx_ != 0) {
      if (df) o = with_jk_share(opt_, plan_.reserved - (double)hjk_->memory_bytes());
      hjk_sr_ = make_jk(*basis_, haux_, o, omega_);
    }
  }
  {
    Timer tm("jk_build");
    // Hessian products need a self-adjoint K (JKBuilder::set_response_mode); an exact step change keeps the Fock build's K
    JKBuilder* const b = own ? hjk_.get() : main_jk;
    JKBuilder* const bs = own ? hjk_sr_.get() : main_sr;
    const ResponseModeScope rm{exact ? nullptr : b, exact ? nullptr : bs};
    // a step length (exact) may ask for the K of the Fock builds' coarse grid
    const LowOff low_off{exact && low_precision_k && b->set_low_precision(true) ? b : nullptr};
    if (Co && Y) b->build_response(*Co, *Y, dD, &J, ax_ != 0 ? &K : nullptr);
    else b->build(dD, &J, ax_ != 0 ? &K : nullptr);
    if (bs) bs->build(dD, nullptr, &KS);
  }
  if (df) ++responses_df;
  if (ks_) {
    dft::XC* xc = coarse_response && !exact && !red ? coarse_grid() : active_xc(red);
    Timer tm("xc_response");
    xc->response(D, dD, dV, xc_secant, Co, Y);
  }
  Matrix Jt = J[0];
  la::axpy(Jt, 1.0, J[uhf_ ? 1 : 0]);
  dF.assign(ns, Jt);
  for (int s = 0; s < ns; ++s) {
    if (ax_ != 0) la::axpy(dF[s], -ax_, K[s]);
    if (bx_ != 0) la::axpy(dF[s], -bx_, KS[s]);
    if (ks_) la::axpy(dF[s], 1.0, dV[s]);
  }
  ++responses;
  // term_response averages the whole dF when a term had a response
  if (!(terms && term_response(D, dD, dF)) && sym_ && symmetric_response) symmetrise_matrices(dF);
}

void FockModel::symmetrise_matrices(std::vector<Matrix>& F) const {
  for (Matrix& f : F) f = sym_->average(f, opt_.threads);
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
  if (any && sym_ && symmetric_response) symmetrise_matrices(dF);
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
  if (cosx_ || !jk_->prefers_orbitals() || (jk_sr_ && !jk_sr_->prefers_orbitals()) || last_occ || !terms_.empty() || Dbuilt_.size() != D.size()) return false;
  const std::size_t ns = D.size();
  for (std::size_t s = 0; s < ns; ++s)
    if (D[s].a != Dbuilt_[s].a) return false;
  {
    Timer tm("jk_build");
    // the precision of Kacc_, also when the caller has switched the builder to single: mix_step adds the two
    const bool low = ax_ != 0 && jk_->set_low_precision(kacc_low_);
    build_spins(*jk_, &Co, Dn, &dJ_, ax_ != 0 ? &dK_ : nullptr);
    if (low) jk_->set_low_precision(false);
    if (jk_sr_) build_spins(*jk_sr_, &Co, Dn, nullptr, &dKS_);
  }
  std::vector<Matrix> step = Dn, dV;
  for (std::size_t s = 0; s < ns; ++s) {
    la::axpy(step[s], -1.0, D[s]), la::axpy(dJ_[s], -1.0, Jacc_[s]);
    if (ax_ != 0) la::axpy(dK_[s], -1.0, Kacc_[s]);
    if (jk_sr_) la::axpy(dKS_[s], -1.0, KSacc_[s]);
  }
  if (ks_) {
    const bool red = reduced_step(D, step);
    if (red) adopt_group();
    dft::XC* xc = active_xc(red);
    Timer tm("xc_response");
    xc->response(D, step, dV, xc_secant);
  }
  Matrix Jt = dJ_[0];
  la::axpy(Jt, 1.0, dJ_[uhf_ ? 1 : 0]);
  dF.assign(ns, Jt);
  for (std::size_t s = 0; s < ns; ++s) {
    if (ax_ != 0) la::axpy(dF[s], -ax_, dK_[s]);
    if (jk_sr_) la::axpy(dF[s], -bx_, dKS_[s]);
    if (ks_) la::axpy(dF[s], 1.0, dV[s]);
  }
  if (sym_ && symmetric_response) symmetrise_matrices(dF);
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
  for (JKBuilder* b : {jk_.get(), jk_sr_.get(), hjk_.get(), hjk_sr_.get(), cx_red_.get(), cx_sr_red_.get()})
    if (b) b->release_response();
}

void FockModel::save_terms() {
  for (const auto& t : terms_) t.p->save();
}
void FockModel::restore_terms() {
  for (const auto& t : terms_) t.p->restore();
}

}  // namespace dusk
