// Internal: the SCF energy functional E[D_alpha, D_beta] - one-electron, Coulomb, exact exchange, XC and the
// perturbation terms - with its first (Fock) and second (response) derivatives.
//
// Spin densities as in Wavefunction: unrestricted D[0], D[1]; restricted D[0] = alpha density. F[s] = dE/dD_s
// (restricted: F = 1/2 dE/dD_alpha, the usual closed-shell Fock matrix).
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "dft/xc.hpp"
#include "integrals/jk.hpp"
#include "dusk/scf.hpp"

namespace dusk {

struct Term {
  std::shared_ptr<Perturbation> p;
  double strength;
  bool solvent = false;  ///< the PCM term of Options::solvent: energy into parts["solvent"], not into term_energies
};

class FockModel {
 public:
  FockModel(const Molecule& mol, const bite::Basis& basis, const bite::Basis* aux, const Options& opt,
            const Matrix& H, const std::vector<Term>& terms, bool unrestricted, JKCallback external_jk = {},
            const bite::Basis* hessian_aux = nullptr);
  ~FockModel();

  /// Fock matrices and total energy (nuclear repulsion included) at D. J/K from D minus the density of the
  /// previous build unless `full`. Without `with_terms` the perturbations are left out (initial guesses).
  /// Cocc: occupied orbital blocks with D[s] = Cocc[s] Cocc[s]^T, or null; builders that prefer orbitals then
  /// rebuild J/K in full from them instead of incrementally (RI-K: rank nocc instead of up to 2 nocc).
  /// mix > 0 (a damped step): D[s] = (1 - mix) Cocc[s] Cocc[s]^T + mix x the density of the last build; J/K, linear in D, then
  /// come from the orbitals and the last J/K, where a factor of D has the rank of the damping's whole history.
  double build(const std::vector<Matrix>& D, bool full, std::vector<Matrix>& F,
               std::map<std::string, double>* parts = nullptr, bool with_terms = true,
               const std::vector<Matrix>* Cocc = nullptr, double mix = 0);
  /// dF[s] = first-order change of F[s] at D for the spin-density change dD (symmetric): one J/K build of dD,
  /// the XC kernel, and strength * Perturbation::response of the total density change.
  /// With Options::hessian_df and a Hessian auxiliary basis (and exact main builders) the J/K part comes from the RI
  /// builders made for it (counted in responses_df), with Options::hessian_threshold and integral-direct main builders
  /// from direct ones at that threshold, unless exact: Fock builds and energies never use either.
  /// xc_secant > 0: a meta-GGA XC kernel as the secant over D +- xc_secant dD (XC::response); others ignore it.
  /// Co, Y (both or neither): dD[s] = Co[s] Y[s]^T + Y[s] Co[s]^T, passed on to JKBuilder::build_response.
  /// Without `terms` the perturbations are left out (term_response adds them).
  void response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD, std::vector<Matrix>& dF, bool exact = false,
                double xc_secant = 0, const std::vector<Matrix>* Co = nullptr, const std::vector<Matrix>* Y = nullptr, bool terms = true);
  /// The J/K part of response() with a minimal auxiliary basis (an s and a p function per valence shell for J, the s function
  /// for K, exponents from atomic radii: the "ris" model, doi:10.1021/acs.jpclett.2c03698), no XC kernel. A model Hessian for
  /// preconditioning at about a hundredth of the cost of response(). dD[s] = Co[s] Y[s]^T + Y[s] Co[s]^T, dFCo[s] = dF[s] Co[s].
  /// Only if has_model().
  void model_response(const std::vector<Matrix>& Co, const std::vector<Matrix>& Y, const std::vector<Matrix>& dD, std::vector<Matrix>& dFCo);
  /// False with perturbations other than the solvent (their response is not in the model), ROHF, or without memory for its tensors
  bool has_model() const { return plan_.model > 0 && solvent_only(); }  // terms may have been added since
  /// G[s] = dF[s] Co[s] (nbf x nocc_s), the occupied-virtual elements of response()'s dF being G^T C_v, at the cost of K in
  /// the occupied columns only (JKBuilder::exchange_occupied; Y as there, or null). low: K in single precision; coarse: the
  /// XC kernel on the grid of Options::xc_coarse_level. False when the builders do not support it, the kernel is a finite
  /// difference or a perturbation other than the solvent has a response: nothing done, use response_products.
  bool occupied_response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD, const std::vector<Matrix>& Co,
                         const std::vector<Matrix>* Y, bool low, bool coarse, std::vector<Matrix>& G);
  /// Only the perturbation part of response(), added to dF (sized): no J/K build, not counted. False when no term
  /// has a response. with_solvent = false leaves out the term of Options::solvent (response_products adds it to J).
  bool term_response(const std::vector<Matrix>& D, const std::vector<Matrix>& dD, std::vector<Matrix>& dF,
                     bool with_solvent = true) const;
  /// The response of the Options::solvent term alone to the total density change dDt (Dt: the total density), added
  /// to F1 (sized): the equilibrium reaction field, the same for both spins. False without a solvent.
  bool solvent_response(const Matrix& Dt, const Matrix& dDt, Matrix& F1) const;
  /// JKBuilder::release_response of every builder: called when a run's response products are done
  void release_response();
  /// The first step's line search: J/K of the density Dn = Co Co^T (full, from orbitals), dF = the change of F from the density
  /// D of the last full build to Dn with the XC kernel at D. mix_step(lambda, Dm) then makes the J/K of Dm = D + lambda
  /// (Dn - D), which are linear in the density, the ones the next build at Dm uses. False: not possible, nothing done.
  bool step_response(const std::vector<Matrix>& D, const std::vector<Matrix>& Dn, const std::vector<Matrix>& Co,
                     std::vector<Matrix>& dF, double xc_secant);
  void mix_step(double lambda, const std::vector<Matrix>& Dm);
  /// K(1/r) at D, the density of the last build, in full from the final COSX grid in place of the accumulated one: F
  /// corrected, shift = its change, the change of the energy returned.
  double final_exchange(const std::vector<Matrix>& D, std::vector<Matrix>& F, std::vector<Matrix>& shift);
  void save_terms();
  void restore_terms();

  /// For the nuclear gradient: the XC object (null for HF) and the exact-exchange weights ax K(1/r) + bx K(erfc(omega r)/r)
  dft::XC* xc() { return xc_.get(); }
  double exchange_full() const { return ax_; }
  double exchange_short() const { return jk_sr_ ? bx_ : 0; }
  double exchange_omega() const { return xc_ ? xc_->functional().omega : 0.0; }
  /// The builders of J and K(1/r), and of K(erfc(omega r)/r) (null without short-range exchange, and with
  /// Options::ri_rsh_one_tensor, where the first one's K has both: RIBuilder::short_range, exchange_short() 0)
  JKBuilder* jk() { return jk_.get(); }
  JKBuilder* jk_short() { return jk_sr_.get(); }
  /// J/K come from the host callback of SCF::set_jk_builder (at most two densities per call, symmetric only)
  bool host_jk() const { return hooked_; }

  /// How Options::memory_mb is shared in the SCF stage (bytes; the constructor's plan, see docs/user-guide.md "Memory
  /// of the SCF"): the J/K builders within 3/4 of it (jk first, jk_sr from what jk leaves, response = B Co of the
  /// factored RI-K products if it still fits, reserved = the 3/4 less what these hold between builds, for the
  /// Options::hessian_df builders; 0 when their tensor does not fit it and the option is dropped),
  /// scf = an estimate of the SCF's own matrices (DIIS pairs, accumulated J/K/Vxc, orbitals), xc = what is left for the
  /// XC object (its work scratch, Vxc buffers, incremental state and AO cache; its buffers may exceed a budget below
  /// about 64 MB, and its work scratch is kept whatever the budget).
  struct MemoryPlan {
    double total = 0, jk = 0, jk_sr = 0, response = 0, reserved = 0, scf = 0, model = 0, xc = 0, store = 0;
  };
  const MemoryPlan& memory_plan() const { return plan_; }

  int builds = 0, responses = 0;  ///< Fock builds of densities and of trial density changes
  int responses_df = 0;           ///< of responses, those with the density-fitting builders of Options::hessian_df
  /// Handed to Perturbation::exact_evaluation before every evaluate(): false in DIIS and SOSCF iterations
  bool exact_terms = true;
  /// Asks the K(1/r) builder for single-precision K in the next build() (JKBuilder::set_low_precision; the SCF's early
  /// DIIS iterations, Options::ri_mixed_precision). The next build without it is a full one. last_low: the last build used it.
  bool low_precision_k = false, last_low = false;
  /// After final_exchange: K of the density changes from the coarse COSX grid in the builds that are not full. The two
  /// grids differ by at most 1e-3 of K, so by 1e-7 for the changes left (100 atoms from commutator 3e-4 on: 6e-7 in the
  /// converged commutator, 1e-7 Eh).
  bool coarse_differences = false;
  /// Asks the K(1/r) builder for Options::ri_occ_k_from in the next build() from occupied orbitals; last_occ: it was used
  bool occ_only_k = false, last_occ = false;
  /// Single-precision RI-K in response() unless exact (Options::ri_mixed_precision). A Hessian product only shapes the
  /// next step: gradient, energy and the convergence test come from double-precision Fock builds
  bool low_precision_response = false;
  /// SCF::set_fock_projector
  std::function<void(std::vector<Matrix>&)> project;
  /// Vxc and its response from the grid of Options::xc_coarse_level while set; the first build without it drops that grid
  bool coarse_xc = false;
  /// The XC kernel of Hessian products (response() without exact) from that grid as well, whatever grid the Fock builds use:
  /// the steps are inexact Newton steps, their gradient is not touched
  bool coarse_response = false;
  /// The next build (coarse_xc set) evaluates both grids at its density: its Vxc is the fine grid's, later coarse builds
  /// add the difference found here; xc_shift = this fine Vxc minus what the coarse builds gave until now. Reset by build().
  bool correct_xc = false;
  bool single_xc = false;  ///< the coarse passes and that fine one in single precision (XC::evaluate): all but the last
  std::vector<Matrix> xc_shift;
  double exc_shift = 0;  ///< the same difference of the energy
  /// The next build() at the density of the last build keeps that build's J/K (and Vxc) when they were full,
  /// double-precision builds (no incremental part): the SCF's confirmation iteration (Options::confirm_convergence).
  /// The terms are evaluated again; the build is counted. Reset by build().
  bool reuse_built = false;
  std::vector<double> term_energies;  ///< E_p of each term at the last build with terms

 private:
  const Matrix& H_;
  const std::vector<Term>& terms_;
  bool uhf_, hooked_ = false;
  bool kacc_low_ = false;  ///< the accumulated K holds a single-precision part (since the last full build)
  bool jk_full_ = false, xc_full_ = false;  ///< the last build's J/K, Vxc were full (double) builds at Dbuilt_
  double exc_ = 0;                          ///< the XC energy of the last build
  double enuc_, ax_ = 1, bx_ = 0;
  std::unique_ptr<JKBuilder> jk_, jk_sr_;
  // Options::hessian_df, hessian_threshold: builders for response() only, made at the first response (a run without
  // second order never pays)
  const Molecule* mol_;
  const bite::Basis* basis_;
  const bite::Basis* haux_;
  Options opt_;
  double omega_ = 0;
  bool loose_ = false;  ///< Options::hessian_threshold applies (integral-direct builders)
  bool one_tensor_ = false;  ///< Options::ri_rsh_one_tensor acts: jk_ and hjk_ have the short-range part, no jk_sr_
  std::unique_ptr<JKBuilder> make_full(const bite::Basis* aux, const Options& opt, const Molecule* mol = nullptr, bool save = false) const;
  std::unique_ptr<JKBuilder> hjk_, hjk_sr_;
  void make_model(double bytes);
  bool model_k_ = false;  // with its K
  bool solvent_only() const;  // no term but the solvent
  std::unique_ptr<bite::Basis> maux_j_, maux_k_;  // of model_response
  std::unique_ptr<JKBuilder> mj_;
  struct ModelK;
  std::unique_ptr<ModelK> mk_, mk_sr_;
  MemoryPlan plan_;
  std::unique_ptr<dft::XC> xc_, xc_coarse_;
  dft::XC* active_xc();
  dft::XC* coarse_grid();
  std::vector<Matrix> dvxc_;  ///< fine minus coarse Vxc at the last correct_xc build
  double dexc_ = 0;
  std::vector<Matrix> Jacc_, Kacc_, KSacc_, Vxc_, Dbuilt_, Dlast_, dJ_, dK_, dKS_;
  /// final_exchange's density and its K on the final grid, while later differences come from the coarse one (else empty)
  std::vector<Matrix> Dfine_, Kfine_;
  bool mixed_ = false;  ///< Jacc_, Kacc_ are those of Dbuilt_ by mix_step
};

/// The Fock model of scf's last run(), for dusk/response.hpp; throws as response_products documents.
FockModel& response_model(SCF& scf, const Result& r);

/// While one of these lives on the calling thread, response_model (and so response_products and z_vector) also serves
/// the SCF part of a double hybrid instead of refusing it: for callers that add the MP2 part's response themselves (the
/// relaxed double-hybrid density in post/mp2.cpp). Nests.
class ScfPartResponse {
 public:
  ScfPartResponse();
  ~ScfPartResponse();
  ScfPartResponse(const ScfPartResponse&) = delete;
  ScfPartResponse& operator=(const ScfPartResponse&) = delete;
  static bool active();
};

}  // namespace dusk
