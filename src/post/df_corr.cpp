// Density-fitted MP2 / CCSD / (T) energies and the unrelaxed DF-CCSD density, closed shell (issue #10, stage 4 anchor) and
// UHF (stage 5c). See include/dusk/df_corr.hpp.
#include "dusk/df_corr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include "core/linalg.hpp"
#include "core/timer.hpp"
#include "dft/xc.hpp"
#include "dusk/cc.hpp"
#include "post/cc_internal.hpp"
#include "post/df_ints.hpp"
#include "post/rohf_semicanonical.hpp"
#include "post/spin_ints.hpp"

namespace dusk {
namespace {

// Bytes the DF-CCSD density holds at its peak (an estimate, before any integral): the fitted integrals the solver takes
// (RHF: n^4 over the n active orbitals; UHF: the three spin-pair blocks n_a^4 + n_b^4 + n_a^2 n_b^2 and the
// antisymmetrised (n_a + n_b)^4), the three-index tensors and the metric, the integral blocks the solver copies
// (v^4 + 4 o v^3 + 3 o^2 v^2 + 3 o^3 v + o^4 over its o occupied and v virtual (spin) orbitals) and the amplitudes,
// multipliers, denominators and intermediates of the CCSD and Lambda equations (56 o^2 v^2, as relaxed_bytes in
// cc_relaxed.cpp). Alanine def2-TZVP (RHF, nfc 6, n 222, naux 561): 42.7 GB estimated, 45.1 GB peak measured (5.8 GB
// of it the tape pool, which memory_mb caps).
// lambda = false: the energy-only solver (no Lambda equations: 12 o^2 v^2 for the amplitudes, residuals and intermediates,
// and three v^4 as measured: alanine def2-SVP nfc 6 2.7 GB estimated with one v^4, 3.7 GB held above the 0.23 GB
// SCF baseline; acetaldehyde 0.22 GB against 0.34 GB; with three v^4 4.0 and 0.32 GB).
double density_bytes(std::size_t nmo, std::size_t nalpha, std::size_t nbeta, std::size_t nfc, std::size_t naux, bool uhf,
                     bool lambda = true) {
  const double A = double(nmo - nfc), naux_d = double(naux);
  double d = naux_d * naux_d, o, v;
  if (uhf) {
    const double na = A, nb = A, N = na + nb;
    d += na * na * na * na + nb * nb * nb * nb + na * na * nb * nb + N * N * N * N + (na * na + nb * nb) * naux_d;
    o = double(nalpha + nbeta - 2 * nfc), v = 2.0 * double(nmo) - double(nalpha + nbeta);
  } else {
    d += A * A * A * A + A * A * naux_d;
    o = double(nalpha - nfc), v = double(nmo - nalpha);
  }
  d += (lambda ? 1.0 : 3.0) * v * v * v * v + 4 * o * v * v * v + 3 * o * o * v * v + 3 * o * o * o * v + o * o * o * o + (lambda ? 56.0 : 12.0) * o * o * v * v;
  return 8.0 * d;
}

// The relaxed-CC rule of cc() (cc_relaxed.hpp: kRelaxedOverMemory, docs/CHANGES.md Y1) for the DF-CCSD density: refused
// before any integral when the estimate exceeds twice memory_mb, a note (verbosity >= 1) between once and twice.
void check_density_memory(const SCF& scf, double need, bool lambda = true) {
  const char* what = lambda ? "the DF-CCSD density" : "the energy-only DF-CCSD";
  constexpr double kOver = 2.0;
  const double mb = scf.options().memory_mb, need_mb = std::ceil(need / 1048576.0);
  if (need > kOver * mb * 1048576.0) {
    char msg[512];
    std::snprintf(msg, sizeof msg,
                  "df_correlation: %s needs about %.0f MB (all fitted (pq|rs), integral blocks and amplitudes%s "
                  "in memory, no disk route), more than %g times memory_mb = %g; it runs with "
                  "memory_mb >= %.0f (over memory_mb, with a note) and within memory_mb >= %.0f, or use cc() (exact "
                  "integrals, which spills to disk)",
                  what, need_mb, lambda ? " and Lambda multipliers" : "", kOver, mb, std::ceil(need_mb / kOver), need_mb);
    throw std::runtime_error(msg);
  }
  if (need > mb * 1048576.0 && scf.options().verbosity >= 1)
    std::printf("     df_correlation: %s needs about %.0f MB, more than memory_mb = %g: runs over the limit "
                "(refused above %g times memory_mb)\n",
                what, need_mb, mb, kOver);
}

// UHF reference (stage 5c): fitted (pq|rs) over the active orbitals of each spin (occupied then virtual), UMP2 from
// them, CCSD / (T) with the spin-orbital equations (spin orbitals: occupied alpha, occupied beta, virtual alpha,
// virtual beta).
DFCorrelationResult df_correlation_open_shell(SCF& scf, const Result& hf, const DFCorrelationOptions& opt) {
  const Wavefunction& w = hf.wfn;
  const std::size_t nmo = w.nmo, nbf = w.nbf;
  const int nfci = opt.frozen_core;
  if (nfci < 0 || nfci > std::min(w.nalpha, w.nbeta)) throw std::invalid_argument("df_correlation: bad number of frozen core orbitals");
  const std::size_t fc = static_cast<std::size_t>(nfci);
  const std::size_t nocc[2] = {static_cast<std::size_t>(w.nalpha), static_cast<std::size_t>(w.nbeta)};
  std::size_t o[2], v[2];
  for (int s = 0; s < 2; ++s) o[s] = nocc[s] - fc, v[s] = nmo - nocc[s];
  const std::size_t O = o[0] + o[1], NV = v[0] + v[1];
  if (O == 0 || NV == 0) throw std::invalid_argument("df_correlation: no correlated electrons or no virtual orbitals");
  const bite::Basis& aux = *opt.aux_basis;
  const std::size_t naux = aux.nbf();
  DFCorrelationResult res;
  res.e_hf = hf.energy;
  res.naux = static_cast<int>(naux);
  const Matrix Jm12 = df_metric_inv_sqrt(aux);
  Timer tm("df_uhf");
  std::vector<double> B[2];
  std::size_t n[2];
  for (int s = 0; s < 2; ++s) {
    n[s] = o[s] + v[s];
    Matrix C(nbf, n[s]);
    for (std::size_t m = 0; m < nbf; ++m)
      for (std::size_t p = 0; p < n[s]; ++p) C(m, p) = w.C[s](m, fc + p);
    B[s] = df_b_tensor(scf.basis(), aux, C, C, Jm12);
  }
  const SpinIntegrals si = spin_integrals_from_b(B[0], n[0], B[1], n[1], naux);
  auto eps = [&](int s, std::size_t p) { return w.eps[s][fc + p]; };  // p: active index (occupied then virtual)
  // MP2: same spin 1/2 sum (ia|jb) [(ia|jb) - (ib|ja)] / D per spin, opposite spin sum (ia|jb)^2 / D
  for (int s1 = 0; s1 < 2; ++s1)
    for (int s2 = s1; s2 < 2; ++s2)
      for (std::size_t i = 0; i < o[s1]; ++i)
        for (std::size_t j = 0; j < o[s2]; ++j)
          for (std::size_t a = 0; a < v[s1]; ++a)
            for (std::size_t b = 0; b < v[s2]; ++b) {
              const double d = eps(s1, i) + eps(s2, j) - eps(s1, o[s1] + a) - eps(s2, o[s2] + b);
              const double k = si(s1, s2, i, o[s1] + a, j, o[s2] + b);
              if (s1 != s2) res.e_mp2_os += k * k / d;
              else res.e_mp2_ss += 0.5 * k * (k - si(s1, s2, i, o[s1] + b, j, o[s2] + a)) / d;
            }
  res.e_mp2 = res.e_mp2_os + res.e_mp2_ss;
  if (!opt.ccsd) return res;
  std::vector<SpinOrbital> so;
  for (int s = 0; s < 2; ++s)
    for (std::size_t k = 0; k < o[s]; ++k) so.push_back({s, k});
  for (int s = 0; s < 2; ++s)
    for (std::size_t a = 0; a < v[s]; ++a) so.push_back({s, o[s] + a});
  // shortcut: all (O + NV)^4 antisymmetrised fitted integrals are built for the spin-orbital solver, upgrade to spin-blocked equations that contract B directly
  const std::vector<double> G = antisymmetrized(si, so);
  Matrix foo(O, O), fvv(NV, NV);
  for (std::size_t k = 0; k < O; ++k) foo(k, k) = eps(so[k].spin, so[k].idx);
  for (std::size_t a = 0; a < NV; ++a) fvv(a, a) = eps(so[O + a].spin, so[O + a].idx);
  CCOptions co;
  co.conv_energy = opt.conv_energy, co.conv_residual = opt.conv_residual, co.max_iter = opt.max_iter, co.triples = opt.triples;
  co.density = false;
  const ccdetail::SpinOrbitalAmplitudes cs = ccdetail::ccsd_spin_orbital_amplitudes(G, O, NV, foo, fvv, co, nullptr, opt.density);
  res.e_ccsd = cs.e;
  res.e_triples = cs.e_triples;
  res.iterations = cs.iterations;
  if (!opt.density) return res;
  // unrelaxed density: HF occupations (frozen core included) plus gamma over the active spin orbitals, per spin
  res.iterations_lambda = cs.iterations_lambda;
  for (int s = 0; s < 2; ++s) {
    Matrix M(nmo, nmo);
    for (std::size_t p = 0; p < nocc[s]; ++p) M(p, p) = 1.0;
    for (std::size_t p = 0; p < O + NV; ++p)
      for (std::size_t q = 0; q < O + NV; ++q)
        if (so[p].spin == s && so[q].spin == s) M(fc + so[p].idx, fc + so[q].idx) += cs.gamma(p, q);
    res.D[s] = la::gemm(la::gemm(w.C[s], false, M, false), false, w.C[s], true);
  }
  return res;
}

}  // namespace

DFCorrelationResult df_correlation(SCF& scf, const Result& hf, const DFCorrelationOptions& opt) {
  const Wavefunction& w = hf.wfn;
  // a double hybrid's SCF part is a reference for the MP2 energy (dusk::double_hybrid)
  const bool dh = scf.options().method != "hf" && dft::is_double_hybrid_method(scf.options().method);
  if (scf.options().method != "hf" && !dh)
    throw std::invalid_argument("df_correlation: the reference must be Hartree-Fock (or a double hybrid, MP2 only)");
  if (dh && opt.ccsd) throw std::invalid_argument("df_correlation: a double-hybrid reference takes MP2 only (ccsd = false)");
  if (!dh && (scf.options().jk == JKMethod::RI || scf.options().jk == JKMethod::COSX)) throw std::invalid_argument("df_correlation: the reference must use exact integrals, not RI or COSX");
  if (dh && w.restricted_open) throw std::invalid_argument("df_correlation: a double hybrid on a restricted open-shell reference is not supported");
  const bool rohf = w.restricted_open && opt.open_shell;
  const bool uhf = w.unrestricted && !w.restricted_open && opt.open_shell;
  if (!uhf && !rohf && (w.unrestricted || w.restricted_open || w.nalpha != w.nbeta))
    throw std::invalid_argument("df_correlation: only restricted closed-shell references are supported (UHF, ROHF: set open_shell)");
  if (!hf.converged) throw std::invalid_argument("df_correlation: the SCF did not converge");
  if (opt.aux_basis == nullptr) throw std::invalid_argument("df_correlation: no auxiliary basis");
  if (opt.aux_basis->angular() != scf.basis().angular())
    throw std::invalid_argument("df_correlation: orbital and auxiliary basis differ in angular type");
  if (opt.triples && !opt.ccsd) throw std::invalid_argument("df_correlation: triples needs ccsd");
  if (opt.density && !opt.ccsd) throw std::invalid_argument("df_correlation: density is the CCSD density and needs ccsd");
  if (opt.density && opt.triples)
    throw std::invalid_argument("df_correlation: no CCSD(T) density with fitted integrals (density with triples = false)");
  if (opt.density && !rohf) {  // (an ROHF reference has no fitted CCSD: refused below)
    if ((uhf ? std::min(w.nalpha, w.nbeta) : w.nalpha) < opt.frozen_core || opt.frozen_core < 0)
      throw std::invalid_argument("df_correlation: bad number of frozen core orbitals");
    check_density_memory(scf, density_bytes(w.nmo, static_cast<std::size_t>(w.nalpha), static_cast<std::size_t>(w.nbeta),
                                            static_cast<std::size_t>(opt.frozen_core), opt.aux_basis->nbf(), uhf));
  }
  if (opt.ccsd && !opt.density && !rohf) {  // energy-only CCSD / (T): same rule before any fitted integral
    const std::size_t nfc = static_cast<std::size_t>(std::max(opt.frozen_core, 0));
    if (nfc <= static_cast<std::size_t>(uhf ? std::min(w.nalpha, w.nbeta) : w.nalpha))
      check_density_memory(scf, density_bytes(w.nmo, static_cast<std::size_t>(w.nalpha), static_cast<std::size_t>(w.nbeta), nfc,
                                              opt.aux_basis->nbf(), uhf, false), false);
  }
  if (uhf) return df_correlation_open_shell(scf, hf, opt);
  if (rohf) {  // semicanonical ROHF-MP2 (post/rohf_semicanonical.hpp): fitted UMP2 doubles + singles
    if (opt.ccsd) throw std::invalid_argument("df_correlation: an ROHF reference gives MP2 only (ccsd = false)");
    double e_singles = 0;
    DFCorrelationResult r = df_correlation_open_shell(scf, rohf_semicanonical(hf, opt.frozen_core, e_singles, "df_correlation"), opt);
    r.e_mp2_singles = e_singles;
    r.e_mp2 += e_singles;
    return r;
  }
  const std::size_t nmo = w.nmo, nocc = static_cast<std::size_t>(w.nalpha), nbf = w.nbf;
  if (opt.frozen_core < 0 || static_cast<std::size_t>(opt.frozen_core) >= nocc)
    throw std::invalid_argument("df_correlation: bad number of frozen core orbitals");
  const std::size_t nfc = static_cast<std::size_t>(opt.frozen_core), no = nocc - nfc, nv = nmo - nocc;
  if (nv == 0) throw std::invalid_argument("df_correlation: no virtual orbitals");
  const bite::Basis& aux = *opt.aux_basis;
  const std::size_t naux = aux.nbf();
  const std::vector<double>& eps = w.eps[0];

  DFCorrelationResult res;
  res.e_hf = hf.energy;
  res.naux = static_cast<int>(naux);
  const Matrix Jm12 = df_metric_inv_sqrt(aux);
  Matrix Co(nbf, no), Cv(nbf, nv);
  for (std::size_t m = 0; m < nbf; ++m) {
    for (std::size_t i = 0; i < no; ++i) Co(m, i) = w.C[0](m, nfc + i);
    for (std::size_t a = 0; a < nv; ++a) Cv(m, a) = w.C[0](m, nocc + a);
  }
  {
    Timer tm("df_mp2");
    const std::vector<double> B = df_b_tensor(scf.basis(), aux, Co, Cv, Jm12);  // [i][a][P]
    Matrix Bi(nv, naux), Bj(nv, naux);
    for (std::size_t i = 0; i < no; ++i)
      for (std::size_t j = 0; j < no; ++j) {
        std::copy(B.begin() + i * nv * naux, B.begin() + (i + 1) * nv * naux, Bi.a.begin());
        std::copy(B.begin() + j * nv * naux, B.begin() + (j + 1) * nv * naux, Bj.a.begin());
        const Matrix K = la::gemm(Bi, false, Bj, true);  // (ia|jb)
        for (std::size_t a = 0; a < nv; ++a)
          for (std::size_t b = 0; b < nv; ++b) {
            const double d = eps[nfc + i] + eps[nfc + j] - eps[nocc + a] - eps[nocc + b];
            res.e_mp2_os += K(a, b) * K(a, b) / d;
            res.e_mp2_ss += K(a, b) * (K(a, b) - K(b, a)) / d;
          }
      }
    res.e_mp2 = res.e_mp2_os + res.e_mp2_ss;
  }
  if (!opt.ccsd) return res;

  const std::size_t n = no + nv;
  Matrix Ca(nbf, n);
  for (std::size_t m = 0; m < nbf; ++m)
    for (std::size_t p = 0; p < n; ++p) Ca(m, p) = w.C[0](m, nfc + p);
  // shortcut: all n^4 fitted (pq|rs) are built for the closed-shell solver, upgrade to a solver that contracts B directly
  const std::vector<double> g = df_four_index(df_b_tensor(scf.basis(), aux, Ca, Ca, Jm12), n, naux);
  Matrix foo(no, no), fvv(nv, nv);
  for (std::size_t i = 0; i < no; ++i) foo(i, i) = eps[nfc + i];
  for (std::size_t a = 0; a < nv; ++a) fvv(a, a) = eps[nocc + a];
  CCOptions co;
  co.conv_energy = opt.conv_energy, co.conv_residual = opt.conv_residual, co.max_iter = opt.max_iter, co.triples = opt.triples;
  // the tape pool's budget: memory_mb less the fitted (pq|rs) and the metric held here
  const ccdetail::PoolBudget pb{scf.options().memory_mb * 1048576.0, 8.0 * double(g.size() + Jm12.a.size()), scf.options().verbosity};
  const ccdetail::ClosedShellAmplitudes cs = ccdetail::ccsd_closed_shell_amplitudes(g, no, nv, foo, fvv, co, nullptr, opt.density, pb);
  res.e_ccsd = cs.e;
  res.e_triples = cs.e_triples;
  res.iterations = cs.iterations;
  if (!opt.density) return res;
  // unrelaxed density (as cc_closed_shell): alpha = HF occupations (frozen core included) + gamma / 2 over the active orbitals
  res.iterations_lambda = cs.iterations_lambda;
  Matrix M(nmo, nmo);
  for (std::size_t p = 0; p < n; ++p)
    for (std::size_t q = 0; q < n; ++q) M(nfc + p, nfc + q) = 0.5 * cs.gamma(p, q);
  for (std::size_t p = 0; p < nocc; ++p) M(p, p) += 1.0;
  res.D[0] = la::gemm(la::gemm(w.C[0], false, M, false), false, w.C[0], true);
  res.D[1] = res.D[0];
  return res;
}

}  // namespace dusk
