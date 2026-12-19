// dusk_local <xyz> <basis> <frozen_core> <canon|local> [lno_threshold pair_threshold domain_threshold [flags [memory_mb]]]
// One correlation calculation on a tightly converged RHF reference; one line of output (issue #10 size series).
//   canon   dusk::mp2 + dusk::cc (CCSD; with flag t also (T))
//   local   dusk::local_correlation with Pipek-Mezey orbitals and CCSD (flag t: also the per-cluster (T))
//   flags   t = (T);  m = MP2 only (local) / MP2 only (canon);  d = density fitting with def2-svp-rifit
//           (canon: dusk::df_correlation, local: LocalCorrelationOptions::aux_basis);  D = unrelaxed densities (local:
//           LocalCorrelationOptions::density, NoSpherA2's -occ setting; alpha block printed as dn_ = Frobenius norm, dw_ = a weighted
//           sum, %.17g);  - = none
//   memory_mb Options::memory_mb of the correlation call (default: Options' default)
//   e_*     energies printed with %.17g
//   wall    seconds of the correlation call(s), SCF excluded;  t_<name>  exclusive seconds of the timed sections
//   peak_mb peak resident memory of the process
// Threads: OMP_NUM_THREADS / MKL_NUM_THREADS of the environment.
#include "proc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

#include "core/timer.hpp"
#include "dusk/cc.hpp"
#include "dusk/df_corr.hpp"
#include "dusk/local.hpp"
#include "dusk/mp2.hpp"
#include "dusk/scf.hpp"

int main(int argc, char** argv) {
  using namespace dusk;
  if (argc < 5) {
    std::puts("usage: dusk_local <xyz> <basis> <frozen_core> <canon|local> [lno pair domain [flags]]");
    return 2;
  }
  try {
    const std::string xyz = argv[1], bas = argv[2], mode = argv[4], flags = argc > 8 ? argv[8] : "-";
    const double memory_mb = argc > 9 ? std::atof(argv[9]) : 0.0;
    const int nfc = std::atoi(argv[3]);
    const double lno = argc > 5 ? std::atof(argv[5]) : 1e-6, pair = argc > 6 ? std::atof(argv[6]) : 0.0,
                 dom = argc > 7 ? std::atof(argv[7]) : 0.0;
    auto has = [&](char c) { return flags.find(c) != std::string::npos; };
    Options o;
    o.convergence = {1e-11, 1e-8, 1e-8, 1e-9, 1e-8};  // the tests' tighter setting did not converge for C6H14
    o.integral_threshold = 1e-14;
    o.verbosity = 0;
    const Molecule mol = read_xyz(xyz, 0, 1);
    const bite::Basis basis = load_basis(mol, bas);
    SCF scf(mol, basis, o);
    const Result hf = scf.run();
    if (!hf.converged) throw std::runtime_error("SCF not converged");
    if (memory_mb > 0) scf.options().memory_mb = memory_mb;
    TimerTable tab;
    std::printf("%s %s nfc=%d %s nbf=%zu nocc=%d", xyz.c_str(), bas.c_str(), nfc, mode.c_str(), basis.nbf(), hf.wfn.nalpha);
    const auto t0 = std::chrono::steady_clock::now();
    std::optional<bite::Basis> aux;
    if (has('d')) aux = load_basis(mol, "def2-svp-rifit");
    if (mode == "canon" && has('d')) {
      TimerScope scope(tab);
      const DFCorrelationResult r = df_correlation(scf, hf, {.aux_basis = &*aux, .frozen_core = nfc, .ccsd = !has('m'), .triples = has('t'),
                                                             .conv_energy = 1e-10, .conv_residual = 1e-8});
      std::printf(" df naux=%d e_mp2=%.17g e_ccsd=%.17g e_t=%.17g it=%d", r.naux, r.e_mp2, r.e_ccsd, r.e_triples, r.iterations);
    } else if (mode == "canon") {
      TimerScope scope(tab);
      const double emp2 = mp2(scf, hf, {.frozen_core = nfc, .relaxed = false}).e_corr;
      std::printf(" e_mp2=%.17g", emp2);
      if (!has('m')) {
        const CCResult r = cc(scf, hf, {.frozen_core = nfc, .conv_energy = 1e-10, .conv_residual = 1e-8, .triples = has('t'), .density = false});
        std::printf(" e_ccsd=%.17g e_t=%.17g it=%d", r.e_ccsd_corr, r.e_triples, r.iterations);
      }
    } else if (mode == "local") {
      LocalCorrelationOptions lo;
      lo.frozen_core = nfc, lo.lno_threshold = lno, lo.pair_threshold = pair, lo.domain_threshold = dom;
      lo.ccsd = !has('m');
      lo.conv_residual = 1e-8, lo.conv_energy = 1e-10;
      lo.triples = has('t');
      lo.density = has('D');
      if (has('d')) lo.aux_basis = &*aux;
      LocalCorrelationResult r;
      {
        TimerScope scope(tab);
        r = local_correlation(scf, hf, lo);
      }
      auto stats = [](const std::vector<int>& x, const char* name) {
        double av = 0;
        for (int n : x) av += n;
        std::printf(" %s=%.1f(%d-%d)", name, av / x.size(), *std::min_element(x.begin(), x.end()), *std::max_element(x.begin(), x.end()));
      };
      std::printf(" lno=%.0e pair=%.0e dom=%.0e e_mp2_full=%.17g e_mp2=%.17g e_ccsd=%.17g e_ccsd_corr=%.17g e_t=%.17g nvir=%d", lno, pair,
                  dom, r.e_mp2_full, r.e_mp2, r.e_ccsd, r.e_ccsd_corrected, r.e_triples, r.nvir);
      stats(r.n_occ, "occ");
      stats(r.n_lno, "lno");
      stats(r.n_bf, "bf");
      stats(r.n_atoms, "atoms");
      auto fingerprint = [](const Matrix& d, const char* name) {
        double fn = 0, dw = 0;
        for (std::size_t i = 0; i < d.rows; ++i)
          for (std::size_t j = 0; j < d.cols; ++j) fn += d(i, j) * d(i, j), dw += d(i, j) / (1.0 + i + 2.0 * j);
        std::printf(" dn_%s=%.17g dw_%s=%.17g", name, std::sqrt(fn), name, dw);
      };
      if (lo.density) {
        fingerprint(r.D_mp2[0], "mp2");
        if (lo.ccsd) fingerprint(r.D_ccsd[0], "ccsd");
      }
    } else {
      throw std::runtime_error("unknown mode " + mode);
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double ws = 0, commit = 0;
    proc_peak_mb(ws, commit);
    std::printf(" wall=%.2f peak_mb=%.0f", wall, ws);
    for (const auto& e : tab.entries()) std::printf(" t_%s=%.2f", e.name, e.excl);
    std::printf("\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
