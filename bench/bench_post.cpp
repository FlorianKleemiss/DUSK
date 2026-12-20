// dusk_post <xyz> <basis> <rhf|uhf> <multiplicity> <mp2|mpn|cc> <frozen_core> <variant> <flags>
// One post-HF call on a tightly converged HF reference; one line of output. Run one call per process (peak memory).
//   method mp2 | mpn | cc;  flags  mpn: 3 = MP3 (default), s = MP4(SDQ), 4 = MP4, d = density;  mp2: r = relaxed density;  cc: t = (T), d = Lambda + density, T = (T) + density with the (T) part, r = also the orbital-relaxed density (as NoSpherA2's
//   ccsd_density = "relaxed"; BENCH_DENSITY_OUT then gets D_relaxed);  - = none
//   variant  new = the default code path; the others switch single optimisations off, for old-against-new timings:
//            so = cc with the equations on full spin-orbital tensors (CCOptions::spin_adapted = false), not the
//                 closed-shell (restricted) or spin-blocked (unrestricted) ones
//            old = so, and the tensor kernels of cc as first written (tn::reference_kernels)
//            df = cc through df_correlation (every correlation integral fitted, aux <basis>-rifit, or BENCH_AUX_BASIS); flags t, d
//                 as for cc (the DF-CCSD density; no T or r)
//   wall     seconds of the mp2() / cc() call, SCF excluded;  t_<name>  exclusive seconds of the sections inside;
//            s_cc_<stage>  inclusive seconds of the stages of cc(): integrals (AO integrals, MO transformation, blocks),
//            amplitudes, triples, lambda, density (assembly of the AO density from the last Lambda pass)
//   peak_mb  peak resident memory of the process
//   pool_peak_mb, pool_cap_mb  most bytes the tape's buffer pool held during cc() / mpn() and its cap (-1: none)
// Threads: OMP_NUM_THREADS / MKL_NUM_THREADS of the environment. BENCH_MEMORY_MB, BENCH_SPILL, BENCH_SCRATCH: the
// post-HF memory limit (Options::memory_mb, spill, scratch_dir), applied after the SCF. BENCH_AUX_BASIS=<name>: mp2 as RI-MP2
// with that auxiliary basis (MP2Options::aux_basis). BENCH_SCF_JK=direct: the SCF (and MP2's CPHF) integral-direct, so
// that peak_mb is the post-HF step's and not the stored integrals'. BENCH_STRIDED_GEMM=0: the tape's contractions without the strided
// dgemm loops (tn::strided_gemm), one binary for old/new timings in configurations ab.sh does not build. BENCH_DENSITY_OUT=<file>: cc with
// a density writes D (alpha, then beta, row-major) there, one element per line with %.17g (old/new comparisons).
#include "proc.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>

#include <bite/drivers.hpp>

#include "core/timer.hpp"
#include "dusk/cc.hpp"
#include "dusk/df_corr.hpp"
#include "dusk/mp2.hpp"
#include "dusk/mpn.hpp"
#include "dusk/scf.hpp"
#include "post/tape.hpp"

int main(int argc, char** argv) {
  using namespace dusk;
  if (argc < 9) {
    std::puts("usage: dusk_post <xyz> <basis> <rhf|uhf> <multiplicity> <mp2|mpn|cc> <frozen_core> <variant> <flags>");
    return 2;
  }
  try {
    const std::string xyz = argv[1], bas = argv[2], ref = argv[3], method = argv[5], variant = argv[7], flags = argv[8];
    const int mult = std::atoi(argv[4]), nfc = std::atoi(argv[6]);
    if (variant != "new" && variant != "so" && variant != "old" && variant != "df") throw std::runtime_error("unknown variant " + variant);
    auto has = [&](char c) { return flags.find(c) != std::string::npos; };
    Options o;
    o.convergence = Convergence::tight();
    o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
    o.integral_threshold = 1e-14;
    o.verbosity = 0;
    if (ref == "uhf") o.reference = Reference::Unrestricted;
    if (const char* e = std::getenv("BENCH_SCF_JK"); e != nullptr && !std::strcmp(e, "direct")) o.jk = JKMethod::Direct;
    const Molecule mol = read_xyz(xyz, 0, mult);
    const bite::Basis basis = load_basis(mol, bas);
    SCF scf(mol, basis, o);
    const Result hf = scf.run();
    if (!hf.converged) throw std::runtime_error("SCF not converged");
    tn::reference_kernels = variant == "old";
    if (const char* e = std::getenv("BENCH_STRIDED_GEMM")) tn::strided_gemm = std::atoi(e);  // 0: the one-dgemm path (before AA3)
    // the post-HF memory limit, applied after the SCF (which keeps the default): BENCH_MEMORY_MB, BENCH_SPILL
    // (auto|never|always), BENCH_SCRATCH (Options::scratch_dir)
    if (const char* e = std::getenv("BENCH_MEMORY_MB")) scf.options().memory_mb = std::atof(e);
    if (const char* e = std::getenv("BENCH_SPILL"))
      scf.options().spill = !std::strcmp(e, "never") ? Spill::Never : !std::strcmp(e, "always") ? Spill::Always : Spill::Auto;
    if (const char* e = std::getenv("BENCH_SCRATCH")) scf.options().scratch_dir = e;
    TimerTable tab;
    double wall = 0;
    // what a density is checked by: electron count Tr(D S) - N and the dipole moment (origin 0) of `chk` (default: D);
    // BENCH_DENSITY_OUT gets D
    auto check_density = [&](const std::array<Matrix, 2>& D, const std::array<Matrix, 2>* chk = nullptr) {
      const std::array<Matrix, 2>& C = chk ? *chk : D;
      const std::size_t n = basis.nbf();
      double tr = -(hf.wfn.nalpha + hf.wfn.nbeta);
      for (int s = 0; s < 2; ++s)
        for (std::size_t i = 0; i < n * n; ++i) tr += C[s].a[i] * scf.overlap().a[i];
      const auto m = bite::multipole(basis, {0, 0, 0}, 1);
      double mu[3];
      for (int x = 0; x < 3; ++x) {
        mu[x] = 0;
        for (const auto& a : mol.atoms) mu[x] += a.Z * a.position[x];
        for (int s = 0; s < 2; ++s)
          for (std::size_t i = 0; i < n * n; ++i) mu[x] -= C[s].a[i] * m[x * n * n + i];
      }
      std::printf(" trace_err=%.2e dipole=%.10f,%.10f,%.10f", tr, mu[0], mu[1], mu[2]);
      if (chk) {  // the dipole and Tr(D h) of D itself (the relaxed density)
        double mr[3], trh = 0;
        for (int x = 0; x < 3; ++x) {
          mr[x] = 0;
          for (const auto& a : mol.atoms) mr[x] += a.Z * a.position[x];
          for (int s = 0; s < 2; ++s)
            for (std::size_t i = 0; i < n * n; ++i) mr[x] -= D[s].a[i] * m[x * n * n + i];
        }
        for (int s = 0; s < 2; ++s)
          for (std::size_t i = 0; i < n * n; ++i) trh += D[s].a[i] * scf.core_hamiltonian().a[i];
        std::printf(" dipole_d=%.12f,%.12f,%.12f trh_d=%.12f", mr[0], mr[1], mr[2], trh);
      }
      if (const char* e = std::getenv("BENCH_DENSITY_OUT")) {
        std::FILE* f = std::fopen(e, "w");
        if (!f) throw std::runtime_error(std::string("cannot write ") + e);
        for (int s = 0; s < 2; ++s)
          for (double x : D[s].a) std::fprintf(f, "%.17g\n", x);
        std::fclose(f);
      }
    };
    std::printf("%s %s %s %s nfc=%d %s flags=%s nbf=%zu", xyz.c_str(), bas.c_str(), ref.c_str(), method.c_str(), nfc, variant.c_str(),
                flags.c_str(), basis.nbf());
    if (method == "mp2") {
      MP2Options mo{.frozen_core = nfc, .relaxed = has('r')};
      std::optional<bite::Basis> aux;  // BENCH_AUX_BASIS=<name>: RI-MP2 with that auxiliary basis
      if (const char* e = std::getenv("BENCH_AUX_BASIS")) aux.emplace(load_basis(mol, e)), mo.aux_basis = &*aux;
      const auto t0 = std::chrono::steady_clock::now();
      MP2Result r;
      {
        TimerScope scope(tab);
        r = mp2(scf, hf, mo);
      }
      wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double dsum = 0;  // a checksum of the densities
      for (int s = 0; s < 2; ++s) {
        for (double x : r.D_unrelaxed[s].a) dsum += x * x;
        for (double x : r.D_relaxed[s].a) dsum += x * x;
      }
      std::printf(" e_hf=%.13f e_ss=%.14f e_os=%.14f dsum=%.12f", r.e_hf, r.e_same_spin, r.e_opposite_spin, dsum);
    } else if (method == "mpn") {
      MPnOptions po{.method = has('4') ? MPnMethod::MP4 : has('s') ? MPnMethod::MP4SDQ : MPnMethod::MP3, .frozen_core = nfc,
                    .density = has('d')};
      const auto t0 = std::chrono::steady_clock::now();
      MPnResult r;
      {
        TimerScope scope(tab);
        r = mpn(scf, hf, po);
      }
      wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double dsum = 0;
      for (int s = 0; s < 2; ++s)
        for (double x : r.D[s].a) dsum += x * x;
      std::printf(" e_hf=%.13f e2=%.14f e3=%.14f e4sdq=%.14f e4t=%.14f dsum=%.12f", r.e_hf, r.e2, r.e3, r.e4_sdq, r.e4_t, dsum);
    } else if (variant == "df") {
      const char* auxname = std::getenv("BENCH_AUX_BASIS");
      const bite::Basis aux = load_basis(mol, auxname ? std::string(auxname) : bas + "-rifit");
      DFCorrelationOptions fo{.aux_basis = &aux, .frozen_core = nfc, .ccsd = true, .triples = has('t'), .open_shell = ref == "uhf", .density = has('d')};
      const auto t0 = std::chrono::steady_clock::now();
      DFCorrelationResult r;
      {
        TimerScope scope(tab);
        r = df_correlation(scf, hf, fo);
      }
      wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double dsum = 0;
      for (int s = 0; s < 2; ++s)
        for (double x : r.D[s].a) dsum += x * x;
      std::printf(" naux=%d e_hf=%.13f e_ccsd=%.14f e_t=%.14f dsum=%.12f it=%d itl=%d", r.naux, r.e_hf, r.e_ccsd, r.e_triples, dsum, r.iterations,
                  r.iterations_lambda);
      if (fo.density) check_density(r.D);
    } else {
      CCOptions co{.frozen_core = nfc, .triples = has('t') || has('T'), .density = has('d') || has('T') || has('r'), .triples_density = has('T'),
                   .relaxed_density = has('r')};
      co.spin_adapted = variant == "new";
      // BENCH_CC_CONV=<energy>,<residual>: CCOptions::conv_energy, conv_residual (default: CCOptions' defaults)
      if (const char* e = std::getenv("BENCH_CC_CONV")) {
        const char* comma = std::strchr(e, ',');
        if (!comma) throw std::runtime_error("BENCH_CC_CONV needs <energy>,<residual>");
        co.conv_energy = std::atof(e), co.conv_residual = std::atof(comma + 1);
      }
      const auto t0 = std::chrono::steady_clock::now();
      CCResult r;
      {
        TimerScope scope(tab);
        r = cc(scf, hf, co);
      }
      wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      double dsum = 0;
      for (int s = 0; s < 2; ++s)
        for (double x : r.D[s].a) dsum += x * x;
      std::printf(" e_hf=%.13f e_ccsd=%.14f e_t=%.14f dsum=%.12f it=%d itl=%d", r.e_hf, r.e_ccsd_corr, r.e_triples, dsum, r.iterations,
                  r.iterations_lambda);
      if (co.density) check_density(co.relaxed_density ? r.D_relaxed : r.D, &r.D);
    }
    double ws = 0, commit = 0;
    proc_peak_mb(ws, commit);
    std::printf(" wall=%.3f peak_mb=%.0f", wall, ws);
    const tn::PoolStats ps = tn::pool_stats();  // the buffer pool of the last cc() / mpn() call (cap -1: none)
    std::printf(" pool_peak_mb=%.1f pool_cap_mb=%.1f", ps.peak / 1048576.0, ps.cap_min < tn::kNoCap ? ps.cap_min / 1048576.0 : -1.0);
    for (const auto& e : tab.entries()) std::printf(" t_%s=%.3f", e.name, e.excl);
    for (const auto& e : tab.entries())  // the stages of cc(), everything inside them included
      if (std::strncmp(e.name, "cc_", 3) == 0) std::printf(" s_%s=%.3f", e.name, e.incl);
    std::printf("\n");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 2;
  }
}
