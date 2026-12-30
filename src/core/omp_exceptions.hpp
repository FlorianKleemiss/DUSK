// Internal: an exception that leaves an OpenMP region terminates the process. OmpExceptions keeps the first exception a
// guarded body throws and rethrows it after the region. Guard the body of each loop iteration, not the region: a thread
// whose iteration threw still reaches the region's barriers and work-sharing constructs. Once one body has thrown, the
// later guarded bodies are skipped.
#pragma once

#include <atomic>
#include <exception>
#include <stdexcept>

namespace dusk {

class OmpExceptions {
 public:
  /// Runs f unless an earlier guarded body threw; keeps the first exception. Returns false when f did not complete.
  template <class F>
  bool run(F&& f) noexcept {
    if (failed_.load(std::memory_order_relaxed)) return false;
    try {
      f();
      return true;
    } catch (...) {
#pragma omp critical(dusk_omp_exceptions)
      if (!e_) e_ = std::current_exception();
      failed_.store(true, std::memory_order_relaxed);
      return false;
    }
  }
  bool failed() const { return failed_.load(std::memory_order_relaxed); }
  /// After the region: rethrows the kept exception, if any.
  void rethrow() const {
    if (e_) std::rethrow_exception(e_);
  }

 private:
  std::exception_ptr e_;
  std::atomic<bool> failed_{false};
};

// Test seam: omp_fault_site = s (s > 0) makes the next omp_fault_point(s) throw std::runtime_error("injected OpenMP fault") once;
// 0 is off. Sites: 1 RI-K half transform, 2 XC block loop, 3 Becke grid weights, 4 CI apply_E, 5 CI diagonal, 6 CI sigma beta,
// 7 CI sigma alpha, 8 MO integral transpose, 9 tape scale/axpy, 10 tape permute,
// 11 CC spin-orbital MO block, 12 CC RHF packed (ac|bd), 13 CC RHF (ac|bd) apply, 14 CC UHF MO block cut, 15 CC UHF streamed
// slices. Costs a relaxed load.
inline std::atomic<int> omp_fault_site{0};
inline void omp_fault_point(int site) {
  int s = site;
  if (omp_fault_site.load(std::memory_order_relaxed) == site && omp_fault_site.compare_exchange_strong(s, 0))
    throw std::runtime_error("injected OpenMP fault");
}

}  // namespace dusk
