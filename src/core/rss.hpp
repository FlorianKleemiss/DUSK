#pragma once
// Resident memory of the process for the verbosity output (src/hessian/analytic.cpp has its own copy, rss_text)

#include <cstdio>
#include <string>

namespace dusk {

/// "rss X MB, peak Y MB" of the process (Linux: VmRSS, VmHWM of /proc/self/status); "" elsewhere
inline std::string rss_note() {
#if defined(__linux__)
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) return "";
  char line[256];
  long rss = -1, hwm = -1;
  while (std::fgets(line, sizeof line, f)) {
    std::sscanf(line, "VmRSS: %ld kB", &rss);
    std::sscanf(line, "VmHWM: %ld kB", &hwm);
  }
  std::fclose(f);
  char buf[64];
  std::snprintf(buf, sizeof buf, "rss %ld MB, peak %ld MB", rss / 1024, hwm / 1024);
  return buf;
#else
  return "";
#endif
}

}  // namespace dusk
