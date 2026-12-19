#pragma once

#include <array>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

#include "dusk/scf.hpp"

namespace testing_dusk {

// A directory under the system temp directory that belongs to this process alone (name carries the pid), so test
// processes running in parallel never share files. Created on first use, removed when the process exits.
inline const std::filesystem::path& temp_dir() {
  struct Dir {
    std::filesystem::path p;
    Dir() {
#if defined(_WIN32)
      const long pid = _getpid();
#else
      const long pid = static_cast<long>(::getpid());
#endif
      // create_directory fails (returns false) if the name exists: another job on the node in a different pid
      // namespace (or a left-over of a killed run) is never emptied or shared; take the next suffix instead
      const auto base = std::filesystem::temp_directory_path() / ("dusk_test_" + std::to_string(pid));
      for (int k = 0;; ++k) {
        p = k == 0 ? base : std::filesystem::path(base.string() + "_" + std::to_string(k));
        if (std::filesystem::create_directory(p)) break;
        if (k > 1000) throw std::runtime_error("cannot create a private test directory under " + base.string());
      }
    }
    ~Dir() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  };
  static const Dir d;
  return d.p;
}

inline dusk::Molecule make_mol(const std::vector<std::pair<int, std::array<double, 3>>>& angstrom, int charge = 0,
                                 int mult = 1) {
  dusk::Molecule m;
  m.charge = charge;
  m.multiplicity = mult;
  for (const auto& [Z, p] : angstrom)
    m.atoms.push_back({Z, {p[0] * bite::bohr_per_angstrom, p[1] * bite::bohr_per_angstrom, p[2] * bite::bohr_per_angstrom}});
  return m;
}

inline dusk::Molecule water() {
  return make_mol({{8, {0, 0, 0.117790}}, {1, {0, 0.755453, -0.471161}}, {1, {0, -0.755453, -0.471161}}});
}
inline dusk::Molecule methyl() {
  return make_mol({{6, {0, 0, 0}}, {1, {1.079, 0, 0}}, {1, {-0.5395, 0.934441, 0}}, {1, {-0.5395, -0.934441, 0}}}, 0, 2);
}

inline dusk::Options tight(bool uhf = false) {
  dusk::Options o;
  o.convergence = dusk::Convergence::tight();
  o.integral_threshold = 1e-14;
  o.verbosity = 0;
  if (uhf) o.reference = dusk::Reference::Unrestricted;
  return o;
}

inline dusk::Result run(const dusk::Molecule& m, const char* basis, const dusk::Options& o) {
  dusk::SCF scf(m, dusk::load_basis(m, basis), o);
  return scf.run();
}

}  // namespace testing_dusk
