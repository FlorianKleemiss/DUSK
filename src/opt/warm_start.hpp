// Internal: the warm start of an SCF at a new geometry from the orbitals of another (dusk/opt.hpp, dusk/hessian.hpp).
#pragma once

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "dusk/opt.hpp"
#include "dusk/scf.hpp"

namespace dusk::opt {

/// The orbitals of w made orthonormal in the overlap S of the new geometry: C (C^T S C)^-1/2 (Loewdin), per spin.
/// Returns false (w partly changed, do not use it) when the basis size of w is not that of S.
bool reorthonormalise(Wavefunction& w, const Matrix& S);

/// Energy and gradient of make(m), started from the orbitals `prev` (none: from the SCF's own guess), which become those of m;
/// `add` is added to both. The Result goes to `r` if given
EnergyGradient evaluate_scf(const Molecule& m, const SCFFactory& make, std::optional<Wavefunction>& prev, bool grid_response,
                            const EnergyGradientFunction& add, Result* r = nullptr);

/// Throws std::invalid_argument unless the SCF a factory made has the atoms of `m` (positions to 1e-8 bohr): the energy
/// and gradient would be those of another geometry than the one asked for.
inline void check_factory_atoms(const SCF& scf, const Molecule& m, const char* who) {
  const auto& atoms = scf.molecule().atoms;
  bool same = atoms.size() == m.atoms.size();
  for (std::size_t a = 0; same && a < atoms.size(); ++a) {
    same = atoms[a].Z == m.atoms[a].Z;
    for (int k = 0; k < 3; ++k) same = same && std::abs(atoms[a].position[k] - m.atoms[a].position[k]) <= 1e-8;
  }
  if (!same)
    throw std::invalid_argument(std::string(who) + ": the factory's SCF does not have the requested atoms (a factory must "
                                                   "not move them, e.g. by symmetrise)");
}

}  // namespace dusk::opt
