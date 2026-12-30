// Internal: the warm start of an SCF at a new geometry from the orbitals of another (dusk/opt.hpp, dusk/hessian.hpp).
#pragma once

#include <optional>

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

}  // namespace dusk::opt
