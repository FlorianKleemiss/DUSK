// Internal: the warm start of an SCF at a new geometry from the orbitals of another (dusk/opt.hpp, dusk/hessian.hpp).
#pragma once

#include "dusk/scf.hpp"

namespace dusk::opt {

/// The orbitals of w made orthonormal in the overlap S of the new geometry: C (C^T S C)^-1/2 (Loewdin), per spin.
/// Returns false (w partly changed, do not use it) when the basis size of w is not that of S.
bool reorthonormalise(Wavefunction& w, const Matrix& S);

}  // namespace dusk::opt
