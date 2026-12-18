// Internal: spin-free one-electron X2C (sfX2C-1e) core Hamiltonian (docs/x2c.md).
#pragma once

#include <span>

#include <bite/basis.hpp>

#include "dusk/matrix.hpp"
#include "dusk/options.hpp"

namespace dusk {

/// sfX2C-1e one-electron Hamiltonian (nbf x nbf, in `basis` as given) for the point charges `nuclei`, speed of light
/// opt.light_speed, bite threads opt.threads. Decontracts the basis (per atom and l one primitive shell per distinct
/// exponent, exponents equal to 9 decimals merged as pyscf's decontract_basis does), builds S, T, V and
/// W = bite::pnucp there, solves the modified Dirac equation
///   [V  T          ] [A]   [S  0        ] [A]
///   [T  W/4c^2 - T ] [B] = [0  T/(2c^2) ] [B] E
/// and keeps its electronic solutions (E > -c^2); h = S A (A^T S A)^-1/2 E (A^T S A)^-1/2 A^T S (pyscf's
/// _x2c1e_get_hcore) is projected onto the contracted functions. Throws std::invalid_argument if light_speed is not
/// finite and > 0; bite's limits apply to the decontracted shells (pnucp: l <= 9).
/// Rounding: the eigenproblem has norm ~ 2 c^2, so h carries about 1e-16 * 2 c^2 per element (1e-11 Eh at c = 137;
/// at c ~ 1e5 and above the result is noise, as in pyscf).
Matrix x2c_core_hamiltonian(const bite::Basis& basis, std::span<const bite::PointCharge> nuclei, const Options& opt);

}  // namespace dusk
