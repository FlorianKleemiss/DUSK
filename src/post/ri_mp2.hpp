// Internal: density-fitted MP2 over canonical orbitals of one (closed shell) or two spins: energies, the unrelaxed density
// blocks and the Lagrangian of c_ss E_ss + c_os E_os (used by post/mp2.cpp and post/df_corr.cpp).
#pragma once

#include <array>
#include <vector>

#include <bite/basis.hpp>

#include "dusk/matrix.hpp"

namespace dusk {

struct RiMp2Spin {
  const Matrix* C = nullptr;                 ///< nbf x nmo
  const std::vector<double>* eps = nullptr;  ///< nmo
  int nfc = 0, nocc = 0;                     ///< frozen core, all occupied orbitals (canonical: core first)
};

struct RiMp2Options {
  double c_ss = 1, c_os = 1;  ///< weights in the density and the Lagrangian (the energies are unweighted)
  bool density = false;       ///< Poo, Pvv
  bool lagrangian = false;    ///< Li, La (needs density)
  bool single = false;        ///< B, amplitudes and Gamma in single precision; energies, integrals and densities are summed in double
  double block_mb = 512;      ///< size of one block of three-index integrals
};

struct RiMp2Result {
  double e_ss = 0, e_os = 0;          ///< same spin (alpha + beta), opposite spin
  std::array<Matrix, 2> Poo, Pvv;     ///< per spin, over the active occupied and the virtual orbitals
  std::array<Matrix, 2> Li, La;       ///< L[q][i] (q any orbital, i active), L[j][a] (j any occupied orbital, a virtual)
};

/// Bytes held at most (estimate): the half-transformed integrals of one spin, B and Gamma of all, the work of the threads.
double ri_mp2_bytes(const bite::Basis& orb, const bite::Basis& aux, const std::vector<RiMp2Spin>& spins, const RiMp2Options& opt);

/// spins: one entry = a closed shell (both spins alike), two = alpha and beta.
RiMp2Result ri_mp2(const bite::Basis& orb, const bite::Basis& aux, const std::vector<RiMp2Spin>& spins, const RiMp2Options& opt);

}  // namespace dusk
