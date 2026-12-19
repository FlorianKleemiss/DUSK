// Internal: what hessian_analytic (src/hessian/analytic.cpp) needs of an SCF object after its run().
#pragma once

#include <vector>

#include <bite/ecp.hpp>

#include "dusk/scf.hpp"
#include "scf/fock.hpp"

namespace dusk {

struct AnalyticHessianContext {
  const Molecule& mol;
  const bite::Basis& basis;
  const Options& opt;
  const std::vector<bite::EcpCenter>& ecp;
  FockModel& model;
  std::vector<Term> terms;  ///< the user's terms with a non-zero strength (Perturbation::nuclear_hessian)
};

/// The checks of SCF::gradient (messages start with "hessian_analytic: "), then: std::invalid_argument for
/// Options::solvent with a non-zero strength.
AnalyticHessianContext analytic_hessian_context(SCF& scf, const Result& r);

}  // namespace dusk
