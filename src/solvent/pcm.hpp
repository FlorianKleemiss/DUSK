// Internal: the PCM term of Options::solvent, made by SCF::run (dusk/solvent.hpp has the public side).
#pragma once

#include <memory>

#include <bite/basis.hpp>

#include "dusk/scf.hpp"
#include "dusk/solvent.hpp"

namespace dusk {

/// Molecule, basis and options must outlive the term (the members of the SCF that holds it); the thread count and the
/// effective nuclear charges are read at each call.
std::shared_ptr<Perturbation> make_pcm(const Molecule& mol, const bite::Basis& basis, const Options& opt, const Solvent& s);

}  // namespace dusk
