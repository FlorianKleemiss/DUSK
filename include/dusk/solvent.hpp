// dusk - implicit solvent: polarisable continuum models (C-PCM, IEF-PCM, COSMO) as in pyscf's solvent.PCM. docs/pcm.md.
//
// The usual route is Options::solvent (dusk/options.hpp): SCF::run then adds the reaction field itself and reports it
// as Result::components["solvent"]. pcm() below makes the same term as a Perturbation for callers that manage terms
// themselves (strength, scans); do not use both at once.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "dusk/options.hpp"
#include "dusk/perturbation.hpp"

namespace dusk {

struct Molecule;
class SCF;

/// Static dielectric constant of a named solvent (pyscf's / Minnesota solvent table). The name is matched ignoring
/// case, spaces, '-' and ','; a few abbreviations are known (dmso, dmf, thf, dcm, mecn, meoh, etoh). Throws
/// std::invalid_argument for an unknown name (the message lists the known ones).
double solvent_epsilon(const std::string& name);
/// Canonical names of the solvents solvent_epsilon knows, alphabetical.
std::vector<std::string> solvent_names();
/// The dielectric constant `s` stands for: s.eps if set, else the table value of s.name. Throws for an inactive
/// Solvent, an unknown name, eps <= 1 or NaN.
double solvent_eps(const Solvent& s);

/// The discretised cavity surface (bohr): kept Lebedev points of every atomic sphere, the sphere (atom) each belongs to,
/// its outward unit normal and its area w_i R_i^2 F_i (F_i the switching function). Points with weight times switching
/// function <= 1e-16 are dropped, as in pyscf.
struct PCMSurface {
  std::vector<std::array<double, 3>> points, normals;
  std::vector<int> atom;
  std::vector<double> area;
};
PCMSurface pcm_surface(const Molecule& mol, const Solvent& s);

/// The reaction-field energy of `s` as a perturbation of `scf` (molecule, basis, thread count): E_p = 1/2 q.V with V the
/// potential of the nuclei (effective charges after SCF::set_ecp) and electrons on the surface and q the surface charges.
/// Quadratic in D: has response() (second-order SCF, stability, response properties) and nuclear_gradient().
std::shared_ptr<Perturbation> pcm(const SCF& scf, const Solvent& s);

}  // namespace dusk
