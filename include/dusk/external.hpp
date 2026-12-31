// dusk - energies and gradients from another program, for dusk::optimize, hessian_fd, relaxed_scan, find_path, find_saddles and explore.
#pragma once
#include <string>

#include "dusk/opt.hpp"

namespace dusk {

/// Starts `command` (a command line, run as it is) and asks it for the energy and gradient of every structure; it stays running until the
/// function returned and its copies are gone, then its standard input is closed. Calls from several threads take turns.
/// Lines of text, numbers in hartree and bohr; lines of the program that begin otherwise are skipped:
///   program, once when it is ready:   dusk-forces 1 <name>
///   dusk:                             structure <natom> <charge> <multiplicity>, then natom lines  Z x y z
///   program:                          energy <E>, then natom lines  dE/dx dE/dy dE/dz   or   error <why>
/// tools/dusk_forces.py is such a program for MACE models and any ASE calculator. Throws std::runtime_error if the program does not
/// start, ends, or answers with an error. Whoever sets `command` runs programs with the rights of this process: do not take it from a file of
/// unknown origin.
EnergyGradientFunction external_forces(const std::string& command);

}  // namespace dusk
