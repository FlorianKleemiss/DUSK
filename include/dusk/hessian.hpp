// dusk - Hessian by central differences of analytic gradients, harmonic frequencies, RRHO thermochemistry.
//
//   dusk::Options o;
//   o.convergence = dusk::Convergence::tight();             // the Hessian is as exact as the gradients are
//   o.convergence.commutator = 1e-9;                        // (docs/hessian.md: the step study)
//   dusk::HessianResult h = dusk::hessian_fd(mol, "def2-svp", o);
//   dusk::Frequencies f = dusk::frequencies(h.molecule, h.hessian);
//   dusk::Thermo t = dusk::thermo(h.molecule, f, h.energy, 298.15, 101325.0, 2);   // sigma = 2 (C2v)
//   f.frequencies;   // cm^-1, ascending, imaginary ones negative
//   t.zpe; t.h; t.g; // hartree
//
// The Hessian: 6N displaced gradients (+-step on every Cartesian coordinate), symmetrised. With the SCF overloads one SCF
// object per geometry (as dusk/opt.hpp), each run() started from the reference geometry's orbitals (Loewdin-
// orthonormalised in the new overlap metric), the displacements run one after the other (each SCF uses
// Options::threads). Frequencies and thermochemistry follow pyscf.hessian.thermo (isotope-averaged masses, translations
// and rotations projected out of the mass-weighted Hessian, rigid rotor - harmonic oscillator, ideal gas).
// docs/hessian.md describes the method, the step size and the tests.
#pragma once

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "dusk/input.hpp"
#include "dusk/opt.hpp"
#include "dusk/scf.hpp"

namespace dusk {

struct HessianOptions {
  /// Central-difference step of every Cartesian coordinate, bohr, > 0. The truncation error falls as step^2, the
  /// error from the SCF's residual gradient noise rises as 1/step: docs/hessian.md has the step study (water and
  /// ammonia, def2-SVP: 1e-3 is the best step with Convergence::tight(), about 4e-6 hartree/bohr^2 from the analytic
  /// Hessian, and 4e-7 with a commutator converged to 1e-9; 5e-3 has a truncation error of 1e-5, CO2 1e-4).
  double step = 1e-3;
  bool grid_response = true;  ///< SCF overloads: SCF::gradient(r, grid_response)
  int verbosity = 0;          ///< 1: one line per displacement on stdout
  /// Called after every evaluation: (done, total), total = 6N + 1 (the reference first)
  std::function<void(int, int)> on_evaluation;
};

struct HessianResult {
  Molecule molecule;           ///< the reference geometry (bohr)
  double energy = 0;           ///< at `molecule`
  Matrix gradient;             ///< natom x 3 at `molecule`, hartree/bohr
  Matrix hessian;              ///< 3N x 3N, hartree/bohr^2, index 3 * atom + xyz, symmetrised
  /// Largest |H_ij - H_ji| / 2 of the differences before symmetrisation: a lower bound of their numerical error
  double asymmetry = 0;
  int evaluations = 0;         ///< 6N + 1
  std::optional<Result> scf;   ///< SCF overloads: the SCF result at `molecule`
};

/// The Hessian of f by central differences of its gradient at `m` (f at m first, then m -+ step on every coordinate).
/// f must be deterministic and its gradient consistent with its energy (as for dusk::optimize). Throws
/// std::invalid_argument for no atoms, step <= 0 or not finite, and for an energy that is not finite or a gradient that
/// is not natom x 3 and finite; exceptions of f propagate unchanged.
HessianResult hessian_fd(const Molecule& m, const EnergyGradientFunction& f, const HessianOptions& ho = {});
/// The SCF energy: make(m) for the reference and for every displaced geometry, each displaced run() started from the
/// reference orbitals, then SCF::gradient(r, ho.grid_response). Every case SCF::gradient refuses (ROHF, X2C, COSX, a J/K
/// callback, an unconverged SCF, ...) throws from the reference geometry, before any displacement. `add`, if given, is
/// added to the energy and gradient (a dispersion correction); HessianResult::scf->energy does not include it.
HessianResult hessian_fd_scf(const Molecule& m, const SCFFactory& make, const HessianOptions& ho = {},
                             const EnergyGradientFunction& add = {});
/// hessian_fd_scf with SCF(mol, load_basis(mol, basis), o) and load_ecp(mol, basis) (empty for an all-electron basis).
/// o is used as given: with the default Convergence (normal) the water HF/def2-SVP Hessian is ~2e-4 hartree/bohr^2
/// (0.8 cm^-1) off pyscf's analytic one, with tight() and commutator 1e-9 3e-7 (dusk_cli task=freq tightens itself).
HessianResult hessian_fd(const Molecule& m, const std::string& basis, const Options& o, const HessianOptions& ho = {});
/// hessian_fd_scf with make_scf(in) at every geometry (in.positions replaced); in.start, if set, starts the reference
/// run. Model terms are refused (std::invalid_argument), as by optimize(Input).
HessianResult hessian_fd(const Input& in, const HessianOptions& ho = {});

/// Standard atomic weight of element Z (1 .. 118), amu: the isotope average of pyscf's data.elements.MASSES (IUPAC
/// conventional values). Throws std::invalid_argument outside 1 .. 118.
double atomic_mass(int Z);

struct Frequencies {
  std::vector<double> frequencies;     ///< cm^-1, ascending, nvib = 3N - n_external; imaginary ones negative
  std::vector<double> force_constants; ///< eigenvalues of the projected mass-weighted Hessian, hartree/(bohr^2 amu)
  /// 3N x nvib: column k is mode k as a Cartesian displacement (mass-weighted eigenvector / sqrt(mass)), normalised to 1
  Matrix modes;
  std::vector<double> reduced_masses;  ///< amu (pyscf's: 1 / |mass-weighted eigenvector / sqrt(mass)|^2)
  std::vector<double> masses;          ///< the masses used, amu
  int n_external = 6;                  ///< 6, 5 for a linear molecule, 3 for an atom
  bool linear = false;
  int imaginary = 0;                   ///< modes with a negative force constant
};

/// Harmonic analysis: the Hessian (3N x 3N, hartree/bohr^2, symmetrised here as well) mass-weighted, overall translations
/// and rotations (about the principal axes; two for a linear molecule, none for an atom) projected out, diagonalised.
/// A linear molecule (an atom): a principal moment of inertia (all three) below 1.8e-5 amu bohr^2, i.e. a rotational
/// constant above 1e8 GHz, pyscf's criterion. masses: amu, one per atom; empty = atomic_mass(Z). Valid at a stationary
/// point (elsewhere the projection removes the rotations' gradient terms only approximately). Throws
/// std::invalid_argument for a Hessian that is not 3N x 3N or not finite, or masses of the wrong count or <= 0.
Frequencies frequencies(const Molecule& m, const Matrix& hessian, const std::vector<double>& masses = {});

struct Thermo {
  double temperature = 0, pressure = 0;  ///< K, Pa
  int symmetry_number = 1;
  /// GHz, in the order of ascending principal moments (A >= B >= C); 0 in place of a vanishing moment (linear: 0, B, B)
  std::array<double, 3> rotational_constants{};
  double energy = 0;                  ///< the electronic energy E0, hartree
  double zpe = 0;                     ///< zero-point energy, hartree (included in e_vib)
  double e_trans = 0, e_rot = 0, e_vib = 0;  ///< thermal energies, hartree
  double s_elec = 0, s_trans = 0, s_rot = 0, s_vib = 0;  ///< entropies, hartree/K
  double cv = 0;                      ///< heat capacity at constant volume, hartree/K
  double u = 0;                       ///< E0 + e_trans + e_rot + e_vib
  double h = 0;                       ///< u + k_B T
  double s = 0;                       ///< total entropy, hartree/K
  double g = 0;                       ///< h - T s
};

/// Rigid rotor - harmonic oscillator, ideal gas at temperature T (K, > 0) and pressure p (Pa, > 0), as
/// pyscf.hessian.thermo.thermo: translations (Sackur-Tetrode), rotations (classical rotor, rotational symmetry number
/// sigma >= 1 to be given, e.g. 2 for water, 3 for ammonia, 12 for methane), vibrations (the real frequencies of f;
/// imaginary ones are left out), electronic entropy R ln(2S + 1) of m.multiplicity. CODATA 2018 constants. Throws
/// std::invalid_argument for T, p or sigma out of range or f of another molecule.
Thermo thermo(const Molecule& m, const Frequencies& f, double energy, double T = 298.15, double p = 101325.0,
              int symmetry_number = 1);

}  // namespace dusk
