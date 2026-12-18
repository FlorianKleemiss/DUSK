# Hessian, harmonic frequencies, thermochemistry

The nuclear Hessian by central differences of DUSK's analytic gradients (`SCF::gradient`, or any other energy-and-
gradient function), harmonic vibrational frequencies of the mass-weighted Hessian with overall translations and rotations
projected out, and rigid rotor - harmonic oscillator (RRHO) thermochemistry of the ideal gas. Frequencies and
thermochemistry follow `pyscf.hessian.thermo` (same masses, projection and formulas), so the numbers are comparable.

## API

`include/dusk/hessian.hpp` (signatures; the header has the full comments):

```cpp
struct HessianOptions {
  double step = 5e-3;          ///< central-difference step of every Cartesian coordinate, bohr
  bool grid_response = true;   ///< SCF overloads: SCF::gradient(r, grid_response)
  int verbosity = 0;           ///< 1: one line per displacement on stdout
  std::function<void(int, int)> on_evaluation;  ///< (done, total), total = 6N + 1
};
struct HessianResult {
  Molecule molecule; double energy; Matrix gradient;  ///< the reference geometry, its energy and gradient
  Matrix hessian;              ///< 3N x 3N, hartree/bohr^2, index 3 * atom + xyz, symmetrised
  double asymmetry;            ///< largest |H_ij - H_ji| / 2 before symmetrisation
  int evaluations;             ///< 6N + 1
  std::optional<Result> scf;   ///< SCF overloads: the SCF at the reference geometry
};
HessianResult hessian_fd(const Molecule& m, const EnergyGradientFunction& f, const HessianOptions& ho = {});
HessianResult hessian_fd_scf(const Molecule& m, const SCFFactory& make, const HessianOptions& ho = {},
                             const EnergyGradientFunction& add = {});
HessianResult hessian_fd(const Molecule& m, const std::string& basis, const Options& o, const HessianOptions& ho = {});
HessianResult hessian_fd(const Input& in, const HessianOptions& ho = {});

double atomic_mass(int Z);     ///< standard atomic weight (isotope average), amu, Z = 1 .. 118

struct Frequencies {
  std::vector<double> frequencies;      ///< cm^-1, ascending, 3N - n_external; imaginary ones negative
  std::vector<double> force_constants;  ///< hartree/(bohr^2 amu)
  Matrix modes;                         ///< 3N x nvib, Cartesian displacements, columns normalised
  std::vector<double> reduced_masses, masses;  ///< amu
  int n_external; bool linear; int imaginary;
};
Frequencies frequencies(const Molecule& m, const Matrix& hessian, const std::vector<double>& masses = {});

struct Thermo {
  double temperature, pressure; int symmetry_number;
  std::array<double, 3> rotational_constants;   ///< GHz
  double energy, zpe, e_trans, e_rot, e_vib;     ///< hartree (e_vib includes the ZPE)
  double s_elec, s_trans, s_rot, s_vib, cv;      ///< hartree/K
  double u, h, s, g;                             ///< E0 + thermal energy, + k_B T, entropy, h - T s
};
Thermo thermo(const Molecule& m, const Frequencies& f, double energy, double T = 298.15, double p = 101325.0,
              int symmetry_number = 1);
```

The brief's `hessian_fd(const Input&, const Options&, double step)` became `hessian_fd(const Input&, const HessianOptions&)`
(the Options are part of the Input, the step is HessianOptions::step), the shape of `optimize(const Input&, const OptOptions&)`.
