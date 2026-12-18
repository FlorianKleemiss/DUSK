/* Water RHF/STO-3G through the C interface of an installed (shared or static) DUSK; same reference as main.cpp.
 * The basis directory comes from the DUSK_BASIS_DIR environment variable (set by run.cmake). */
#include <math.h>
#include <stdio.h>

#include "dusk/dusk.h"

int main(void) {
  const double a = 1.8897261246; /* angstrom -> bohr */
  const int Z[3] = {8, 1, 1};
  const double xyz[9] = {0, 0, 0.117790 * a, 0, 0.755453 * a, -0.471161 * a, 0, -0.755453 * a, -0.471161 * a};
  dusk_scf* scf = dusk_create(3, Z, xyz, 0, 1, "sto-3g", NULL);
  if (!scf) {
    fprintf(stderr, "create failed: %s\n", dusk_last_error());
    return 1;
  }
  dusk_options opt;
  dusk_options_default(&opt);
  opt.verbosity = 0;
  opt.conv_energy = 1e-10, opt.conv_commutator = 1e-9, opt.conv_gradient = 1e-9;
  opt.conv_density_rms = 1e-10, opt.conv_density_max = 1e-9;
  opt.integral_threshold = 1e-14;
  opt.nl_grid_level = 0, opt.grid_radial_points = 0, opt.hessian_df = 0; /* the appended fields exist in the installed header */
  dusk_result r;
  r.struct_size = sizeof r;
  int ok = dusk_set_options(scf, &opt) >= 0 && dusk_set_hessian_aux_basis(scf, "auto") >= 0 && dusk_run(scf, &r) >= 0;
  if (!ok) fprintf(stderr, "failed: %s\n", dusk_last_error());
  const double ref = -74.963146800103;
  ok = ok && r.converged && fabs(r.energy - ref) < 1e-7;
  printf("install_check (C API): E(water RHF/STO-3G) = %.10f  reference %.10f  %s\n", r.energy, ref, ok ? "OK" : "FAILED");
  dusk_destroy(scf);
  return ok ? 0 : 1;
}
