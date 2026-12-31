// Energies and gradients from another program (dusk/external.hpp); examples/forces_program.cpp is that program
#ifdef DUSK_FORCES_EXE
#include <doctest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "dusk/external.hpp"
#include "dusk/path.hpp"
#include "dusk/scf.hpp"

using namespace dusk;

namespace {
const std::string kProgram = std::string("\"") + DUSK_FORCES_EXE + "\" ";
Molecule ammonia(double up) {
  Molecule m;
  m.atoms = {{7, {0, 0, up}}, {1, {1.77, 0, 0}}, {1, {-0.885, 1.533, 0}}, {1, {-0.885, -1.533, 0}}};
  return m;
}
EnergyGradient here(const Molecule& m) {
  Options o;
  SCF scf(m, load_basis(m, "sto-3g"), o);
  const Result r = scf.run();
  return {r.energy, scf.gradient(r), r.iterations};
}
}  // namespace

TEST_CASE("external: the other program's energy and gradient, from several threads") {
  const EnergyGradientFunction f = external_forces(kProgram + "hf sto-3g");
  std::vector<EnergyGradient> got(4);
  std::vector<std::thread> crew;
  for (int k = 0; k < 4; ++k) crew.emplace_back([&, k] { got[(std::size_t)k] = f(ammonia(0.5 + 0.1 * k)); });
  for (std::thread& t : crew) t.join();
  for (int k = 0; k < 4; ++k) {
    const EnergyGradient e = here(ammonia(0.5 + 0.1 * k));
    CHECK(std::abs(got[(std::size_t)k].energy - e.energy) < 1e-10);
    for (std::size_t i = 0; i < 12; ++i) CHECK(std::abs(got[(std::size_t)k].gradient.a[i] - e.gradient.a[i]) < 1e-8);
  }
}

TEST_CASE("external: a program that does not start, stops or refuses is an error with its reason") {
  CHECK_THROWS_AS(external_forces("no-such-program-of-dusk"), std::runtime_error);
  CHECK_THROWS_WITH_AS(external_forces(kProgram), doctest::Contains("usage"), std::runtime_error);
  const EnergyGradientFunction f = external_forces(kProgram + "hf sto-3g");
  Molecule odd = ammonia(0.5);
  odd.multiplicity = 2;  // ten electrons
  CHECK_THROWS_AS(f(odd), std::runtime_error);
  CHECK(std::abs(f(ammonia(0.5)).energy - here(ammonia(0.5)).energy) < 1e-10);  // still there
}

TEST_CASE("external: a search with the other program's forces ends at the transition state of the method asked for") {
  Options o;
  o.method = "hf";
  const SCFFactory make = [&](const Molecule& m) { return SCF(m, load_basis(m, "def2-svp"), o); };
  PathOptions po;
  po.images = 7;
  const PathResult own = find_path_scf(ammonia(0.6), ammonia(-0.6), make, po);
  int steps = 0;
  const EnergyGradientFunction f = external_forces(kProgram + "hf sto-3g");
  po.search = [&](const Molecule& m) { return ++steps, f(m); };
  const PathResult r = find_path_scf(ammonia(0.6), ammonia(-0.6), make, po);
  REQUIRE(own.connected);
  REQUIRE(r.connected);
  CHECK(steps > 10);
  CHECK(r.minima[0].refined);
  CHECK(std::abs(r.barrier - own.barrier) < 2e-5);
}
#endif
