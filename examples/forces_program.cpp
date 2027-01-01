// The program on the other side of dusk::external_forces (dusk/external.hpp), here DUSK itself: forces_program <method> <basis>
#include <cstdio>
#include <iostream>
#include <string>

#include "dusk/scf.hpp"

int main(int argc, char** argv) {
  if (argc != 3) return std::puts("error usage: forces_program <method> <basis>"), 1;
  dusk::Options o;
  o.method = argv[1], o.verbosity = 0;
  std::printf("dusk-forces 1 DUSK %s/%s\n", argv[1], argv[2]), std::fflush(stdout);
  std::string word;
  std::size_t n = 0;
  dusk::Molecule m;
  while (std::cin >> word >> n >> m.charge >> m.multiplicity && word == "structure") {
    m.atoms.resize(n);
    for (auto& a : m.atoms) std::cin >> a.Z >> a.position[0] >> a.position[1] >> a.position[2];
    try {
      dusk::SCF scf(m, dusk::load_basis(m, argv[2]), o);
      const dusk::Result r = scf.run();
      const dusk::Matrix g = scf.gradient(r);
      std::printf("energy %.17g\n", r.energy);
      for (std::size_t i = 0; i < n; ++i) std::printf("%.17g %.17g %.17g\n", g(i, 0), g(i, 1), g(i, 2));
    } catch (const std::exception& e) {
      std::printf("error %s\n", e.what());
    }
    std::fflush(stdout);
  }
}
