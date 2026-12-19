// the reference values of examples/python_ctypes (ctest `python`, shared build) equal the C++ API's
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "doctest.h"

#include "common.hpp"

using namespace dusk;
using namespace testing_dusk;

TEST_CASE("pyref: tests/ref/python_water.txt holds the C++ energies (HF, PBE, HF in C-PCM water) and HF gradient of the python example") {
  std::map<std::string, std::vector<double>> ref;
  std::ifstream in(std::string(DUSK_TEST_DIR) + "/ref/python_water.txt");
  REQUIRE(in.good());
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::string key;
    if (!(ss >> key) || key[0] == '#') continue;
    for (double v; ss >> v;) ref[key].push_back(v);
  }
  const auto mol = water();
  SCF hf(mol, load_basis(mol, "def2-svp"), tight());
  const Result rh = hf.run();
  REQUIRE(rh.converged);
  const Matrix g = hf.gradient(rh);
  Options po = tight();
  po.method = "pbe";
  const Result rp = run(mol, "def2-svp", po);
  REQUIRE(rp.converged);
  Options so = tight();
  so.solvent.name = "water";
  const Result rs = run(mol, "def2-svp", so);
  REQUIRE(rs.converged);
  if (std::getenv("DUSK_PYREF_PRINT")) {
    std::printf("hf %.15g\npbe %.15g\nhf_pcm %.15g\nhf_gradient", rh.energy, rp.energy, rs.energy);
    for (std::size_t a = 0; a < 3; ++a)
      for (std::size_t k = 0; k < 3; ++k) std::printf(" %.12g", g(a, k));
    std::printf("\n");
  }
  REQUIRE(ref["hf"].size() == 1);
  REQUIRE(ref["pbe"].size() == 1);
  REQUIRE(ref["hf_pcm"].size() == 1);
  REQUIRE(ref["hf_gradient"].size() == 9);
  CHECK(std::abs(rh.energy - ref["hf"][0]) < 1e-10);
  CHECK(std::abs(rp.energy - ref["pbe"][0]) < 1e-10);
  CHECK(std::abs(rs.energy - ref["hf_pcm"][0]) < 1e-10);
  for (std::size_t a = 0; a < 3; ++a)
    for (std::size_t k = 0; k < 3; ++k) CHECK(std::abs(g(a, k) - ref["hf_gradient"][3 * a + k]) < 1e-8);
}
