// Open-shell COSX (src/cosx) against pyscf sgX on its own grid (tests/ref/cosx_open_pyscf.inc and cosx_open_*_grid.txt,
// tools/gen_cosx_open_refs.py): UHF and UKS-B3LYP energies of CH3, NH2 and HI+ (iodine with its def2-SVP ECP), overlap fit
// on and off. B3LYP runs on DUSK's grid level 3, which pyscf reproduces (dusk_grid), so total energies are compared.
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "doctest.h"

#include "common.hpp"
#include "cosx/cosx.hpp"
#include "dusk/ecp.hpp"
#include "integrals/jk.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

struct OpenRef {
  const char* id;
  int charge, mult;
  std::vector<int> Z;
  std::vector<double> x;  // bohr
  double hf_exact, hf_fit, hf_nofit, b3_exact, b3_fit, b3_nofit, hf_s2, b3_s2;
};
const OpenRef kOpen[] = {
#include "ref/cosx_open_pyscf.inc"
};

struct PointSet {
  std::vector<double> xyz, w;
};

PointSet grid_of(const std::string& id) {
  std::ifstream in(std::filesystem::path(DUSK_TEST_DIR) / "ref" / ("cosx_open_" + id + "_grid.txt"));
  REQUIRE(in.good());
  PointSet g;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream s(line);
    double x, y, z, w;
    s >> x >> y >> z >> w;
    REQUIRE(!s.fail());
    g.xyz.insert(g.xyz.end(), {x, y, z});
    g.w.push_back(w);
  }
  return g;
}

// SCF::set_jk_builder callback: COSX K on the given points, exact (integral-direct) J
JKCallback cosx_hook(const bite::Basis& basis, const Options& o, const PointSet& g) {
  Options e = o;
  e.jk = JKMethod::Direct;
  auto jk = std::make_shared<CosxBuilder>(basis, g.xyz, g.w, o, 0.0, make_jk(basis, nullptr, e));
  return [jk](const Matrix* D, int nd, Matrix* J, Matrix* K) {
    std::vector<Matrix> d(D, D + nd), j, k;
    jk->build(d, &j, K ? &k : nullptr);
    for (int s = 0; s < nd; ++s) {
      J[s] = j[s];
      if (K) K[s] = k[s];
    }
  };
}

void check_open(const char* id) {
  const OpenRef* pr = nullptr;
  for (const auto& r : kOpen)
    if (std::string(id) == r.id) pr = &r;
  REQUIRE(pr);
  const OpenRef& r = *pr;
  Molecule mol;
  mol.charge = r.charge, mol.multiplicity = r.mult;
  for (std::size_t i = 0; i < r.Z.size(); ++i) mol.atoms.push_back({r.Z[i], {r.x[3 * i], r.x[3 * i + 1], r.x[3 * i + 2]}});
  const bite::Basis basis = load_basis(mol, "def2-svp");
  const PointSet g = grid_of(id);
  Options o = tight(true);
  o.convergence.energy = 1e-10;
  const bool ecp = r.Z[0] > 36, same_xc_grid = !ecp;
  auto make = [&](const Options& op) {
    auto scf = std::make_unique<SCF>(mol, basis, op);
    if (ecp) scf->set_ecp(load_ecp(mol, "def2-svp"));
    return scf;
  };
  for (const char* method : {"hf", "b3lyp"}) {
    const bool hf = std::string(method) == "hf";
    o.method = method;
    Options ox = o;
    ox.jk = JKMethod::Direct;
    const double exact = make(ox)->run().energy;
    if (hf || same_xc_grid) CHECK(std::abs(exact - (hf ? r.hf_exact : r.b3_exact)) <= 1e-8);  // same basis, geometry, grid, ECP
    for (bool fit : {true, false}) {
      o.cosx_overlap_fit = fit;
      auto scf = make(o);
      scf->set_jk_builder(cosx_hook(basis, o, g));
      const Result res = scf->run();
      double e_ref = hf ? (fit ? r.hf_fit : r.hf_nofit) : (fit ? r.b3_fit : r.b3_nofit);
      // iodine: the two XC grids differ, so B3LYP is compared as E(sgX) - E(exact K), each on its own grid
      if (!hf && !same_xc_grid) e_ref += exact - r.b3_exact;
      MESSAGE(id, " ", method, " overlap fit ", fit, ": E - pyscf ", res.energy - e_ref, " (COSX - exact ", res.energy - exact,
              "), <S^2> - pyscf ", res.s_squared - (hf ? r.hf_s2 : r.b3_s2));
      CHECK(res.converged);
      CHECK(std::abs(res.energy - e_ref) <= 1e-8);
      if (fit) CHECK(std::abs(res.s_squared - (hf ? r.hf_s2 : r.b3_s2)) <= 1e-6);
    }
  }
}

}  // namespace

TEST_CASE("cosx: UHF and UKS-B3LYP energies against pyscf sgx on its grid, CH3 and NH2 def2-SVP, overlap fit on and off") {
  check_open("ch3");
  check_open("nh2");
}

TEST_CASE("slow-cosx: UHF and UKS-B3LYP energies against pyscf sgx on its grid, HI+ with its ECP, def2-SVP") {
  check_open("hi_cation");
}
