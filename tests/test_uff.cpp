// The UFF force field (dusk/uff.hpp): gradients against finite differences, energies and minima against RDKit's (tests/ref/uff_rdkit.inc,
// tools/gen_uff_refs.py), metals and rough drawings against what a chemist expects.
#include "doctest.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include <bite/basis_io.hpp>

#include "dusk/uff.hpp"
#include "opt/internals.hpp"

namespace {

using dusk::Bond;
constexpr double kAngstrom = bite::bohr_per_angstrom;
constexpr double kKcal = 627.5094740631;
constexpr std::array<int, 5> kTerms = {dusk::UffBond, dusk::UffAngle, dusk::UffTorsion, dusk::UffInversion, dusk::UffVdw};

struct UffRef {
  std::string name;
  std::vector<int> Z;
  std::vector<double> start;  // angstrom
  std::string bonds;
  std::vector<double> terms;  // kcal/mol
  double total;
  int skip;
  std::vector<double> minimum;
};
const UffRef kRefs[] = {
#include "ref/uff_rdkit.inc"
};

dusk::Molecule molecule(const std::vector<int>& Z, const std::vector<double>& x) {
  dusk::Molecule m;
  for (std::size_t i = 0; i < Z.size(); ++i) m.atoms.push_back({Z[i], {x[3 * i] * kAngstrom, x[3 * i + 1] * kAngstrom, x[3 * i + 2] * kAngstrom}});
  return m;
}
std::vector<double> angstrom(const dusk::Molecule& m) {
  std::vector<double> x;
  for (const auto& a : m.atoms)
    for (double v : a.position) x.push_back(v / kAngstrom);
  return x;
}
double distance(const dusk::Molecule& m, int a, int b) {
  const auto x = angstrom(m);
  return dusk::opt::ic_value({dusk::opt::IcType::Bond, a, b}, x);
}
double degrees(const dusk::Molecule& m, int a, int b, int c) {
  return dusk::opt::ic_value({dusk::opt::IcType::Angle, a, b, c}, angstrom(m)) * 180 / 3.14159265358979323846;
}
double rmsd(const std::vector<double>& a, const std::vector<double>& b) {
  const std::vector<double> c = dusk::opt::superimpose(a, b);
  double s = 0;
  for (std::size_t k = 0; k < a.size(); ++k) s += (c[k] - a[k]) * (c[k] - a[k]);
  return std::sqrt(s / (static_cast<double>(a.size()) / 3));
}

struct Drawn {
  dusk::Molecule mol;
  std::vector<Bond> bonds;
};
/// A centre with one atom at each end of `arms`, displaced a little
Drawn complex(int centre, int ligand, const std::vector<std::array<double, 3>>& arms, double r) {
  std::vector<int> Z{centre};
  std::vector<double> x{0.02, -0.03, 0.01};
  Drawn d;
  for (std::size_t i = 0; i < arms.size(); ++i) {
    Z.push_back(ligand);
    for (int k = 0; k < 3; ++k) x.push_back(r * arms[i][static_cast<std::size_t>(k)] + 0.1 * std::sin(1.0 + 3.0 * static_cast<double>(i) + k));
    d.bonds.push_back({0, static_cast<int>(i) + 1, 1});
  }
  d.mol = molecule(Z, x);
  return d;
}
/// Fe bonded to all ten C of two rings that are too close, too wide and not parallel
Drawn ferrocene() {
  std::vector<int> Z{26};
  std::vector<double> x{0, 0, 0};
  Drawn d;
  for (int s = 0; s < 2; ++s)
    for (int k = 0; k < 5; ++k) {
      const double w = 2 * 3.14159265358979323846 * k / 5, z = (s ? -1 : 1) * (1.45 + 0.1 * std::cos(w));
      const int c = static_cast<int>(Z.size());
      Z.insert(Z.end(), {6, 1});
      x.insert(x.end(), {1.3 * std::cos(w), 1.3 * std::sin(w), z, 2.4 * std::cos(w), 2.4 * std::sin(w), z});
      d.bonds.push_back({0, c, 1}), d.bonds.push_back({c, c + 1, 1}), d.bonds.push_back({c, 1 + 10 * s + 2 * ((k + 1) % 5), 1.5});
    }
  d.mol = molecule(Z, x);
  return d;
}
const std::vector<std::array<double, 3>> kSquare = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}}, kOctahedron = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}},
                                         kTetrahedron = {{.58, .58, .58}, {.58, -.58, -.58}, {-.58, .58, -.58}, {-.58, -.58, .58}},
                                         kBipyramid = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {-.5, .866, 0}, {-.5, -.866, 0}};

/// Largest deviation of the gradient from central differences of the energy, hartree/bohr
double gradient_error(const Drawn& d, int terms) {
  const dusk::EnergyGradientFunction f = dusk::uff(d.mol, d.bonds, terms);
  const dusk::Matrix g = f(d.mol).gradient;
  double worst = 0;
  for (std::size_t i = 0; i < d.mol.atoms.size(); ++i)
    for (std::size_t k = 0; k < 3; ++k) {
      double e = 0;
      for (const auto& [step, w] : {std::pair{-2, 1.0}, {-1, -8.0}, {1, 8.0}, {2, -1.0}}) {
        dusk::Molecule p = d.mol;
        p.atoms[i].position[k] += 1e-3 * step;
        e += w * f(p).energy;
      }
      worst = std::max(worst, std::abs(e / 12e-3 - g(i, k)));
    }
  return worst;
}

}  // namespace

TEST_CASE("uff: every term has the gradient of its energy") {
  std::vector<std::pair<std::string, Drawn>> all;
  for (const UffRef& r : kRefs) all.push_back({r.name, {molecule(r.Z, r.start), dusk::parse_bonds(r.bonds)}});
  all.push_back({"ferrocene", ferrocene()});
  all.push_back({"SF6", complex(16, 9, kOctahedron, 1.6)});
  all.push_back({"PF5", complex(15, 9, kBipyramid, 1.6)});
  all.push_back({"[PtCl4]2-", complex(78, 17, kSquare, 2.3)});
  for (const auto& [name, d] : all) {
    CAPTURE(name);
    for (int t : kTerms) CHECK(gradient_error(d, t) < 1e-9);
    CHECK(gradient_error(d, dusk::UffAll) < 1e-9);
  }
}

TEST_CASE("uff: the terms of the energy are RDKit's") {
  for (const UffRef& r : kRefs) {
    CAPTURE(r.name);
    const dusk::Molecule m = molecule(r.Z, r.start);
    const std::vector<Bond> bonds = dusk::parse_bonds(r.bonds);
    double sum = 0;
    for (std::size_t t = 0; t < kTerms.size(); ++t) {
      const double e = dusk::uff(m, bonds, kTerms[t])(m).energy * kKcal;
      sum += e;
      if (!(r.skip & kTerms[t])) CHECK(std::abs(e - r.terms[t]) < 1e-5);
    }
    const double e = dusk::uff(m, bonds)(m).energy * kKcal;
    CHECK(std::abs(e - sum) < 1e-9);
    if (!r.skip) CHECK(std::abs(e - r.total) < 1e-5);
  }
}

TEST_CASE("uff: optimize_uff reaches RDKit's minimum") {
  dusk::OptOptions tight = dusk::uff_options();
  tight.convergence = dusk::OptConvergence::tight();
  for (const UffRef& r : kRefs) {
    if (r.minimum.empty()) continue;
    CAPTURE(r.name);
    const dusk::Molecule m = molecule(r.Z, r.start);
    const std::vector<Bond> bonds = dusk::parse_bonds(r.bonds);
    const dusk::EnergyGradientFunction f = dusk::uff(m, bonds);
    const dusk::OptResult q = dusk::optimize_uff(m, bonds), t = dusk::optimize_uff(m, bonds, tight);
    CHECK(q.converged);
    CHECK(t.converged);
    const double low = f(molecule(r.Z, r.minimum)).energy * kKcal;
    CHECK(q.energy * kKcal < low + 0.2);
    CHECK(std::abs(t.energy * kKcal - low) < 2e-3);
    CHECK(rmsd(r.minimum, angstrom(t.molecule)) < 0.02);
    CHECK(q.evaluations == static_cast<int>(q.trajectory.size()));
    CHECK(q.trajectory.back().step == q.evaluations - 1);
  }
}

TEST_CASE("uff: a flat, a linear and a collapsed drawing of a tetrahedral atom") {
  const std::vector<int> Z{6, 1, 1, 1, 1};
  const std::vector<Bond> bonds = dusk::parse_bonds("1-2, 1-3, 1-4, 1-5");
  for (const std::vector<double>& x : {std::vector<double>{0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0}, {0, 0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4, 0, 0}, std::vector<double>(15, 0.0)}) {
    const dusk::OptResult r = dusk::optimize_uff(molecule(Z, x), bonds);
    REQUIRE(r.converged);
    CHECK(r.energy * kKcal < 1e-2);
    CHECK(degrees(r.molecule, 1, 0, 2) == doctest::Approx(109.47).epsilon(0.01));
    CHECK(distance(r.molecule, 0, 4) == doctest::Approx(1.109).epsilon(0.005));
  }
  for (const UffRef& r : kRefs) {  // nearly every atom within bonding distance of every other
    if (r.name != "tetramethylsilane") continue;
    std::vector<double> x = r.start;
    for (double& v : x) v *= 0.3;
    const dusk::OptResult q = dusk::optimize_uff(molecule(r.Z, x), dusk::parse_bonds(r.bonds));
    CHECK(q.converged);
    CHECK(q.energy * kKcal < -2.8);
  }
}

TEST_CASE("uff: metals and hypervalent centres keep the shape they are drawn in") {
  auto widest = [](const Drawn& d) {
    const dusk::OptResult r = dusk::optimize_uff(d.mol, d.bonds);
    CHECK(r.converged);
    std::vector<double> a;
    for (std::size_t p = 1; p < d.mol.atoms.size(); ++p)
      for (std::size_t q = 1; q < p; ++q) a.push_back(degrees(r.molecule, static_cast<int>(p), 0, static_cast<int>(q)));
    std::sort(a.rbegin(), a.rend());
    return a;
  };
  const std::vector<double> square = widest(complex(78, 17, kSquare, 2.3)), tetrahedral = widest(complex(27, 17, kTetrahedron, 2.3)), octahedral = widest(complex(16, 9, kOctahedron, 1.6)),
                            bipyramid = widest(complex(15, 9, kBipyramid, 1.6)), linear = widest(complex(29, 17, {{1, 0, 0}, {-1, 0, 0}}, 2.1));
  CHECK(square[1] > 178);
  CHECK(square[2] < 92);
  CHECK(tetrahedral[0] < 111);
  CHECK(octahedral[2] > 177);
  CHECK(octahedral[3] < 92);
  CHECK(bipyramid[0] > 178);
  CHECK(std::abs(bipyramid[1] - 120) < 2);
  CHECK(linear[0] > 178);

  const Drawn d = ferrocene();
  const dusk::OptResult r = dusk::optimize_uff(d.mol, d.bonds);
  REQUIRE(r.converged);
  for (int c = 1; c < 21; c += 2) CHECK(distance(r.molecule, 0, c) == doctest::Approx(2.05).epsilon(0.01));  // 2.06 angstrom in the gas phase
  CHECK(distance(r.molecule, 1, 3) == doctest::Approx(1.38).epsilon(0.01));
  CHECK(degrees(r.molecule, 1, 3, 5) == doctest::Approx(108).epsilon(0.01));
}

TEST_CASE("uff: atom types") {
  auto types = [](const char* name) {
    for (const UffRef& r : kRefs)
      if (r.name == name) {
        std::string s;
        for (const std::string& t : dusk::uff_types(molecule(r.Z, r.start), dusk::parse_bonds(r.bonds)))
          if (t != "H_") s += (s.empty() ? "" : " ") + t;
        return s;
      }
    return std::string("no such molecule");
  };
  CHECK(types("formamide") == "N_R C_R O_R");
  CHECK(types("dimethyl sulfone") == "C_3 S_3+6 O_2 O_2 C_3");
  CHECK(types("trimethyl phosphate") == "C_3 O_3 P_3+5 O_2 O_3 C_3 O_3 C_3");
  CHECK(types("propyne") == "C_3 C_1 C_1");
  CHECK(types("allene") == "C_2 C_1 C_2");
  CHECK(types("thioanisole") == "C_3 S_3+2 C_R C_R C_R C_R C_R C_R");
  CHECK(types("trimethylborane") == "C_3 B_2 C_3 C_3");
  CHECK(dusk::uff_types(ferrocene().mol, ferrocene().bonds)[0] == "Fe6+2");
  CHECK(dusk::uff_types(molecule({1}, {0, 0, 0}), {})[0] == "H_");
  for (int Z = 1; Z <= 103; ++Z) {  // every element has a type, of its own symbol
    const std::string s(bite::element_symbol(Z)), t = dusk::uff_types(molecule({Z}, {0, 0, 0}), {})[0];
    CHECK(t.rfind(s, 0) == 0);
    CHECK((t.size() == s.size() || std::string("_123456").find(t[s.size()]) != std::string::npos));
  }
}

TEST_CASE("uff: bonds from the distances, and what is refused") {
  for (const UffRef& r : kRefs) {  // the bonds of every minimum are found; the orders too where they are not a matter of notation
    if (r.minimum.empty()) continue;
    CAPTURE(r.name);
    const std::vector<Bond> given = dusk::parse_bonds(r.bonds), found = dusk::guess_bonds(molecule(r.Z, r.minimum));
    CHECK(found.size() == given.size());
    for (const Bond& b : given) {
      const auto f = std::find_if(found.begin(), found.end(), [&](const Bond& c) { return std::min(b.a, b.b) == c.a && std::max(b.a, b.b) == c.b; });
      REQUIRE(f != found.end());
      if (r.name != "formamide" && r.name != "nitrobenzene" && r.name != "caffeine") CHECK(f->order == b.order);
    }
  }
  const std::vector<Bond> b = dusk::parse_bonds("1-2:1, 2-3:1.5; 3-4");
  REQUIRE(b.size() == 3);
  CHECK(b[1].a == 1);
  CHECK(b[1].b == 2);
  CHECK(b[1].order == 1.5);
  CHECK(b[2].order == 1);
  for (const char* bad : {"1", "1-", "0-1", "1-2:", "1-2:0", "1-2:x", "1-2:1:1", "1:2", "a-b", "1-2-3"}) {
    CAPTURE(std::string(bad));
    CHECK_THROWS_AS(dusk::parse_bonds(bad), std::invalid_argument);
  }
  const dusk::Molecule h2 = molecule({1, 1}, {0, 0, 0, 0, 0, 0.7});
  CHECK_THROWS_WITH_AS(dusk::uff(h2, {{0, 2, 1}}), "UFF: bond 1-3 needs two different atoms from 1 to 2", std::invalid_argument);
  CHECK_THROWS_WITH_AS(dusk::uff(h2, {{0, 1, 1}, {1, 0, 1}}), "UFF: bond 2-1 is given twice", std::invalid_argument);
  CHECK_THROWS_WITH_AS(dusk::uff(molecule({1, 104}, {0, 0, 0, 0, 0, 2}), {{0, 1, 1}}), "UFF: no parameters for atom 2 (Z = 104)", std::invalid_argument);
  CHECK_THROWS_AS(dusk::uff(h2, {{0, 1, 1}})(molecule({1, 9}, {0, 0, 0, 0, 0, 0.9})), std::invalid_argument);
}
