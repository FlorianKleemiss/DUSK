// Point-group symmetry (docs/symmetry.md): operations, rotation blocks, the action on basis sets.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include <bite/bite.hpp>
#include <bite/ecp.hpp>

#include "common.hpp"
#include "core/linalg.hpp"
#include "core/symmetry.hpp"
#include "dusk/ecp.hpp"
#include "x2c/x2c.hpp"

using namespace dusk;
using testing_dusk::make_mol;

namespace {

using Atoms = std::vector<std::pair<int, std::array<double, 3>>>;
using Mat3 = std::array<double, 9>;

Mat3 mul(const Mat3& A, const Mat3& B) {
  Mat3 C{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) C[3 * i + j] += A[3 * i + k] * B[3 * k + j];
  return C;
}
Mat3 random_orthogonal(std::mt19937& gen, bool improper) {
  std::normal_distribution<double> nd;
  double w = nd(gen), x = nd(gen), y = nd(gen), z = nd(gen);
  const double n = std::sqrt(w * w + x * x + y * y + z * z), s = improper ? -1 : 1;
  w /= n, x /= n, y /= n, z /= n;
  Mat3 R{1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
         2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
         2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)};
  for (double& v : R) v *= s;
  return R;
}
/// random rotation and translation
Molecule tilted(Molecule m, unsigned seed) {
  std::mt19937 gen(seed);
  const Mat3 R = random_orthogonal(gen, false);
  std::uniform_real_distribution<double> u(-2, 2);
  const std::array<double, 3> t{u(gen), u(gen), u(gen)};
  for (auto& a : m.atoms) {
    const auto p = a.position;
    for (int i = 0; i < 3; ++i) a.position[i] = R[3 * i] * p[0] + R[3 * i + 1] * p[1] + R[3 * i + 2] * p[2] + t[i];
  }
  return m;
}
Molecule rounded(Molecule m) {  // 4 decimals in angstrom
  for (auto& a : m.atoms)
    for (double& x : a.position) x = std::round(x / bite::bohr_per_angstrom * 1e4) / 1e4 * bite::bohr_per_angstrom;
  return m;
}

const double pi = std::acos(-1.0);
std::array<double, 3> cyl(double rho, double deg, double z) {
  return {rho * std::cos(deg * pi / 180), rho * std::sin(deg * pi / 180), z};
}
Molecule nh3() {
  return make_mol({{7, {0, 0, 0.1}}, {1, cyl(0.94, 0, -0.28)}, {1, cyl(0.94, 120, -0.28)}, {1, cyl(0.94, 240, -0.28)}});
}
Molecule ch4() {
  const double a = 0.629;
  return make_mol({{6, {0, 0, 0}}, {1, {a, a, a}}, {1, {a, -a, -a}}, {1, {-a, a, -a}}, {1, {-a, -a, a}}});
}
Molecule benzene() {
  Atoms at;
  for (int k = 0; k < 6; ++k) at.push_back({6, cyl(1.39, 60 * k, 0)}), at.push_back({1, cyl(2.47, 60 * k, 0)});
  return make_mol(at);
}
Molecule ethane() {
  Atoms at{{6, {0, 0, 0.765}}, {6, {0, 0, -0.765}}};
  for (int k = 0; k < 3; ++k)
    at.push_back({1, cyl(1.02, 120 * k, 1.16)}), at.push_back({1, cyl(1.02, 120 * k + 60, -1.16)});
  return make_mol(at);
}
Molecule octahedron() {
  const double d = 1.56;
  return make_mol({{16, {0, 0, 0}}, {9, {d, 0, 0}}, {9, {-d, 0, 0}}, {9, {0, d, 0}},
                   {9, {0, -d, 0}}, {9, {0, 0, d}}, {9, {0, 0, -d}}});
}
Molecule ch3i() {
  return make_mol({{6, {0, 0, 0}}, {53, {0, 0, 2.14}}, {1, cyl(1.03, 0, -0.36)},
                   {1, cyl(1.03, 120, -0.36)}, {1, cyl(1.03, 240, -0.36)}});
}

struct Residuals {
  double closure = 0, orthogonality = 0;
};
Residuals residuals(const std::vector<SymmetryOperation>& ops) {
  Residuals r;
  for (const auto& g : ops) {
    const Mat3 Wt{g.W[0], g.W[3], g.W[6], g.W[1], g.W[4], g.W[7], g.W[2], g.W[5], g.W[8]}, P = mul(Wt, g.W);
    for (int i = 0; i < 9; ++i) r.orthogonality = std::max(r.orthogonality, std::abs(P[i] - (i % 4 == 0)));
    for (const auto& a : ops) {
      const Mat3 ga = mul(g.W, a.W);
      double best = 1e300;
      for (const auto& k : ops) {
        double d = 0;
        for (int i = 0; i < 9; ++i) d = std::max(d, std::abs(ga[i] - k.W[i]));
        best = std::min(best, d);
      }
      r.closure = std::max(r.closure, best);
    }
  }
  return r;
}

/// detected and symmetrised: the molecule is moved, the group returned
SymmetryGroup exact_group(Molecule& m) {
  auto ops = detect_symmetry(m);
  symmetrise(m, ops);
  return SymmetryGroup(ops, m);
}

/// max |T(g)^T X T(g) - X| over the group
double invariance(const BasisSymmetry& sym, std::size_t h, const Matrix& X) {
  double e = 0;
  for (std::size_t g = 0; g < h; ++g) {
    const Matrix T = sym.matrix(static_cast<int>(g));
    Matrix d = la::gemm(T, true, la::gemm(X, false, T, false), false);
    la::axpy(d, -1.0, X);
    e = std::max(e, la::maxabs(d));
  }
  return e;
}
Matrix square(std::size_t n, std::vector<double> a) {
  Matrix M(n, n);
  M.a = std::move(a);
  return M;
}

Molecule ch3br() {
  Molecule m = ch3i();
  for (auto& a : m.atoms)
    if (a.Z == 53) a.Z = 35;
  return m;
}
}  // namespace

TEST_CASE("symmetry: rotation blocks are an orthogonal representation") {
  std::mt19937 gen(1);
  double orth = 0, rep = 0, p = 0;
  for (int trial = 0; trial < 4; ++trial) {
    const Mat3 A = random_orthogonal(gen, trial & 1), B = random_orthogonal(gen, trial & 2);
    for (int l = 0; l <= 10; ++l) {
      const std::size_t n = 2 * l + 1;
      const Matrix DA = square(n, rotation_block(l, A)), DB = square(n, rotation_block(l, B));
      const Matrix DAB = square(n, rotation_block(l, mul(A, B)));
      const Matrix O = la::gemm(DA, true, DA, false), P = la::gemm(DA, false, DB, false);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          orth = std::max(orth, std::abs(O(i, j) - (i == j)));
          rep = std::max(rep, std::abs(P(i, j) - DAB(i, j)));
        }
    }
    const auto D1 = rotation_block(1, A);
    const int yzx[3] = {1, 2, 0};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) p = std::max(p, std::abs(D1[3 * i + j] - A[3 * yzx[i] + yzx[j]]));
  }
  MESSAGE("a: orthogonality " << orth << " representation " << rep << " p " << p);
  CHECK(orth <= 1e-12);
  CHECK(rep <= 1e-12);
  CHECK(p <= 1e-13);
}

TEST_CASE("symmetry: detected group orders and exact symmetrisation") {
  struct Case {
    std::string name;
    Molecule m;
    std::size_t order;
    bool round;
  };
  const std::vector<Case> cases{
      {"water", testing_dusk::water(), 4, false},
      {"NH3", nh3(), 6, true},
      {"CH4", ch4(), 24, false},
      {"benzene", benzene(), 24, true},
      {"ethane", ethane(), 12, false},
      {"C1", make_mol({{6, {0, 0, 0}}, {1, {0.3, 0.2, 1.0}}, {9, {1.3, 0, -0.4}},
                       {17, {-0.8, 1.4, -0.5}}, {35, {-0.7, -1.6, -0.6}}}), 1, false},
      {"C2h", make_mol({{8, {0.7, 0.1, 0}}, {8, {-0.7, -0.1, 0}}, {1, {0.9, 1.0, 0}}, {1, {-0.9, -1.0, 0}}}), 4, false},
      {"octahedron", octahedron(), 48, false},
      {"CO2", make_mol({{6, {0, 0, 0}}, {8, {0, 0, 1.16}}, {8, {0, 0, -1.16}}}), 16, false},
      {"HCN", make_mol({{1, {0, 0, -1.07}}, {6, {0, 0, 0}}, {7, {0, 0, 1.16}}}), 8, false},
      {"Ar", make_mol({{18, {0.1, 0.2, 0.3}}}), 48, false}};
  double closure = 0, orth = 0, moved = 0;
  unsigned seed = 10;
  for (const auto& c : cases) {
    std::vector<Molecule> variants{c.m, tilted(c.m, ++seed)};
    if (c.round) variants.push_back(rounded(c.m)), variants.push_back(rounded(tilted(c.m, ++seed)));
    for (std::size_t v = 0; v < variants.size(); ++v) {
      CAPTURE(c.name);
      CAPTURE(v);
      Molecule m = variants[v];
      auto ops = detect_symmetry(m);
      REQUIRE(ops.size() == c.order);
      CHECK(ops[0].W == Mat3{1, 0, 0, 0, 1, 0, 0, 0, 1});
      const double d = symmetrise(m, ops);
      CHECK(d <= 1e-3);
      const Residuals r = residuals(ops);
      closure = std::max(closure, r.closure), orth = std::max(orth, r.orthogonality), moved = std::max(moved, d);
      CHECK_NOTHROW(SymmetryGroup(ops, m));
    }
  }
  MESSAGE("c: closure " << closure << " orthogonality " << orth << " displacement " << moved);
  CHECK(closure <= 1e-12);
  CHECK(orth <= 1e-12);

  Molecule b = tilted(benzene(), 3);
  const SymmetryGroup g = exact_group(b);
  CHECK(g.unique_atoms() == std::vector<std::size_t>{0, 1});
  CHECK(g.orbit_sizes() == std::vector<std::size_t>{6, 6});
}

TEST_CASE("symmetry: overlap and core Hamiltonian are invariant") {
  struct Case {
    std::string name;
    Molecule m;
    const char* basis;
    bool hamiltonian, ecp;
  };
  const std::vector<Case> cases{{"NH3", nh3(), "def2-tzvp", true, false},
                                {"benzene", benzene(), "def2-tzvp", true, false},
                                {"CH4", ch4(), "def2-tzvp", true, false},
                                {"NH3 g", nh3(), "cc-pvqz", true, false},
                                {"benzene aux", benzene(), "def2-universal-jkfit", false, false},
                                {"CH3I aux", ch3i(), "def2-universal-jkfit", false, false},
                                {"CH3Br", ch3br(), "def2-svp", true, false},
                                {"CH3I ECP", ch3i(), "def2-svp", true, true}};
  double es = 0, eh = 0, ea = 0;
  unsigned seed = 20;
  for (const auto& c : cases) {
    CAPTURE(c.name);
    Molecule m = tilted(c.m, ++seed);
    std::vector<bite::EcpCenter> ecp;
    if (c.ecp) {
      ecp = load_ecp(m, c.basis);
      REQUIRE_FALSE(ecp.empty());
      m.ncore.assign(m.atoms.size(), 0);
      for (const auto& e : ecp) m.ncore[e.atom] = e.potential.ncore;
    }
    const SymmetryGroup g = exact_group(m);
    REQUIRE(g.order() > 1);
    if (c.ecp) ecp = load_ecp(m, c.basis);  // the atoms moved
    const bite::Basis basis = load_basis(m, c.basis);
    const BasisSymmetry sym(g, basis);
    const std::size_t n = basis.nbf();
    const Matrix S = square(n, bite::overlap(basis));
    const double s = invariance(sym, g.order(), S), a = sym.asymmetry(S, 4);
    MESSAGE(c.name << ": order " << g.order() << " nbf " << n << " max_l " << basis.max_l() << " S " << s
                   << " average(S)-S " << a);
    es = std::max(es, s), ea = std::max(ea, a);
    if (!c.hamiltonian) continue;
    std::vector<bite::PointCharge> nuclei;
    for (std::size_t i = 0; i < m.atoms.size(); ++i) nuclei.push_back({m.z_eff(i), m.atoms[i].position});
    Matrix H = square(n, bite::kinetic(basis));
    la::axpy(H, 1.0, square(n, bite::nuclear(basis, nuclei)));
    if (c.ecp) la::axpy(H, 1.0, square(n, bite::ecp(basis, ecp)));
    const double h = invariance(sym, g.order(), H);
    MESSAGE(c.name << ": H " << h);
    eh = std::max(eh, h);
    if (!c.ecp && n < 200) {
      const double x = invariance(sym, g.order(), x2c_core_hamiltonian(basis, nuclei, Options{}));
      MESSAGE(c.name << ": X2C H " << x);
      eh = std::max(eh, x);
    }
  }
  MESSAGE("d: S " << es << " H " << eh << " average(S)-S " << ea);
  CHECK(es <= 1e-10);
  CHECK(eh <= 1e-8);
  CHECK(ea <= 1e-10);
}

TEST_CASE("symmetry: the average is a projection, equal to the dense formula, independent of the threads") {
  Molecule m = tilted(ch4(), 30);
  const SymmetryGroup g = exact_group(m);
  const bite::Basis basis = load_basis(m, "cc-pvtz");
  const BasisSymmetry sym(g, basis);
  const std::size_t n = basis.nbf();
  std::mt19937 gen(2);
  std::uniform_real_distribution<double> u(-1, 1);
  Matrix X(n, n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j) X(i, j) = X(j, i) = u(gen);
  const Matrix A = sym.average(X, 1), B = sym.average(X, 8), AA = sym.average(A, 4);
  CHECK(A.a == B.a);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < i; ++j) REQUIRE(A(i, j) == A(j, i));
  Matrix dense(n, n);
  for (std::size_t k = 0; k < g.order(); ++k) {
    const Matrix T = sym.matrix(static_cast<int>(k));
    la::axpy(dense, 1.0 / g.order(), la::gemm(T, true, la::gemm(X, false, T, false), false));
  }
  Matrix d1 = AA, d2 = dense;
  la::axpy(d1, -1.0, A);
  la::axpy(d2, -1.0, A);
  // a non-symmetric matrix takes the other branch
  X(0, 1) += 1;
  Matrix d3(n, n);
  for (std::size_t k = 0; k < g.order(); ++k) {
    const Matrix T = sym.matrix(static_cast<int>(k));
    la::axpy(d3, 1.0 / g.order(), la::gemm(T, true, la::gemm(X, false, T, false), false));
  }
  la::axpy(d3, -1.0, sym.average(X, 4));
  MESSAGE("e: idempotency " << la::maxabs(d1) << " dense " << la::maxabs(d2)
                              << " dense nonsymmetric " << la::maxabs(d3));
  CHECK(la::maxabs(d1) <= 1e-12);
  CHECK(la::maxabs(d2) <= 1e-12);
  CHECK(la::maxabs(d3) <= 1e-12);
}

TEST_CASE("symmetry: broken input is rejected") {
  Molecule m = tilted(nh3(), 40);
  auto ops = detect_symmetry(m);
  symmetrise(m, ops);
  const SymmetryGroup g(ops, m);

  Molecule off = m;
  off.atoms[1].position[0] += 1e-6;
  CHECK_THROWS_AS(SymmetryGroup(ops, off), std::invalid_argument);

  auto open = ops;
  open.pop_back();
  CHECK_THROWS_AS(SymmetryGroup(open, m), std::invalid_argument);
  Molecule copy = m;
  CHECK_THROWS_AS(symmetrise(copy, open), std::invalid_argument);

  const bite::Basis good = load_basis(m, "def2-svp");
  std::vector<bite::Shell> shells(good.input_shells().begin(), good.input_shells().end());
  CHECK_THROWS_AS(BasisSymmetry(g, bite::Basis(shells, bite::Angular::Cartesian)), std::invalid_argument);
  for (auto& s : shells)
    if (s.atom == 2) {
      s.exponents[0] *= 1.01;
      break;
    }
  CHECK_THROWS_AS(BasisSymmetry(g, bite::Basis(shells, bite::Angular::Spherical)), std::invalid_argument);
}

TEST_CASE("symmetry: nearly linear molecules and unusable input") {
  // a chain with a small bow, C2v: a fit quadratic in the covariance lost the rotation about the axis and found nothing
  std::size_t wrong = 0;
  for (const auto& [n, bow] : std::vector<std::pair<int, double>>{{6, 2e-3}, {10, 2e-3}, {10, 1e-2}, {30, 3e-3}})
    for (unsigned seed = 0; seed < 100; ++seed) {
      Molecule m;
      for (int i = 0; i < n; ++i) {
        const double u = 2.0 * i / (n - 1) - 1;
        m.atoms.push_back({6, {(i - 0.5 * (n - 1)) * 2.4, bow * u * u, 0}});
      }
      m = tilted(m, seed);
      auto ops = detect_symmetry(m, 1e-4);
      if (ops.size() != 4) ++wrong;
      else CHECK_NOTHROW(symmetrise(m, ops));
    }
  CHECK(wrong == 0);

  Molecule twice = make_mol({{6, {0, 0, 0}}, {1, {1, 0, 0}}, {1, {1, 0, 0}}, {8, {0, 1.2, 0.3}}});
  CHECK_THROWS_AS(detect_symmetry(twice), std::invalid_argument);

  Molecule m = nh3();
  const SymmetryGroup g = exact_group(m);
  const bite::Basis basis = load_basis(m, "def2-svp");
  Matrix X(basis.nbf(), basis.nbf());
  X(3, 3) = std::numeric_limits<double>::quiet_NaN();
  CHECK_FALSE(BasisSymmetry(g, basis).asymmetry(X, 1) <= 1e-6);
}
