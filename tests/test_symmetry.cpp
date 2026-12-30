// Point-group symmetry (docs/symmetry.md): operations, rotation blocks, the action on basis sets.
#include <doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

#include <bite/bite.hpp>
#include <bite/ecp.hpp>
#include <bite/grid.hpp>

#include "common.hpp"
#include "core/linalg.hpp"
#include "core/symmetry.hpp"
#include "dusk/ecp.hpp"
#include "dusk/perturbation.hpp"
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

// ---- SCF with a symmetry (SCF::set_symmetry) ------------------------------------------------------------------------

namespace {

struct Sys {
  Molecule m;
  std::vector<SymmetryOperation> ops;
};
/// tilted, then exactly symmetric
Sys prepared(const Molecule& raw, unsigned seed) {
  Sys s{tilted(raw, seed), {}};
  s.ops = detect_symmetry(s.m);
  symmetrise(s.m, s.ops);
  return s;
}

struct Method {
  const char* name = "hf";
  JKMethod jk = JKMethod::Direct;
  SecondOrder so = SecondOrder::Auto;
  int grid = 0;  // 0: the default
};
Options options_for(const Method& x, bool uhf = false) {
  Options o = testing_dusk::tight(uhf);
  o.method = x.name;
  o.jk = x.jk;
  o.second_order = x.so;
  if (x.grid) o.grid_level = x.grid;
  return o;
}
SCF make_scf(const Molecule& m, const Options& o, const char* basis = "def2-svp") {
  SCF scf(m, load_basis(m, basis), o);
  if (o.jk == JKMethod::RI || o.jk == JKMethod::COSX) scf.set_aux_basis(load_basis(m, "def2-universal-jkfit"));
  scf.set_ecp(load_ecp(m, basis));
  return scf;
}
/// max |X - average(X)| over the spin densities (or Fock matrices) of the full group, computed from the SCF's molecule
double asymmetry_of(const SCF& scf, const std::vector<SymmetryOperation>& ops, const auto& X, bool uhf) {
  const SymmetryGroup g(ops, scf.molecule());
  const BasisSymmetry sym(g, scf.basis());
  return std::max(sym.asymmetry(X[0], 0), uhf ? sym.asymmetry(X[1], 0) : 0.0);
}
/// max |rho(r) - rho(W r + t)| at 200 random points near the molecule
double density_asymmetry(const SCF& scf, const std::vector<SymmetryOperation>& ops, const Result& r) {
  const Matrix D = r.wfn.total_density();
  const std::size_t n = D.rows, np = 200;
  std::mt19937 gen(11);
  std::uniform_real_distribution<double> u(-3, 3);
  std::uniform_int_distribution<std::size_t> at(0, scf.molecule().atoms.size() - 1);
  std::vector<double> p(3 * np);
  for (std::size_t i = 0; i < np; ++i) {
    const auto c = scf.molecule().atoms[at(gen)].position;
    for (int k = 0; k < 3; ++k) p[3 * i + k] = c[k] + u(gen);
  }
  auto rho = [&](const std::vector<double>& pts) {
    std::vector<double> ao(np * n), out(np);
    bite::ao_values(scf.basis(), np, pts.data(), 0, ao.data());
    for (std::size_t i = 0; i < np; ++i)
      for (std::size_t a = 0; a < n; ++a)
        for (std::size_t b = 0; b < n; ++b) out[i] += ao[i * n + a] * D(a, b) * ao[i * n + b];
    return out;
  };
  const auto r0 = rho(p);
  double worst = 0;
  for (const auto& op : ops) {
    std::vector<double> q(3 * np);
    for (std::size_t i = 0; i < np; ++i)
      for (int k = 0; k < 3; ++k)
        q[3 * i + k] =
            op.W[3 * k] * p[3 * i] + op.W[3 * k + 1] * p[3 * i + 1] + op.W[3 * k + 2] * p[3 * i + 2] + op.t[k];
    const auto r1 = rho(q);
    for (std::size_t i = 0; i < np; ++i) worst = std::max(worst, std::abs(r1[i] - r0[i]));
  }
  return worst;
}

/// Converged with the full order, D and F invariant to 1e-9, rho invariant to 1e-9 e/bohr^3; HF: the energy of the run
/// without symmetry to 1e-9 Eh, DFT and COSX: within max(grid 4 - grid 5 of that run, 1e-6)
void check_symmetric_run(const std::string& label, const Sys& s, const Method& x, bool uhf = false, bool compare = true,
                         const char* basis = "def2-svp") {
  SCF scf = make_scf(s.m, options_for(x, uhf), basis);
  scf.set_symmetry(s.ops);
  const Result r = scf.run();
  const double dD = asymmetry_of(scf, s.ops, r.wfn.D, uhf), dF = asymmetry_of(scf, s.ops, r.wfn.F, uhf);
  const double rho = density_asymmetry(scf, s.ops, r);
  INFO(label);
  CHECK(r.converged);
  CHECK(r.symmetry_order == static_cast<int>(s.ops.size()));
  CHECK_FALSE(r.symmetry_broken);
  CHECK(dD <= 1e-9);
  CHECK(dF <= 1e-9);
  CHECK(rho <= 1e-9);
  if (!compare) {
    MESSAGE(label << ": order " << r.symmetry_order << ", D " << dD << ", F " << dF << ", rho " << rho);
    return;
  }
  SCF plain = make_scf(s.m, options_for(x, uhf), basis);
  const Result p = plain.run();
  CHECK(p.converged);
  const double dE = std::abs(r.energy - p.energy);
  double allowed = 1e-9;
  if (std::string(x.name) != "hf" || x.jk == JKMethod::COSX) {  // COSX K is a grid quadrature as Vxc is
    Method y = x;
    y.grid = 4;
    const double e4 = make_scf(s.m, options_for(y, uhf), basis).run().energy;
    y.grid = 5;
    const double e5 = make_scf(s.m, options_for(y, uhf), basis).run().energy;
    allowed = std::max(std::abs(e4 - e5), 1e-6);
  }
  CHECK(dE <= allowed);
  MESSAGE(label << ": order " << r.symmetry_order << ", D " << dD << ", F " << dF << ", rho " << rho << " (without: "
                << density_asymmetry(plain, s.ops, p) << "), |dE| " << dE << " (allowed " << allowed << "), iterations "
                << r.iterations << "/" << p.iterations);
}

const Method kHf{"hf"}, kHfSo{"hf", JKMethod::Direct, SecondOrder::On}, kHfRi{"hf", JKMethod::RI};
}  // namespace

TEST_CASE("symmetry: the SCF density is invariant (NH3)") {
  const Sys s = prepared(nh3(), 21);
  check_symmetric_run("NH3 HF", s, kHf);
  check_symmetric_run("NH3 HF second order", s, kHfSo);
  check_symmetric_run("NH3 B3LYP COSX", s, {"b3lyp", JKMethod::COSX}, false, false);
  check_symmetric_run("NH3 PBE RI second order", s, {"pbe", JKMethod::RI, SecondOrder::On}, false, false);
}

TEST_CASE("slow-symmetry: the SCF density is invariant") {
  const Method pbe{"pbe", JKMethod::Direct}, pbeRi{"pbe", JKMethod::RI}, b3{"b3lyp", JKMethod::Direct},
      b3Cosx{"b3lyp", JKMethod::COSX}, hfCosx{"hf", JKMethod::COSX}, b3So{"b3lyp", JKMethod::RI, SecondOrder::On},
      hfCosxSo{"hf", JKMethod::COSX, SecondOrder::On};
  const Sys a = prepared(nh3(), 22), bz = prepared(benzene(), 23), mi = prepared(ch3i(), 24), me = prepared(ch4(), 25);
  check_symmetric_run("NH3 HF RI", a, kHfRi);
  check_symmetric_run("NH3 PBE", a, pbe);
  check_symmetric_run("NH3 B3LYP second order", a, b3So);
  check_symmetric_run("benzene HF", bz, kHf);
  check_symmetric_run("benzene PBE RI", bz, pbeRi);
  check_symmetric_run("benzene B3LYP COSX", bz, b3Cosx);
  check_symmetric_run("CH3I HF", mi, kHf);
  check_symmetric_run("CH3I PBE RI", mi, pbeRi);
  check_symmetric_run("CH3I HF COSX second order", mi, hfCosxSo);
  check_symmetric_run("CH4 HF second order", me, kHfSo);
  check_symmetric_run("CH4 HF COSX", me, hfCosx);
  check_symmetric_run("CH4 B3LYP", me, b3);
  check_symmetric_run("CH4 PBE", me, pbe);
}

TEST_CASE("symmetry: open shells keep an invariant spin density and drop the symmetry otherwise") {
  const Sys ch3 = prepared(testing_dusk::methyl(), 31);
  check_symmetric_run("CH3 UHF", ch3, kHf, true);
  auto dropped = [](const std::string& label, const Sys& s, const Method& x) {
    SCF scf = make_scf(s.m, options_for(x, true));
    scf.set_symmetry(s.ops);
    const Result r = scf.run();
    const Result p = make_scf(s.m, options_for(x, true)).run();
    INFO(label);
    CHECK(r.converged);
    CHECK(r.symmetry_broken);
    CHECK(r.symmetry_order == 1);
    CHECK(r.energy - p.energy <= 1e-7);
    MESSAGE(label << ": order " << s.ops.size() << " dropped, E - E(no symmetry) " << r.energy - p.energy);
  };
  const Sys c = prepared(make_mol({{6, {0, 0, 0}}}, 0, 3), 32);
  const Sys nh = prepared(make_mol({{7, {0, 0, 0}}, {1, {0, 0, 1.07}}}, 1, 2), 33);
  dropped("C atom triplet", c, kHf);
  dropped("NH+ doublet", nh, kHf);
  dropped("C atom triplet, second order", c, kHfSo);

  // antiferromagnetic: the inversion exchanges the alpha and beta sites of stretched H2
  const Sys h2 = prepared(make_mol({{1, {0, 0, 0}}, {1, {0, 0, 2.5}}}), 34);
  Options o = options_for(kHf, true);
  o.broken_symmetry = 45;
  SCF scf = make_scf(h2.m, o);
  const Result broken = scf.run();
  scf.options().broken_symmetry = 0;
  scf.set_symmetry(h2.ops);
  const Result r = scf.run();
  CHECK(r.converged);
  CHECK(r.symmetry_broken);
  CHECK(r.symmetry_order == 1);
  CHECK(r.s_squared > 0.5);
  CHECK(std::abs(r.energy - broken.energy) <= 1e-7);
  MESSAGE("H2 broken-symmetry read guess: dE " << r.energy - broken.energy << ", <S^2> " << r.s_squared);
}

TEST_CASE("slow-symmetry: perturbations reduce the group, per run") {
  const Sys s = prepared(benzene(), 41);
  // the 6-fold axis: the normal of the ring
  std::array<double, 3> c{}, n{};
  for (const auto& a : s.m.atoms)
    for (int k = 0; k < 3; ++k) c[k] += a.position[k] / s.m.atoms.size();
  std::array<double, 3> u, v;
  for (int k = 0; k < 3; ++k) u[k] = s.m.atoms[0].position[k] - c[k], v[k] = s.m.atoms[2].position[k] - c[k];
  for (int k = 0; k < 3; ++k) n[k] = u[(k + 1) % 3] * v[(k + 2) % 3] - u[(k + 2) % 3] * v[(k + 1) % 3];
  const double len = std::hypot(n[0], n[1], n[2]), field = 0.002;

  SCF scf = make_scf(s.m, options_for(kHf)), plain = make_scf(s.m, options_for(kHf));
  for (SCF* x : {&scf, &plain}) {
    x->add_perturbation(electric_field(*x, {field * n[0] / len, field * n[1] / len, field * n[2] / len}), 1.0);
    x->add_perturbation(point_charges(*x, {{0.05, {c[0] + 4.1, c[1] - 5.3, c[2] + 3.7}}}), 0.0);
  }
  scf.set_symmetry(s.ops);
  auto compare = [&](const std::string& label, int order) {
    const Result r = scf.run(), p = plain.run();
    INFO(label);
    CHECK(r.converged);
    CHECK(r.symmetry_order == order);
    CHECK_FALSE(r.symmetry_broken);
    CHECK(std::abs(r.energy - p.energy) <= 1e-9);
    MESSAGE(label << ": order " << r.symmetry_order << ", |dE| " << std::abs(r.energy - p.energy));
  };
  compare("field along C6", 12);
  for (SCF* x : {&scf, &plain}) x->set_strength(0, 0.0);
  compare("field off", 24);
  for (SCF* x : {&scf, &plain}) x->set_strength(0, 0.0), x->set_strength(1, 1.0);
  compare("point charge", 1);
  for (SCF* x : {&scf, &plain}) x->set_strength(1, 0.0);
  compare("point charge off", 24);
}

TEST_CASE("symmetry: PCM, read guesses and the stability check") {
  const Sys s = prepared(testing_dusk::water(), 51);
  {
    Options o = options_for(kHf);
    o.solvent.name = "water";
    SCF scf = make_scf(s.m, o);
    scf.set_symmetry(s.ops);
    const Result r = scf.run(), p = make_scf(s.m, o).run();
    const double dD = asymmetry_of(scf, s.ops, r.wfn.D, false);
    CHECK(r.converged);
    CHECK(r.symmetry_order == 4);
    CHECK(dD <= 1e-9);
    CHECK(std::abs(r.energy - p.energy) <= 1e-5);
    MESSAGE("PCM water: D " << dD << ", |dE| " << std::abs(r.energy - p.energy));
  }
  {
    SCF scf = make_scf(s.m, options_for({"pbe"}));
    const Result p = scf.run();
    const double before = asymmetry_of(scf, s.ops, p.wfn.D, false);
    scf.set_symmetry(s.ops);
    const Result r = scf.run();
    CHECK(r.converged);
    CHECK(r.symmetry_order == 4);
    CHECK(asymmetry_of(scf, s.ops, r.wfn.D, false) <= 1e-9);
    const Result again = scf.run();
    CHECK(again.converged);
    CHECK(again.symmetry_order == 4);
    CHECK(again.iterations <= 3);
    MESSAGE("PBE read guess: asymmetry " << before << ", " << r.iterations << " iterations; symmetric: "
                                         << again.iterations);
  }
  // further from invariance than 1e-6 (a run in a weak field): averaged density and DIIS, also with SecondOrder::On
  for (SecondOrder so : {SecondOrder::Auto, SecondOrder::On}) {
    SCF scf = make_scf(s.m, options_for(kHf));
    const std::size_t p = scf.add_perturbation(electric_field(scf, {1e-3, 2e-3, -1e-3}), 1.0);
    const double before = asymmetry_of(scf, s.ops, scf.run().wfn.D, false);
    CHECK(before > 1e-6);
    CHECK(before < 1e-2);
    scf.set_strength(p, 0.0);
    scf.set_symmetry(s.ops);
    scf.options().second_order = so;
    const Result r = scf.run();
    CHECK(r.converged);
    CHECK(r.symmetry_order == 4);
    CHECK(asymmetry_of(scf, s.ops, r.wfn.D, false) <= 1e-9);
    CHECK(std::abs(r.energy - make_scf(s.m, options_for(kHf)).run().energy) <= 1e-9);
    MESSAGE("read guess averaged: asymmetry " << before << ", " << r.iterations << " iterations");
  }
  {
    Options o = options_for(kHf);
    o.stability_check = true;
    SCF scf = make_scf(s.m, o);
    scf.set_symmetry(s.ops);
    const Result r = scf.run(), p = make_scf(s.m, o).run();
    CHECK(r.converged);
    CHECK(r.symmetry_order == 4);
    CHECK(std::abs(r.lowest_hessian_eigenvalue - p.lowest_hessian_eigenvalue) <= 1e-5);
    MESSAGE("stability: " << r.lowest_hessian_eigenvalue << " against " << p.lowest_hessian_eigenvalue);
  }
}

TEST_CASE("symmetry: the gradient is projected") {
  const Sys s = prepared(nh3(), 61);
  const SymmetryGroup group(s.ops, s.m);
  auto not_invariant = [&](const Matrix& g) {
    Matrix d = group.project_gradient(g);
    la::axpy(d, -1.0, g);
    return la::maxabs(d);
  };
  SCF scf = make_scf(s.m, options_for(kHf)), plain = make_scf(s.m, options_for(kHf));
  scf.set_symmetry(s.ops);
  const Matrix g = scf.gradient(scf.run()), p = plain.gradient(plain.run());
  Matrix d = g;
  la::axpy(d, -1.0, p);
  CHECK(la::maxabs(d) <= 1e-8);
  CHECK(not_invariant(g) <= 1e-12);
  MESSAGE("HF gradient: |g_sym - g| " << la::maxabs(d) << ", invariance " << not_invariant(g));

  // PBE against a central difference along the breathing displacement, which keeps the symmetry
  std::array<double, 3> c{};
  for (const auto& a : s.m.atoms)
    for (int k = 0; k < 3; ++k) c[k] += a.position[k] / s.m.atoms.size();
  double len = 0;
  for (const auto& a : s.m.atoms)
    for (int k = 0; k < 3; ++k) len += std::pow(a.position[k] - c[k], 2);
  len = std::sqrt(len);
  auto energy = [&](double step) {
    Sys t = s;
    for (auto& a : t.m.atoms)
      for (int k = 0; k < 3; ++k) a.position[k] += step / len * (a.position[k] - c[k]);
    symmetrise(t.m, t.ops);
    SCF x = make_scf(t.m, options_for({"pbe"}));
    x.set_symmetry(t.ops);
    const Result r = x.run();
    CHECK(r.symmetry_order == 6);
    return r.energy;
  };
  SCF x = make_scf(s.m, options_for({"pbe"}));
  x.set_symmetry(s.ops);
  const Matrix gx = x.gradient(x.run(), true);
  double along = 0;
  for (std::size_t a = 0; a < s.m.atoms.size(); ++a)
    for (int k = 0; k < 3; ++k) along += gx(a, k) * (s.m.atoms[a].position[k] - c[k]) / len;
  const double h = 2e-3, fd = (energy(h) - energy(-h)) / (2 * h);
  CHECK(std::abs(along - fd) <= 1e-5);
  CHECK(not_invariant(gx) <= 1e-12);
  MESSAGE("PBE gradient: analytic " << along << ", difference " << fd << ", |diff| " << std::abs(along - fd));
}

TEST_CASE("symmetry: set_symmetry refuses what does not fit, set_ecp checks again") {
  const Sys s = prepared(nh3(), 71);
  SCF scf = make_scf(s.m, options_for(kHf), "def2-svp");
  auto wrong = s.ops;
  wrong[1].t[0] += 0.1;
  CHECK_THROWS_AS(scf.set_symmetry(wrong), std::invalid_argument);
  scf.set_symmetry(s.ops);
  const SymmetryGroup group(s.ops, s.m);
  Matrix bad(scf.basis().nbf(), scf.basis().nbf());
  bad(1, 2) = std::nan("");
  CHECK(std::isnan(BasisSymmetry(group, scf.basis()).residual(1, bad)));
  scf.set_symmetry({});
  CHECK(scf.run().symmetry_order == 1);
}
