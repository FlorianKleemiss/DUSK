// Redundant internal coordinates of the geometry optimiser: values, Wilson B matrix, Lindh model force constants.
//
// Lindh model: R. Lindh, A. Bernhardsson, G. Karlstrom, P.-A. Malmqvist, Chem. Phys. Lett. 241, 423 (1995), Table 1:
// k_r = 0.45, k_phi = 0.15, k_tau = 0.005 times products of rho_ij = exp(alpha_ij (r_ref,ij^2 - r_ij^2)) over the
// bonds of the coordinate, alpha and r_ref (bohr) by the rows of the two atoms (H-He, Li-Ne, Na and beyond). Here it
// is assigned to the redundant internals only (the paper sums over all atom pairs in Cartesian space), as pyberny does
// with Swart's variant. Out-of-plane coordinates take geomeTRIC's constant 0.045.
// Dihedral derivatives: Blondel and Karplus, J. Comput. Chem. 17, 1132 (1996), which have no singularity at 0 or pi.
#include "opt/internals.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

#include "core/linalg.hpp"
#include "eeq/eeq_params.hpp"

namespace dusk::opt {
namespace {

using V3 = std::array<double, 3>;
constexpr double kPi = 3.14159265358979323846;
constexpr double kBohrPerAngstrom = 1.8897261246257702;
constexpr double kLinear = 175.0 * kPi / 180.0;  // angles above this are left out (their dihedrals too)

V3 at(const std::vector<double>& x, int i) { return {x[3 * i], x[3 * i + 1], x[3 * i + 2]}; }
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 scale(const V3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
V3 add(const V3& a, const V3& b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double norm(const V3& a) { return std::sqrt(dot(a, a)); }
void put(double* row, int i, const V3& v) {
  for (int k = 0; k < 3; ++k) row[3 * i + k] += v[k];
}

double angle(const V3& a, const V3& b, const V3& c) {  // at b
  const V3 u = sub(a, b), v = sub(c, b);
  return std::atan2(norm(cross(u, v)), dot(u, v));
}
double dihedral(const V3& a, const V3& b, const V3& c, const V3& d) {
  const V3 F = sub(a, b), G = sub(b, c), H = sub(d, c);
  const V3 A = cross(F, G), B = cross(H, G);
  return std::atan2(dot(cross(B, A), G) / norm(G), dot(A, B));
}

/// Covalent radius in bohr (Pyykko-Atsumi, the EEQ table; 1.5 angstrom beyond it)
double rcov(int Z) { return (Z >= 1 && Z <= eeq::kMaxZ ? eeq::param(Z).rcov : 1.5) * kBohrPerAngstrom; }

int lindh_row(int Z) { return Z <= 2 ? 0 : Z <= 10 ? 1 : 2; }
double rho(const std::vector<int>& Z, const std::vector<double>& x, int i, int j) {
  static const double alpha[3][3] = {{1.0000, 0.3949, 0.3949}, {0.3949, 0.2800, 0.2800}, {0.3949, 0.2800, 0.2800}};
  static const double rref[3][3] = {{1.35, 2.10, 2.53}, {2.10, 2.87, 3.40}, {2.53, 3.40, 3.40}};
  const int a = lindh_row(Z[i]), b = lindh_row(Z[j]);
  const V3 d = sub(at(x, i), at(x, j));
  return std::exp(alpha[a][b] * (rref[a][b] * rref[a][b] - dot(d, d)));
}

}  // namespace

double ic_value(const Ic& ic, const std::vector<double>& x) {
  switch (ic.type) {
    case IcType::Bond: return norm(sub(at(x, ic.a), at(x, ic.b)));
    case IcType::Angle: return angle(at(x, ic.a), at(x, ic.b), at(x, ic.c));
    default: return dihedral(at(x, ic.a), at(x, ic.b), at(x, ic.c), at(x, ic.d));
  }
}

void ic_derivative(const Ic& ic, const std::vector<double>& x, double* row) {
  switch (ic.type) {
    case IcType::Bond: {
      const V3 u = sub(at(x, ic.a), at(x, ic.b));
      const V3 e = scale(u, 1.0 / norm(u));
      put(row, ic.a, e);
      put(row, ic.b, scale(e, -1.0));
      return;
    }
    case IcType::Angle: {
      const V3 u = sub(at(x, ic.a), at(x, ic.b)), v = sub(at(x, ic.c), at(x, ic.b));
      const double lu = norm(u), lv = norm(v);
      const V3 eu = scale(u, 1 / lu), ev = scale(v, 1 / lv);
      const double c = dot(eu, ev), s = std::max(norm(cross(eu, ev)), 1e-12);
      const V3 da = scale(sub(scale(eu, c), ev), 1 / (lu * s));
      const V3 dc = scale(sub(scale(ev, c), eu), 1 / (lv * s));
      put(row, ic.a, da);
      put(row, ic.c, dc);
      put(row, ic.b, scale(add(da, dc), -1.0));
      return;
    }
    default: {
      const V3 F = sub(at(x, ic.a), at(x, ic.b)), G = sub(at(x, ic.b), at(x, ic.c)), H = sub(at(x, ic.d), at(x, ic.c));
      const V3 A = cross(F, G), B = cross(H, G);
      const double a2 = std::max(dot(A, A), 1e-24), b2 = std::max(dot(B, B), 1e-24), lg = norm(G);
      const double fg = dot(F, G), hg = dot(H, G);
      const V3 da = scale(A, -lg / a2), dd = scale(B, lg / b2);
      const V3 db = add(scale(A, lg / a2 + fg / (a2 * lg)), scale(B, -hg / (b2 * lg)));
      const V3 dc = add(scale(B, hg / (b2 * lg) - lg / b2), scale(A, -fg / (a2 * lg)));
      put(row, ic.a, da);
      put(row, ic.b, db);
      put(row, ic.c, dc);
      put(row, ic.d, dd);
      return;
    }
  }
}

double ic_difference(const Ic& ic, double q1, double q0) {
  double d = q1 - q0;
  if (ic.type == IcType::Dihedral || ic.type == IcType::OutOfPlane) {
    while (d > kPi) d -= 2 * kPi;
    while (d <= -kPi) d += 2 * kPi;
  }
  return d;
}

std::vector<Ic> build_internals(const std::vector<int>& Z, const std::vector<double>& x) {
  const int n = static_cast<int>(Z.size());
  auto dist = [&](int i, int j) { return norm(sub(at(x, i), at(x, j))); };
  std::vector<std::vector<int>> nb(n);
  std::vector<int> comp(n);
  std::iota(comp.begin(), comp.end(), 0);
  auto find = [&](int i) {
    while (comp[i] != i) i = comp[i] = comp[comp[i]];
    return i;
  };
  auto bond = [&](int i, int j) {
    nb[i].push_back(j), nb[j].push_back(i);
    comp[find(i)] = find(j);
  };
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if (dist(i, j) < 1.3 * (rcov(Z[i]) + rcov(Z[j]))) bond(i, j);
  for (;;) {  // join fragments by their shortest inter-fragment distance
    int bi = -1, bj = -1;
    double best = 0;
    for (int i = 0; i < n; ++i)
      for (int j = i + 1; j < n; ++j)
        if (find(i) != find(j) && (bi < 0 || dist(i, j) < best)) bi = i, bj = j, best = dist(i, j);
    if (bi < 0) break;
    bond(bi, bj);
  }
  for (auto& v : nb) std::sort(v.begin(), v.end());

  std::vector<Ic> ics;
  for (int i = 0; i < n; ++i)
    for (int j : nb[i])
      if (i < j) ics.push_back({IcType::Bond, i, j});
  auto ang = [&](int a, int b, int c) { return angle(at(x, a), at(x, b), at(x, c)); };
  for (int b = 0; b < n; ++b)
    for (std::size_t p = 0; p < nb[b].size(); ++p)
      for (std::size_t q = p + 1; q < nb[b].size(); ++q)
        if (ang(nb[b][p], b, nb[b][q]) < kLinear) ics.push_back({IcType::Angle, nb[b][p], b, nb[b][q]});
  for (int b = 0; b < n; ++b)
    for (int c : nb[b]) {
      if (c < b) continue;
      for (int a : nb[b])
        for (int d : nb[c])
          if (a != c && d != b && a != d && ang(a, b, c) < kLinear && ang(b, c, d) < kLinear)
            ics.push_back({IcType::Dihedral, a, b, c, d});
    }
  for (int d = 0; d < n; ++d)
    if (nb[d].size() == 3) {
      const int a = nb[d][0], b = nb[d][1], c = nb[d][2];
      if (ang(a, b, c) < kLinear && ang(b, c, d) < kLinear) ics.push_back({IcType::OutOfPlane, a, b, c, d});
    }
  return ics;
}

std::vector<double> values(const std::vector<Ic>& ics, const std::vector<double>& x) {
  std::vector<double> q(ics.size());
  for (std::size_t k = 0; k < ics.size(); ++k) q[k] = ic_value(ics[k], x);
  return q;
}

Matrix wilson_b(const std::vector<Ic>& ics, const std::vector<double>& x) {
  Matrix B(ics.size(), x.size());
  for (std::size_t k = 0; k < ics.size(); ++k) ic_derivative(ics[k], x, &B.a[k * x.size()]);
  return B;
}

std::vector<double> lindh_constants(const std::vector<Ic>& ics, const std::vector<int>& Z, const std::vector<double>& x) {
  std::vector<double> k(ics.size());
  for (std::size_t i = 0; i < ics.size(); ++i) {
    const Ic& c = ics[i];
    switch (c.type) {
      case IcType::Bond: k[i] = 0.45 * rho(Z, x, c.a, c.b); break;
      case IcType::Angle: k[i] = 0.15 * rho(Z, x, c.a, c.b) * rho(Z, x, c.b, c.c); break;
      case IcType::Dihedral: k[i] = 0.005 * rho(Z, x, c.a, c.b) * rho(Z, x, c.b, c.c) * rho(Z, x, c.c, c.d); break;
      case IcType::OutOfPlane: k[i] = 0.045; break;
    }
    k[i] = std::max(k[i], 1e-4);  // a stretched geometry must not give a zero curvature
  }
  return k;
}

int internal_dof(const std::vector<double>& x) {
  const std::size_t n = x.size() / 3;
  if (n <= 1) return 0;
  V3 c{};
  for (std::size_t i = 0; i < n; ++i) c = add(c, at(x, (int)i));
  c = scale(c, 1.0 / n);
  Matrix M(3, 3);
  for (std::size_t i = 0; i < n; ++i) {
    const V3 r = sub(at(x, (int)i), c);
    for (int p = 0; p < 3; ++p)
      for (int q = 0; q < 3; ++q) M(p, q) += r[p] * r[q];
  }
  std::vector<double> w;
  la::eigh(M, w);
  const bool linear = w[1] < 1e-6 * std::max(w[2], 1e-300);
  return static_cast<int>(3 * n) - (linear ? 5 : 6);
}

double largest_angle(const std::vector<Ic>& ics, const std::vector<double>& x) {
  double m = 0;
  for (const Ic& c : ics) {
    if (c.type == IcType::Angle) m = std::max(m, angle(at(x, c.a), at(x, c.b), at(x, c.c)));
    if (c.type == IcType::Dihedral || c.type == IcType::OutOfPlane)
      m = std::max({m, angle(at(x, c.a), at(x, c.b), at(x, c.c)), angle(at(x, c.b), at(x, c.c), at(x, c.d))});
  }
  return m;
}

}  // namespace dusk::opt
