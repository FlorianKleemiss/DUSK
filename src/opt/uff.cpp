// The UFF force field (dusk/uff.hpp): Rappe, Casewit, Colwell, Goddard, Skiff, J. Am. Chem. Soc. 114, 10024 (1992); equation numbers are
// its. Written from the paper, with these corrections: the electronegativity term shortens a bond (eq 2 prints a plus), and the bend of a
// linear centre is K (1 + cos theta) (eq 10 with n = 1 has its maximum at 180 degrees).
#include "dusk/uff.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>

#include <bite/basis_io.hpp>

#include "core/linalg.hpp"
#include "opt/internals.hpp"

namespace dusk {
namespace {

using opt::Ic;
using opt::IcType;
constexpr double kPi = 3.14159265358979323846;
constexpr double kKcal = 1 / 627.5094740631;  // in hartree
constexpr double kAngstrom = bite::bohr_per_angstrom;
constexpr double kDegree = kPi / 180;
constexpr int kRound = 5;           // evaluations of optimize_uff with one Hessian
constexpr double kMultiple = 1.1;  // bond orders above: a pi bond

struct Type {
  const char* name;
  double r, theta, x, D, Z, V, U, X;
};
constexpr Type kTypes[] = {
#include "opt/uff_params.inc"
};

std::string symbol(int Z) { return std::string(bite::element_symbol(Z)); }
const Type* find_type(const std::string& name) {
  for (const Type& t : kTypes)
    if (name == t.name) return &t;
  return nullptr;
}
bool one_of(int Z, std::initializer_list<int> list) { return std::find(list.begin(), list.end(), Z) != list.end(); }
bool is_metal(int Z) {
  return one_of(Z, {3, 4, 11, 12}) || (Z >= 19 && Z <= 30) || (Z >= 37 && Z <= 48) || (Z >= 55 && Z <= 80) || Z >= 87;
}
bool group16(int Z) { return one_of(Z, {8, 16, 34, 52, 84}); }

struct Neighbour {
  int atom;
  double order;
};
struct Typed {
  std::vector<int> Z;
  std::vector<std::vector<Neighbour>> all;   // the bonded atoms
  std::vector<std::vector<Neighbour>> near;  // without the metals that hold the atom side-on
  std::vector<int> hybrid;                   // 1 sp, 2 sp2, 3 sp3, 0 none of them
  std::vector<const Type*> type;

  bool bonded(int a, int b) const {
    return std::any_of(all[a].begin(), all[a].end(), [&](const Neighbour& n) { return n.atom == b; });
  }
  /// A metal and an atom whose neighbour is bonded to that metal too: an olefin, a ring of a metallocene. No bend goes over such a bond
  bool side_on(int a, int b) const {
    if (is_metal(Z[a]) == is_metal(Z[b])) return false;
    const int m = is_metal(Z[a]) ? a : b, x = m == a ? b : a;
    return std::any_of(all[x].begin(), all[x].end(), [&](const Neighbour& n) { return n.atom != m && !is_metal(Z[n.atom]) && bonded(n.atom, m); });
  }
};

Typed type_atoms(const Molecule& mol, const std::vector<Bond>& bonds) {
  const int n = static_cast<int>(mol.atoms.size());
  Typed t;
  for (const auto& a : mol.atoms) t.Z.push_back(a.Z);
  t.all.resize(n), t.near.resize(n), t.hybrid.assign(n, 0), t.type.resize(n);
  for (const Bond& b : bonds) {
    const std::string name = std::to_string(b.a + 1) + "-" + std::to_string(b.b + 1);
    if (b.a < 0 || b.b < 0 || b.a >= n || b.b >= n || b.a == b.b)
      throw std::invalid_argument("UFF: bond " + name + " needs two different atoms from 1 to " + std::to_string(n));
    if (!(b.order > 0 && b.order <= 6)) throw std::invalid_argument("UFF: the order of bond " + name + " must be above 0 and at most 6");
    if (t.bonded(b.a, b.b)) throw std::invalid_argument("UFF: bond " + name + " is given twice");
    t.all[b.a].push_back({b.b, b.order}), t.all[b.b].push_back({b.a, b.order});
  }
  for (int a = 0; a < n; ++a)
    for (const Neighbour& b : t.all[a])
      if (!t.side_on(a, b.atom)) t.near[a].push_back(b);
  auto count = [&](int a, double above) {
    return static_cast<int>(std::count_if(t.near[a].begin(), t.near[a].end(), [&](const Neighbour& b) { return b.order > above; }));
  };
  // C, N and O by their pi bonds; then the N and O whose lone pair is next to one
  std::vector<char> pi(n, 0);
  for (int a = 0; a < n; ++a) {
    if (!one_of(t.Z[a], {6, 7, 8})) continue;
    const std::size_t k = t.near[a].size();
    pi[a] = k < 4 && count(a, kMultiple) > 0;
    t.hybrid[a] = !pi[a] ? 3 : count(a, 2.5) || (k == 2 && count(a, 1.9) == 2) ? 1 : 2;
  }
  std::vector<char> resonant(n, 0);  // a single bond to another atom with a p orbital
  for (int a = 0; a < n; ++a)
    if (one_of(t.Z[a], {7, 8}) && !pi[a] && t.near[a].size() < 4)
      for (const Neighbour& b : t.near[a])
        if (pi[b.atom]) t.hybrid[a] = 2;
  for (int a = 0; a < n; ++a)
    for (const Neighbour& b : t.near[a])
      if (one_of(t.hybrid[a], {1, 2}) && one_of(t.hybrid[b.atom], {1, 2}) && b.order < 1.9) resonant[a] = 1;

  for (int a = 0; a < n; ++a) {
    const int Z = t.Z[a], k = static_cast<int>(t.all[a].size());
    const std::string s = Z >= 1 && Z <= 103 ? symbol(Z) : "";
    double valence = 0;
    for (const Neighbour& b : t.all[a]) valence += b.order;
    std::string name;
    if (Z == 1) name = k > 1 ? "H_b" : "H_";
    if (Z == 5) name = k > 3 ? "B_3" : "B_2", t.hybrid[a] = k > 3 ? 3 : 2;
    if (one_of(Z, {6, 7, 8})) {
      bool r = resonant[a];
      for (const Neighbour& b : t.near[a]) r = r || (b.order > kMultiple && resonant[b.atom]);
      name = s + "_" + (t.hybrid[a] == 1 ? "1" : t.hybrid[a] == 3 ? "3" : r ? "R" : "2");
    }
    if (Z == 15) name = k > 3 || valence > 3.5 ? "P_3+5" : "P_3+3";
    if (Z == 16) {
      const bool aromatic = k == 2 && t.all[a][0].order > kMultiple && t.all[a][1].order > kMultiple && valence < 3.5;
      if (aromatic || (k < 3 && valence > kMultiple * k)) name = aromatic ? "S_R" : "S_2", t.hybrid[a] = 2;
      else name = k > 3 || valence > 4.5 ? "S_3+6" : k == 3 || valence > 2.5 ? "S_3+4" : "S_3+2";
    }
    if (Z == 74) name = k > 4 ? "W_6+6" : "W_3+6";
    if (one_of(Z, {22, 26, 42, 75})) name = s + (k > 4 ? "6" : "3") + (Z == 22 ? "+4" : Z == 26 ? "+2" : Z == 42 ? "+6" : k > 4 ? "+5" : "+7");
    if (!name.empty()) t.type[a] = find_type(name);
    else  // one type for the element: its symbol, then a digit, "_" or nothing
      for (const Type& p : kTypes)
        if (!s.empty() && std::string(p.name).rfind(s, 0) == 0 && !std::islower(static_cast<unsigned char>(p.name[s.size()]))) t.type[a] = &p;
    if (!t.type[a])
      throw std::invalid_argument("UFF: no parameters for atom " + std::to_string(a + 1) + " (" + (s.empty() ? "Z = " + std::to_string(Z) : s) + ")");
    if (t.hybrid[a] == 0 && one_of(Z, {13, 14, 15, 16, 31, 32, 33, 34, 49, 50, 51, 52, 81, 82, 83, 84})) t.hybrid[a] = 3;
    if (k > 4 && t.near[a].size() > 4) t.hybrid[a] = 0;
  }
  return t;
}

/// Eqs 2 to 4, angstrom
double rest_length(const Type& a, const Type& b, double order) {
  const double d = std::sqrt(a.X) - std::sqrt(b.X);
  return (a.r + b.r) * (1 - 0.1332 * std::log(order)) - a.r * b.r * d * d / (a.X * a.r + b.X * b.r);
}

struct Stretch {
  int a, b;
  double r, k;
};
struct Bend {  // about b. n = 0: K (C0 + C1 cos theta + C2 cos 2 theta), eq 11; else eq 10
  int a, b, c, n;
  double K, C0, C1, C2;
};
struct Twist {  // eq 15
  int a, b, c, d, n;
  double K, sign;
};
struct Inversion {  // of d against the plane of a (the centre), b, c, eq 18
  int a, b, c, d;
  double K, C0, C1, C2;
};
struct Pair {
  int a, b;
  double x, D;
};

using V3 = std::array<double, 3>;
V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V3 cross(const V3& a, const V3& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

struct Field {
  std::vector<int> Z;
  std::vector<Stretch> stretches;
  std::vector<Bend> bends;
  std::vector<Twist> twists;
  std::vector<Inversion> inversions;
  std::vector<Pair> pairs;

  EnergyGradient operator()(const Molecule& m) const {
    const std::size_t n = Z.size();
    bool same = m.atoms.size() == n;
    for (std::size_t i = 0; same && i < n; ++i) same = m.atoms[i].Z == Z[i];
    if (!same) throw std::invalid_argument("UFF: made for other atoms than those of this molecule");
    EnergyGradient e{0, Matrix(n, 3)};
    auto at = [&](int i) -> const V3& { return m.atoms[i].position; };
    auto add = [&](int i, const V3& v, double s) {
      for (int k = 0; k < 3; ++k) e.gradient(i, k) += s * v[k];
    };
    for (const Stretch& s : stretches) {
      const V3 d = sub(at(s.a), at(s.b));
      const double r = std::sqrt(dot(d, d)), f = s.k * (r - s.r);
      e.energy += 0.5 * f * (r - s.r);
      add(s.a, d, f / r), add(s.b, d, -f / r);
    }
    std::vector<double> x(12), row(12);
    auto internal = [&](const Ic& ic, std::initializer_list<int> atoms) {  // its value; the derivative into row
      std::size_t k = 0;
      for (int i : atoms)
        for (int c = 0; c < 3; ++c) x[k++] = at(i)[c];
      std::fill(row.begin(), row.end(), 0.0);
      opt::ic_derivative(ic, x, row.data());
      return opt::ic_value(ic, x);
    };
    auto chain = [&](std::initializer_list<int> atoms, double f) {
      std::size_t k = 0;
      for (int i : atoms)
        for (int c = 0; c < 3; ++c) e.gradient(i, c) += f * row[k++];
    };
    for (const Bend& b : bends) {
      const double q = internal({IcType::Angle, 0, 1, 2}, {b.a, b.b, b.c}), c = std::cos(b.n * q), s = std::sin(b.n * q);
      double f = 0;
      if (b.n == 0) {
        e.energy += b.K * (b.C0 + b.C1 * std::cos(q) + b.C2 * std::cos(2 * q));
        f = -b.K * (b.C1 * std::sin(q) + 2 * b.C2 * std::sin(2 * q));
      } else if (b.n == 1) {
        e.energy += b.K * (1 + c), f = -b.K * s;
      } else {
        // eq 10 has another minimum at 0, where a rough drawing would leave two atoms on each other: below the maximum at pi / n it
        // goes on rising
        const bool below = q < kPi / b.n;
        e.energy += b.K / (b.n * b.n) * (below ? 3 + c : 1 - c), f = (below ? -b.K : b.K) / b.n * s;
      }
      chain({b.a, b.b, b.c}, f);
    }
    for (const Twist& t : twists) {
      const V3 u = sub(at(t.a), at(t.b)), v = sub(at(t.c), at(t.b)), w = sub(at(t.d), at(t.c)), A = cross(u, v), B = cross(w, v);
      // not defined where an angle is within 1 degree of 0 or 180
      if (dot(A, A) < 4e-4 * dot(u, u) * dot(v, v) || dot(B, B) < 4e-4 * dot(w, w) * dot(v, v)) continue;
      const double q = internal({IcType::Dihedral, 0, 1, 2, 3}, {t.a, t.b, t.c, t.d});
      e.energy += t.K * (1 - t.sign * std::cos(t.n * q));
      chain({t.a, t.b, t.c, t.d}, t.K * t.sign * t.n * std::sin(t.n * q));
    }
    for (const Inversion& i : inversions) {  // sin omega = N.l / (|N| |l|), N the normal of the plane
      const V3 j = sub(at(i.b), at(i.a)), k = sub(at(i.c), at(i.a)), l = sub(at(i.d), at(i.a)), N = cross(j, k);
      const double ln = std::sqrt(dot(N, N)), ll = std::sqrt(dot(l, l));
      if (ln < 1e-8 * ll) continue;
      const double s = dot(N, l) / (ln * ll), c = std::sqrt(std::max(1 - s * s, 1e-12));
      e.energy += i.K * (i.C0 + i.C1 * c + i.C2 * (1 - 2 * s * s));
      const double f = -i.K * s * (i.C1 / c + 4 * i.C2);
      V3 dl, dN;
      for (int x3 = 0; x3 < 3; ++x3) dl[x3] = (N[x3] / ln - s * l[x3] / ll) / ll, dN[x3] = (l[x3] / ll - s * N[x3] / ln) / ln;
      const V3 dj = cross(k, dN), dk = cross(dN, j);
      add(i.b, dj, f), add(i.c, dk, f), add(i.d, dl, f);
      add(i.a, dj, -f), add(i.a, dk, -f), add(i.a, dl, -f);
    }
    for (const Pair& p : pairs) {
      const V3 d = sub(at(p.a), at(p.b));
      // below half the van der Waals distance, where only a rough drawing gets, a straight line instead of the twelfth power
      const double r = std::max(std::sqrt(dot(d, d)), 1e-10), in = std::max(r, 0.5 * p.x), s6 = std::pow(p.x / in, 6);
      const double f = -12 * p.D / in * (s6 * s6 - s6);
      e.energy += p.D * (s6 * s6 - 2 * s6) + f * (r - in);
      add(p.a, d, f / r), add(p.b, d, -f / r);
    }
    return e;
  }
};

void add_bends(Field& f, const Typed& t, int b, const std::vector<double>& x) {
  const std::vector<Neighbour>& nb = t.all[b];
  const int k = static_cast<int>(nb.size()), Z = t.Z[b];
  if (k < 2 || k > 6) return;  // above six the van der Waals repulsion of the neighbours places them
  struct Angle {
    int p, q;
    double value;
  };
  std::vector<Angle> angles;
  for (int p = 0; p < k; ++p)
    for (int q = p + 1; q < k; ++q) angles.push_back({p, q, opt::ic_value({IcType::Angle, nb[p].atom, b, nb[q].atom}, x) / kDegree});
  std::sort(angles.begin(), angles.end(), [](const Angle& u, const Angle& v) { return u.value > v.value; });
  const double table = t.type[b]->theta, theta = table == 90 || table == 180 ? (one_of(Z, {83, 84}) ? 90 : 109.47) : table;
  int n = 0;
  if ((is_metal(Z) || t.hybrid[b] == 1) && k == 2) n = 1;
  else if (is_metal(Z) && k == 4) n = angles[0].value + angles[1].value > 290 ? 4 : 0;  // 360 in a square, 219 in a tetrahedron
  else if (k > 4 || (table == 90 && !one_of(Z, {83, 84})) || (table == 180 && k == 2)) n = 4;
  else if (table == 120 || (t.hybrid[b] == 2 && k == 3)) n = 3;
  const bool bipyramid = t.near[b].size() == 5 && k == 5 && angles[0].value - angles[1].value > 30;
  for (const Angle& g : angles) {
    const Neighbour &a = nb[g.p], &c = nb[g.q];
    if (t.side_on(a.atom, b) || t.side_on(c.atom, b)) continue;
    int m = n;
    double t0 = theta;
    if (bipyramid) {  // the widest angle is the axis
      const bool ap = g.p == angles[0].p || g.p == angles[0].q, aq = g.q == angles[0].p || g.q == angles[0].q;
      m = ap && aq ? 1 : ap || aq ? 0 : 3, t0 = 90;
    }
    if (m) t0 = m == 1 ? 180 : m == 3 ? 120 : 90;
    // an sp2 atom of a three-membered ring: three angles of 120 degrees turn its substituent into the ring (as RDKit, not in the paper)
    const auto in_ring = [&](int e) {
      return !is_metal(t.Z[e]) && std::any_of(t.near[b].begin(), t.near[b].end(),
                                              [&](const Neighbour& o) { return !is_metal(t.Z[o.atom]) && t.bonded(o.atom, e); });
    };
    if (m == 3 && (in_ring(a.atom) || in_ring(c.atom))) m = 0, t0 = in_ring(a.atom) && in_ring(c.atom) ? 60 : 150;
    const double cos0 = std::cos(t0 * kDegree), sin2 = 1 - cos0 * cos0;
    const double ra = rest_length(*t.type[a.atom], *t.type[b], a.order), rc = rest_length(*t.type[b], *t.type[c.atom], c.order);
    const double r2 = ra * ra + rc * rc - 2 * ra * rc * cos0;
    const double K = 664.12 * t.type[a.atom]->Z * t.type[c.atom]->Z / std::pow(r2, 2.5) * (3 * ra * rc * sin2 - r2 * cos0) * kKcal;  // eq 13
    const double C2 = m ? 0 : 1 / (4 * sin2), C1 = -4 * C2 * cos0, C0 = C2 * (2 * cos0 * cos0 + 1);  // eq 12
    f.bends.push_back({a.atom, b, c.atom, m, K, C0, C1, C2});
  }
}

void add_twists(Field& f, const Typed& t, int b, const Neighbour& c) {
  const int hb = t.hybrid[b], hc = t.hybrid[c.atom];
  if (hb < 2 || hc < 2) return;
  const Type &B = *t.type[b], &C = *t.type[c.atom];
  const bool single = std::abs(c.order - 1) < 0.1, ob = group16(t.Z[b]), oc = group16(t.Z[c.atom]);
  const double Vpi = std::max(0.0, 5 * std::sqrt(B.U * C.U) * (1 + 4.18 * std::log(c.order)));  // eq 17
  const std::size_t first = f.twists.size();
  for (const Neighbour& a : t.near[b])
    for (const Neighbour& d : t.near[c.atom]) {
      if (a.atom == c.atom || d.atom == b || a.atom == d.atom) continue;
      double V = 1, sign = 1;
      int n = 6;
      if (hb == 2 && hc == 2) V = Vpi, n = 2;
      else if (hb == 3 && hc == 3) {
        V = std::sqrt(B.V * C.V), n = 3, sign = -1;  // eq 16
        if (single && ob && oc) V = std::sqrt((t.Z[b] == 8 ? 2 : 6.8) * (t.Z[c.atom] == 8 ? 2 : 6.8)), n = 2;
      } else if (single && (hb == 3 ? ob && !oc : oc && !ob)) V = Vpi, n = 2, sign = -1;
      else if (single && t.hybrid[hb == 2 ? a.atom : d.atom] == 2) V = 2, n = 3, sign = -1;  // propene
      f.twists.push_back({a.atom, b, c.atom, d.atom, n, 0.5 * V * kKcal, sign});
    }
  for (std::size_t i = first; i < f.twists.size(); ++i) f.twists[i].K /= static_cast<double>(f.twists.size() - first);
}

void add_inversions(Field& f, const Typed& t, int a) {
  const std::vector<Neighbour>& nb = t.near[a];
  const int Z = t.Z[a];
  if (nb.size() != 3) return;
  double K = 6, C0 = 1, C1 = -1, C2 = 0;
  if (one_of(Z, {6, 7, 8}) && t.hybrid[a] == 2) {  // the paper has it for C alone; N and O as in RDKit
    for (const Neighbour& b : nb)
      if (Z == 6 && t.Z[b.atom] == 8 && b.order > kMultiple) K = 50;
  } else if (one_of(Z, {15, 33, 51, 83}) && t.all[a].size() == 3) {  // minimum at the hydride's angle, 22 kcal/mol at the plane
    const double w = std::acos(std::abs(std::cos(t.type[a]->theta * kDegree) / std::cos(0.5 * t.type[a]->theta * kDegree)));
    C2 = 1, C1 = -4 * std::cos(w), C0 = -(C1 * std::cos(w) + C2 * std::cos(2 * w)), K = 22 / (C0 + C1 + C2);
  } else return;
  for (int d = 0; d < 3; ++d) f.inversions.push_back({a, nb[(d + 1) % 3].atom, nb[(d + 2) % 3].atom, nb[d].atom, K / 3 * kKcal, C0, C1, C2});
}

}  // namespace

std::vector<Bond> parse_bonds(const std::string& text) {
  std::string s = text;
  std::replace_if(s.begin(), s.end(), [](char c) { return c == ',' || c == ';'; }, ' ');
  std::istringstream in(s);
  std::vector<Bond> bonds;
  for (std::string word; in >> word;) {
    std::istringstream w(word);
    Bond b{0, 0};
    char dash = 0, colon = ':';
    if (!(w >> b.a >> dash >> b.b) || dash != '-' || (w >> colon && (colon != ':' || !(w >> b.order))) || !(w >> std::ws).eof() ||
        b.a < 1 || b.b < 1 || !(b.order > 0))
      throw std::invalid_argument("bonds must be pairs of atom numbers from 1 with a bond order, as \"1-2:1, 2-3:1.5\", not \"" + word + "\"");
    --b.a, --b.b;
    bonds.push_back(b);
  }
  return bonds;
}

std::vector<Bond> guess_bonds(const Molecule& mol) {
  const int n = static_cast<int>(mol.atoms.size());
  std::vector<Bond> bonds;
  std::vector<double> ratio;
  std::vector<int> count(n, 0);
  for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b) {
      const V3 d = sub(mol.atoms[a].position, mol.atoms[b].position);
      const double q = std::sqrt(dot(d, d)) / (opt::covalent_radius(mol.atoms[a].Z) + opt::covalent_radius(mol.atoms[b].Z));
      if (q < 1.3) bonds.push_back({a, b}), ratio.push_back(q), ++count[a], ++count[b];
    }
  for (std::size_t i = 0; i < bonds.size(); ++i) {
    const int a = bonds[i].a, b = bonds[i].b, Za = mol.atoms[a].Z, Zb = mol.atoms[b].Z;
    auto open = [&](int k, int Z) { return one_of(Z, {6, 7}) ? count[k] < 4 : Z == 8 && count[k] == 1; };
    auto end = [&](int k, int Z) { return one_of(Z, {8, 16}) && count[k] == 1; };
    if (open(a, Za) && open(b, Zb)) bonds[i].order = ratio[i] < 0.835 ? 3 : ratio[i] < 0.90 ? 2 : ratio[i] < 0.955 ? 1.5 : 1;
    else if (one_of(Za, {6, 8, 15, 16}) && one_of(Zb, {6, 8, 15, 16}) && (one_of(Za, {15, 16}) || one_of(Zb, {15, 16})) &&
             (end(a, Za) || end(b, Zb)) && ratio[i] < 0.95)
      bonds[i].order = 2;
  }
  return bonds;
}

std::vector<std::string> uff_types(const Molecule& mol, const std::vector<Bond>& bonds) {
  std::vector<std::string> names;
  for (const Type* t : type_atoms(mol, bonds).type) names.push_back(t->name);
  return names;
}

EnergyGradientFunction uff(const Molecule& mol, const std::vector<Bond>& bonds, int terms) {
  const Typed t = type_atoms(mol, bonds);
  const int n = static_cast<int>(mol.atoms.size());
  std::vector<double> x;
  for (const auto& a : mol.atoms) x.insert(x.end(), a.position.begin(), a.position.end());
  Field f;
  f.Z = t.Z;
  std::vector<char> near(static_cast<std::size_t>(n) * n, 0);
  auto mark = [&](int a, int b) { near[static_cast<std::size_t>(a) * n + b] = near[static_cast<std::size_t>(b) * n + a] = 1; };
  for (const Bond& b : bonds) {
    const Type &A = *t.type[b.a], &B = *t.type[b.b];
    const double r = rest_length(A, B, b.order);
    f.stretches.push_back({b.a, b.b, r * kAngstrom, 664.12 * A.Z * B.Z / (r * r * r) * kKcal / (kAngstrom * kAngstrom)});  // eq 6
    mark(b.a, b.b);
    add_twists(f, t, b.a, {b.b, b.order});
  }
  for (int a = 0; a < n; ++a) add_bends(f, t, a, x), add_inversions(f, t, a);
  for (const Bend& b : f.bends) mark(b.a, b.c);
  for (int a = 0; a < n; ++a)
    for (int b = a + 1; b < n; ++b)
      if (!near[static_cast<std::size_t>(a) * n + b])
        f.pairs.push_back({a, b, std::sqrt(t.type[a]->x * t.type[b]->x) * kAngstrom, std::sqrt(t.type[a]->D * t.type[b]->D) * kKcal});  // eqs 21b, 22
  if (!(terms & UffBond)) f.stretches.clear();
  if (!(terms & UffAngle)) f.bends.clear();
  if (!(terms & UffTorsion)) f.twists.clear();
  if (!(terms & UffInversion)) f.inversions.clear();
  if (!(terms & UffVdw)) f.pairs.clear();
  return f;
}

OptOptions uff_options() {
  OptOptions oo;
  // 0.006 kcal/mol, 0.6 and 1.2 kcal/mol/angstrom, 0.03 and 0.05 angstrom: a turn about a soft bond is a long way for little energy
  oo.convergence = {1e-5, 5e-4, 1e-3, 0.05, 0.1};
  oo.coordinates = OptCoordinates::Cartesian;
  oo.max_steps = 2000;
  return oo;
}

OptResult optimize_uff(const Molecule& start, const std::vector<Bond>& bonds, const OptOptions& oo) {
  const EnergyGradientFunction f = uff(start, bonds);
  const int n3 = 3 * static_cast<int>(start.atoms.size());
  const double size = std::sqrt(n3 / 27.0);  // the trust radius is one of all coordinates; nine atoms keep that of oo
  OptOptions o = oo;
  o.trust = std::max(o.trust * size, o.trust_min), o.trust_max = std::max(o.trust_max * size, o.trust);
  const double least = 0.1 * o.trust;
  OptResult all;
  o.on_step = [&](const OptStep& s) {
    if (s.step == 0 && !all.trajectory.empty()) return;  // the last geometry of the round before
    all.trajectory.push_back(s);
    all.trajectory.back().step = all.evaluations++;
    if (oo.on_step) oo.on_step(all.trajectory.back());
  };
  Molecule m = start;
  std::mt19937 random(1);  // a flat or linear drawing has no force out of its plane or line; the same numbers in every run
  for (auto& a : m.atoms)
    for (double& v : a.position) v += 0.02 * (random() / 4294967296.0 - 0.5);
  OptResult r;
  do {  // an evaluation costs far less than a step: a new Hessian by differences every few steps
    Matrix H(n3, n3);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n3; ++i) {
      constexpr double h = 1e-3;
      Molecule p = m;
      p.atoms[i / 3].position[i % 3] += h;
      const EnergyGradient up = f(p);
      p.atoms[i / 3].position[i % 3] -= 2 * h;
      const EnergyGradient down = f(p);
      for (int j = 0; j < n3; ++j) H(i, j) = (up.gradient.a[j] - down.gradient.a[j]) / (2 * h);
    }
    std::vector<double> w;
    const Matrix V = la::eigh(H, w);
    Matrix A = V;
    for (int i = 0; i < n3; ++i)
      for (int k = 0; k < n3; ++k) A(i, k) *= std::max(std::abs(w[k]), 1e-4);  // downhill along every direction
    o.hessian = la::gemm(A, false, V, true);
    o.max_steps = std::min(kRound, oo.max_steps - all.evaluations + (all.evaluations > 0));
    r = optimize(m, f, o);
    m = r.molecule;
    o.trust = std::clamp(r.trajectory.back().trust, least, o.trust_max);
  } while (!r.converged && all.evaluations < oo.max_steps);
  r.trajectory = std::move(all.trajectory), r.evaluations = all.evaluations;
  return r;
}

}  // namespace dusk
