// Unrelaxed CCSD(T) one-particle density (CCOptions::triples_density) against pyscf and against a finite difference
// of the CCSD(T) energy. References and tolerances: tests/ref/README.md, tools/gen_cc_t_refs.py (written before the
// implementation). Definition: tools/gen_cc_t_refs.py docstring and include/dusk/cc.hpp.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "doctest.h"

#include <bite/drivers.hpp>

#include "common.hpp"
#include "core/linalg.hpp"
#include "dusk/cc.hpp"
#include "post/cc_internal.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

// tolerances of tests/ref/README.md, fixed with the reference file
constexpr double kEnergyTol = 1e-7;  // Eh, CCSD and (T) against pyscf
constexpr double kDipoleTol = 1e-6;  // a.u., against pyscf
constexpr double kOccTol = 1e-6;     // natural occupation numbers and MO-basis density elements against pyscf
constexpr double kTraceTol = 1e-9;   // electron count
constexpr double kSymmTol = 1e-12;   // density symmetry
constexpr double kFdTol = 1e-6;      // a.u., Tr(D V) against the finite-difference dE/dx of H + x V at fixed orbitals

struct Ref {
  const char* mol;
  const char* basis;
  int nfc;
  double e_hf, e_ccsd, e_t;
  std::array<double, 3> mu;
  std::vector<double> occ_a, occ_b, abs_mo;
};
const std::vector<Ref>& refs() {
  static const std::vector<Ref> r = {
#include "ref/cc_t_density.inc"
  };
  return r;
}
const Ref& ref(const std::string& mol, const std::string& basis, int nfc) {
  for (const Ref& r : refs())
    if (mol == r.mol && basis == r.basis && nfc == r.nfc) return r;
  throw std::runtime_error("no CCSD(T) density reference for " + mol + " " + basis);
}

Options conv(bool uhf) {
  Options o = tight(uhf);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  return o;
}

// one converged SCF, kept for the several cc runs on it (stable addresses: SCF refers to the basis)
struct Sys {
  std::string name, basis_name;
  Molecule mol;
  bite::Basis basis;
  SCF scf;
  Result hf;
  Sys(const std::string& nm, const std::string& bs, Molecule m, bool uhf)
      : name(nm), basis_name(bs), mol(std::move(m)), basis(load_basis(mol, bs.c_str())), scf(mol, basis, conv(uhf)), hf(scf.run()) {
    REQUIRE(hf.converged);
  }
};
Sys& water_svp() {
  static const std::unique_ptr<Sys> s(new Sys("water", "def2-svp", read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/water.xyz", 0, 1), false));
  return *s;
}
Sys& oh_svp() {
  static const std::unique_ptr<Sys> s(new Sys("oh", "def2-svp", make_mol({{8, {0, 0, 0}}, {1, {0, 0, 0.9697}}}, 0, 2), true));
  return *s;
}

// AO matrix of the position operator component x (origin 0)
Matrix position(const bite::Basis& b, int x) {
  const std::size_t n = b.nbf();
  const auto m = bite::multipole(b, {0, 0, 0}, 1);
  Matrix M(n, n);
  std::copy(m.begin() + x * n * n, m.begin() + (x + 1) * n * n, M.a.begin());
  return M;
}

// largest deviations from pyscf, collected over the cases of one process and printed per case
void compare(Sys& sys, int nfc) {
  const Ref& rf = ref(sys.name, sys.basis_name, nfc);
  const CCResult r = cc(sys.scf, sys.hf, {.frozen_core = nfc, .triples_density = true});
  const Wavefunction& w = sys.hf.wfn;
  const std::size_t nbf = sys.basis.nbf();
  std::printf("cc PRINT CCSD(T) density %s %s, %d frozen (%d amplitude, %d Lambda iterations)\n", rf.mol, rf.basis, nfc, r.iterations,
              r.iterations_lambda);
  std::printf("cc PRINT   E_HF %.10f (diff %.2e)  E_CCSD,c %.10f (diff %.2e)  E_(T) %.10f (diff %.2e)\n", r.e_hf, r.e_hf - rf.e_hf,
              r.e_ccsd_corr, r.e_ccsd_corr - rf.e_ccsd, r.e_triples, r.e_triples - rf.e_t);
  CHECK(std::abs(r.e_hf - rf.e_hf) < kEnergyTol);
  CHECK(std::abs(r.e_ccsd_corr - rf.e_ccsd) < kEnergyTol);
  CHECK(std::abs(r.e_triples - rf.e_t) < kEnergyTol);
  CHECK(std::abs(r.e_total - (r.e_hf + r.e_ccsd_corr + r.e_triples)) < 1e-12);

  double dmu = 0;
  for (int x = 0; x < 3; ++x) {
    const Matrix M = position(sys.basis, x);
    double mu = 0;
    for (int s = 0; s < 2; ++s) mu -= la::dot(r.D[s], M);
    for (const auto& a : sys.mol.atoms) mu += a.Z * a.position[x];
    std::printf("cc PRINT   dipole[%d] %.10f  pyscf %.10f  diff %.2e\n", x, mu, rf.mu[x], mu - rf.mu[x]);
    dmu = std::max(dmu, std::abs(mu - rf.mu[x]));
  }
  CHECK(dmu < kDipoleTol);

  const Matrix& S = sys.scf.overlap();
  for (int s = 0; s < 2; ++s) {
    const Matrix& D = r.D[s];
    REQUIRE(D.rows == nbf);
    double asym = 0;
    for (std::size_t i = 0; i < nbf; ++i)
      for (std::size_t j = 0; j < i; ++j) asym = std::max(asym, std::abs(D(i, j) - D(j, i)));
    const double tr = la::dot(D, S);
    const int ne = s == 0 ? w.nalpha : w.nbeta;
    // MO basis: gamma = C^T S D S C
    const Matrix SC = la::gemm(S, false, w.C[w.unrestricted ? s : 0], false);
    const Matrix G = la::gemm(la::gemm(SC, true, D, false), false, SC, false);
    std::vector<double> occ;
    la::eigh(G, occ);
    const std::vector<double>& ro = s == 0 ? rf.occ_a : rf.occ_b;
    REQUIRE(occ.size() == ro.size());
    double docc = 0, dmo = 0;
    for (std::size_t k = 0; k < occ.size(); ++k) docc = std::max(docc, std::abs(occ[k] - ro[k]));
    CHECK(docc < kOccTol);
    if (s == 0 && !rf.abs_mo.empty()) {
      REQUIRE(rf.abs_mo.size() == G.size());
      for (std::size_t k = 0; k < G.size(); ++k) dmo = std::max(dmo, std::abs(std::abs(G.a[k]) - rf.abs_mo[k]));
      CHECK(dmo < kOccTol);
    }
    std::printf("cc PRINT   spin %d: asymmetry %.2e, trace - N %.2e, max occupation diff %.2e, max |gamma_MO| diff %.2e%s\n", s, asym, tr - ne,
                docc, dmo, s == 0 && !rf.abs_mo.empty() ? "" : " (not compared)");
    CHECK(asym < kSymmTol);
    CHECK(std::abs(tr - ne) < kTraceTol);
  }
}

// AO matrix of an operator whose alpha MO matrix couples only active occupied with active occupied and virtual with
// virtual orbitals (off-diagonal elements in [-0.2, 0.2], fixed pseudo-random; nothing on the diagonal, nothing between
// occupied and virtual or with the frozen core): V_AO = S C V_MO C^T S. Such a V is what separates the (T) densities
// of issue #46: the canonical (T) formula does not see it at all.
Matrix oo_vv_coupling(Sys& sys, int nfc) {
  const Wavefunction& w = sys.hf.wfn;
  const std::size_t n = w.nmo, nocc = w.nalpha;
  // The sign of each eigenvector is arbitrary and differs between LAPACK builds; a V fixed in the MO basis would then be
  // a different operator on each platform (CI Linux saw a (T)-definition gap of 6.3e-6 where Windows and macOS saw more).
  // Fix the phase: the largest AO coefficient of each orbital is positive.
  Matrix C = w.C[0];
  for (std::size_t p = 0; p < n; ++p) {
    std::size_t big = 0;
    for (std::size_t mu = 1; mu < C.rows; ++mu)
      if (std::abs(C(mu, p)) > std::abs(C(big, p)) + 1e-10) big = mu;
    if (C(big, p) < 0)
      for (std::size_t mu = 0; mu < C.rows; ++mu) C(mu, p) = -C(mu, p);
  }
  Matrix Vmo(n, n);
  for (std::size_t p = nfc; p < n; ++p)
    for (std::size_t q = nfc; q < p; ++q)
      if ((p < nocc) == (q < nocc)) Vmo(p, q) = Vmo(q, p) = 0.2 * std::sin(1.7 * double(p * n + q) + 0.3);
  const Matrix SC = la::gemm(sys.scf.overlap(), false, C, false);
  return la::gemm(la::gemm(SC, false, Vmo, false), false, SC, true);
}

// H(x) = H + x V with the orbitals of x = 0 (CCOptions::frozen_orbital_perturbation), V = z + x/2 + y/4 unless given.
// The unrelaxed densities are the derivatives of the energies at fixed orbitals: dE_CCSD(T)/dx = Tr(D_CCSD(T) V) and,
// as a control that needs no (T) code, dE_CCSD/dx = Tr(D_CCSD V). Central differences at two steps, Richardson. With
// `semicanonical` (the default definition, CCOptions::triples_semicanonical) the perturbed (T) is evaluated in the
// semicanonical basis of f + x V, otherwise with the diagonal of f + x V; each density must match its own energy, and
// Tr(D V) of the two must differ by more than `apart`. This is NOT a physical field: a field through the SCF also
// relaxes the orbitals, which the unrelaxed density does not contain.
void finite_difference(Sys& sys, int nfc, bool ccsd_control, const Matrix* Vgiven = nullptr, bool semicanonical = true,
                       double apart = 0, double h = 4e-3) {
  Matrix V = position(sys.basis, 2);
  la::axpy(V, 0.5, position(sys.basis, 0));
  la::axpy(V, 0.25, position(sys.basis, 1));
  if (Vgiven) V = *Vgiven;
  CCOptions tight_cc{.frozen_core = nfc, .conv_energy = 1e-13, .conv_residual = 1e-11};
  tight_cc.triples_semicanonical = semicanonical;
  auto expect = [&](const CCResult& r) { return la::dot(r.D[0], V) + la::dot(r.D[1], V); };
  CCOptions od = tight_cc;
  od.triples_density = true;
  const double an_t = expect(cc(sys.scf, sys.hf, od));
  if (apart > 0) {
    od.triples_semicanonical = !semicanonical;
    const double other = expect(cc(sys.scf, sys.hf, od));
    std::printf("cc PRINT   Tr(D V) of the %s (T) density %.10f, of the other definition %.10f, diff %.2e\n",
                semicanonical ? "invariant" : "canonical-formula", an_t, other, an_t - other);
    CHECK(std::abs(an_t - other) > apart);
  }
  auto energies = [&](double x) {
    Matrix xV = V;
    for (double& e : xV.a) e *= x;
    CCOptions o = tight_cc;
    o.density = false;
    o.frozen_orbital_perturbation = &xV;
    const CCResult r = cc(sys.scf, sys.hf, o);
    return std::array<double, 2>{r.e_ccsd, r.e_total};
  };
  const auto p1 = energies(h), m1 = energies(-h), p2 = energies(h / 2), m2 = energies(-h / 2);
  double fd[2];
  for (int k = 0; k < 2; ++k) {
    const double d1 = (p1[k] - m1[k]) / (2 * h), d2 = (p2[k] - m2[k]) / h;
    fd[k] = (4 * d2 - d1) / 3;
    std::printf("cc PRINT CCSD(T) density FD %s %d frozen, %s (T) %s: FD(h=%.0e) %.10f, FD(h/2) %.10f, Richardson %.10f\n", sys.name.c_str(),
                nfc, semicanonical ? "semicanonical" : "diagonal", k == 0 ? "E_CCSD" : "E_CCSD(T)", h, d1, d2, fd[k]);
  }
  std::printf("cc PRINT   Tr(D_CCSD(T) V) %.10f, dE_CCSD(T)/dx %.10f, diff %.2e; (T) part of the derivative %.3e\n", an_t, fd[1], an_t - fd[1],
              fd[1] - fd[0]);
  CHECK(std::abs(an_t - fd[1]) < kFdTol);
  CHECK(std::abs(fd[1] - fd[0]) > (Vgiven ? 10 : 100) * kFdTol);  // the (T) part is far above the tolerance: the check sees it
  if (ccsd_control) {
    const double an = expect(cc(sys.scf, sys.hf, tight_cc));
    std::printf("cc PRINT   Tr(D_CCSD V) %.10f, dE_CCSD/dx %.10f, diff %.2e\n", an, fd[0], an - fd[0]);
    CHECK(std::abs(an - fd[0]) < kFdTol);
  }
}

// spin-summed natural occupations of an RHF CCSD(T) density, descending
std::vector<double> occupations(Sys& sys, const CCResult& r) {
  const Matrix SC = la::gemm(sys.scf.overlap(), false, sys.hf.wfn.C[0], false);
  Matrix G = la::gemm(la::gemm(SC, true, r.D[0], false), false, SC, false);
  la::axpy(G, 1.0, la::gemm(la::gemm(SC, true, r.D[1], false), false, SC, false));
  std::vector<double> occ;
  la::eigh(G, occ);
  std::reverse(occ.begin(), occ.end());
  return occ;
}

}  // namespace

// Issue #46. NoSpherA2's water (tests/ccsd_water) in cc-pVDZ, all electrons: the default (orbital-invariant) CCSD(T)
// density against pyscf for_grad=True (cc_t_density.inc) and against ORCA 6.1 AUTOCI-CCSD(T)'s unrelaxed density
// (cc_t_orca_autoci.inc, natural occupations from tools/check_cc_t_invariance.py; pyscf and ORCA agree to 5.8e-7).
// The canonical-formula density (triples_semicanonical = false) must be off ORCA by far more (1.05e-4 in pyscf).
TEST_CASE("cc: triples density water cc-pVDZ against pyscf and ORCA AUTOCI") {
  constexpr double kOrcaOccTol = 1e-5;  // fixed before the run: ORCA's own convergence (TightSCF), pyscf-ORCA 5.8e-7
  static const std::vector<double> orca =
#include "ref/cc_t_orca_autoci.inc"
      ;
  Sys s("water_orca", "cc-pvdz", read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/water_orca.xyz", 0, 1), false);
  compare(s, 0);
  for (bool semicanonical : {true, false}) {
    const CCResult r = cc(s.scf, s.hf, {.triples_density = true, .triples_semicanonical = semicanonical});
    const std::vector<double> occ = occupations(s, r);
    REQUIRE(occ.size() == orca.size());
    std::size_t worst = 0;
    for (std::size_t k = 0; k < occ.size(); ++k)
      if (std::abs(occ[k] - orca[k]) > std::abs(occ[worst] - orca[worst])) worst = k;
    const double d = std::abs(occ[worst] - orca[worst]);
    std::printf("cc PRINT triples density %s vs ORCA AUTOCI: max occupation diff %.2e (orbital %zu: %.6e vs %.6e); smallest %.4e vs %.4e\n",
                semicanonical ? "invariant (default)" : "canonical formula", d, worst + 1, occ[worst], orca[worst], occ.back(), orca.back());
    if (semicanonical)
      CHECK(d < kOrcaOccTol);
    else
      CHECK(d > 5 * kOrcaOccTol);
  }
}

// V couples only occupied-occupied and virtual-virtual orbitals: the finite difference with the (T) of the
// semicanonical basis of f + x V is Tr(D V) of the default density, and differs from the canonical-formula density's.
// RHF water, where V is oo/vv-only in both spins. (Tried on UHF OH frozen core with an O(1) alpha-orbital V, which
// also couples beta occupied and virtual orbitals: both definitions missed their own finite difference by the same
// 7.6e-6 at h = 1e-4 while FD(h) and FD(h/2) of the (T) energy differed by 1.7e-4, i.e. E(x) far from linear there;
// the position-operator case of OH below agrees to 3e-9.)
TEST_CASE("cc: triples density water RHF is the derivative of the semicanonical (T) for an oo/vv coupling") {
  const Matrix V = oo_vv_coupling(water_svp(), 0);
  finite_difference(water_svp(), 0, false, &V, true, 10 * kFdTol, 1e-3);
}

// The old definition (triples_semicanonical = false) stays consistent with its own energy: the canonical formula with
// the diagonal of f + x V.
TEST_CASE("cc: triples density canonical formula is the derivative of the diagonal (T)") {
  const Matrix V = oo_vv_coupling(water_svp(), 0);
  finite_difference(water_svp(), 0, false, &V, false, 10 * kFdTol, 1e-3);
}

// The occupied block of the invariant (T) density reads t and z of every triple kept from the energy loop, or recomputes
// them when they do not fit what memory_mb leaves (TriplesGrad::keep_bytes, set in cc()): both routes give the same
// density and energy to rounding. memory_mb at half of what the kept triples need forces the recomputation
// (CCResult::triples_kept says which ran) and stays far above the AO route of the MO integrals (three nbf^4 at most),
// so the integrals are the same in both runs. The spin-orbital route (spin_adapted = false: water RHF takes the
// closed-shell one by default, whose keep rule the next test checks on made-up inputs).
TEST_CASE("cc: triples density with the triples kept equals the recomputed one") {
  constexpr double kSameTol = 1e-12;  // fixed before the run: same arithmetic up to the order of the sums
  for (Sys* s : {&water_svp(), &oh_svp()}) {
    const std::size_t nso = 2 * s->hf.wfn.nmo, o = s->hf.wfn.nalpha + s->hf.wfn.nbeta, v = nso - o;
    const double keep = 16.0 * double(o * (o - 1) * (o - 2) / 6) * double(v * v * v), nbf4 = 8.0 * std::pow(double(s->hf.wfn.nbf), 4);
    const double small_mb = 0.5 * keep / 1048576.0;
    REQUIRE(6 * nbf4 < 0.5 * keep);  // the AO route of the MO integrals with room to spare
    CCOptions so;
    so.spin_adapted = false, so.triples_density = true;
    const CCResult a = cc(s->scf, s->hf, so);
    CCResult b;
    {
      struct Restore {  // memory_mb back even if cc() throws: the systems are shared by later tests
        double& mb;
        double old;
        ~Restore() { mb = old; }
      } restore{s->scf.options().memory_mb, s->scf.options().memory_mb};
      s->scf.options().memory_mb = small_mb;
      b = cc(s->scf, s->hf, so);
    }
    CHECK(a.triples_kept);
    CHECK_FALSE(b.triples_kept);
    double dd = 0;
    for (int sp = 0; sp < 2; ++sp)
      for (std::size_t m = 0; m < a.D[sp].a.size(); ++m) dd = std::max(dd, std::abs(a.D[sp].a[m] - b.D[sp].a[m]));
    std::printf("cc PRINT triples kept / recomputed %s (memory_mb %.1f): E diff %.2e, max density diff %.2e\n", s->name.c_str(), small_mb,
                a.e_total - b.e_total, dd);
    CHECK(std::abs(a.e_total - b.e_total) < kSameTol);
    CHECK(dd < kSameTol);
  }
}

// The (T) occupied-pair block sums its v^3 index in 16 fixed chunks (sequential dgemms, added in chunk order): density
// and energy do not depend on the OpenMP thread count beyond rounding of the other threaded sums (1e-12, fixed before
// the run). RHF water (closed-shell route) and UHF OH.
TEST_CASE("cc: (T) density on one thread equals the run on several threads, RHF and UHF") {
  const int nt0 = omp_get_max_threads();
  for (Sys* s : {&water_svp(), &oh_svp()}) {
    CCOptions co;
    co.triples_density = true;
    omp_set_num_threads(1);
    const CCResult a = cc(s->scf, s->hf, co);
    omp_set_num_threads(std::max(4, nt0));
    const CCResult b = cc(s->scf, s->hf, co);
    omp_set_num_threads(nt0);
    double dd = 0;
    for (int sp = 0; sp < 2; ++sp)
      for (std::size_t m = 0; m < a.D[sp].a.size(); ++m) dd = std::max(dd, std::abs(a.D[sp].a[m] - b.D[sp].a[m]));
    std::printf("cc PRINT (T) density threads 1 vs %d %s: E diff %.2e, max density diff %.2e\n", std::max(4, nt0), s->name.c_str(),
                a.e_total - b.e_total, dd);
    CHECK(std::abs(a.e_total - b.e_total) < 1e-12);
    CHECK(dd < 1e-12);
  }
}

// The closed-shell (T) derivatives (ccdetail::triples_closed_shell_grad) on made-up inputs: the energy is quadratic in
// (t1, t2), so a central difference along a direction equals the directional derivative to rounding; the diagonal
// Fock elements by a Richardson difference. And t~, Y kept for the occupied block give the recomputed derivatives.
// (ia|jb) must be symmetric in the pairs (the derivation uses it), the rest is arbitrary. Tolerances fixed before the
// run: 1e-9 relative (quadratic), 1e-7 relative (denominators), 1e-12 (kept / recomputed, same arithmetic).
TEST_CASE("cc: closed-shell (T) derivatives are the finite differences of its energy; kept equals recomputed") {
  const std::size_t o = 4, v = 6;
  auto fill = [](tn::Tensor& t, double scale, double seed) {
    for (std::size_t m = 0; m < t.d.size(); ++m) t.d[m] = scale * std::sin(seed + 0.731 * double(m) + 0.013 * double(m * m % 97));
  };
  tn::Tensor t1 = tn::make({o, v}), t2 = tn::make({o, o, v, v}), ovvv = tn::make({o, v, v, v}), ovoo = tn::make({o, v, o, o}),
             ovov = tn::make({o, v, o, v});
  fill(t1, 0.02, 0.1), fill(t2, 0.05, 0.7), fill(ovvv, 0.3, 1.3), fill(ovoo, 0.3, 2.1), fill(ovov, 0.3, 2.9);
  for (std::size_t i = 0; i < o; ++i)  // (ia|jb) = (jb|ia)
    for (std::size_t a = 0; a < v; ++a)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t b = 0; b < v; ++b) ovov.d[((j * v + b) * o + i) * v + a] = ovov.d[((i * v + a) * o + j) * v + b];
  std::vector<double> eo = {-1.3, -0.9, -0.62, -0.41}, ev = {0.15, 0.27, 0.4, 0.66, 0.9, 1.4};
  auto energy = [&](const tn::Tensor& a1, const tn::Tensor& a2, const std::vector<double>& e_o, const std::vector<double>& e_v) {
    ccdetail::ClosedShellTriplesGrad g;
    g.fock_blocks = false;
    return ccdetail::triples_closed_shell_grad(a1, a2, ovvv, ovoo, ovov, e_o, e_v, 2, g);
  };
  ccdetail::ClosedShellTriplesGrad g;
  const double e0 = ccdetail::triples_closed_shell_grad(t1, t2, ovvv, ovoo, ovov, eo, ev, 3, g);
  REQUIRE(g.kept);
  CHECK(g.threads_used == 3);
  // directional derivative in (t1, t2)
  tn::Tensor d1 = tn::make({o, v}), d2 = tn::make({o, o, v, v});
  fill(d1, 1.0, 3.7), fill(d2, 1.0, 4.3);
  double an = 0;
  for (std::size_t m = 0; m < d1.d.size(); ++m) an += g.t1.d[m] * d1.d[m];
  for (std::size_t m = 0; m < d2.d.size(); ++m) an += g.t2.d[m] * d2.d[m];
  const double h = 1e-3;
  auto shifted = [&](double x) {
    tn::Tensor a1 = t1, a2 = t2;
    for (std::size_t m = 0; m < a1.d.size(); ++m) a1.d[m] += x * d1.d[m];
    for (std::size_t m = 0; m < a2.d.size(); ++m) a2.d[m] += x * d2.d[m];
    return energy(a1, a2, eo, ev);
  };
  const double fd = (shifted(h) - shifted(-h)) / (2 * h);
  std::printf("cc PRINT closed-shell (T) E %.12e, dE along (t1, t2): analytic %.12e, FD %.12e, diff %.2e\n", e0, an, fd, an - fd);
  CHECK(std::abs(an - fd) < 1e-9 * std::abs(an));
  // diagonal Fock elements: the diagonals of the oo and vv blocks
  double worst = 0;
  for (std::size_t p = 0; p < o + v; ++p) {
    auto at = [&](double x) {
      std::vector<double> a = eo, b = ev;
      (p < o ? a[p] : b[p - o]) += x;
      return energy(t1, t2, a, b);
    };
    const double hd = 1e-3, f1 = (at(hd) - at(-hd)) / (2 * hd), f2 = (at(hd / 2) - at(-hd / 2)) / hd, rich = (4 * f2 - f1) / 3;
    const double ana = p < o ? g.foo.d[p * o + p] : g.fvv.d[(p - o) * v + p - o];
    worst = std::max(worst, std::abs(ana - rich) / std::max(std::abs(ana), 1e-12));
  }
  std::printf("cc PRINT closed-shell (T) dE/de_p: worst relative diff to Richardson %.2e\n", worst);
  CHECK(worst < 1e-7);
  // kept and recomputed occupied block (then the first loop's work is done in that pass): with nothing to spare (one
  // thread, one pair at a time) and with 1e5 bytes (the triples need 69120, the function's own buffers 32576: three
  // threads with their own sums, two pairs at a time)
  for (double keep_bytes : {1.0, 1e5}) {
    ccdetail::ClosedShellTriplesGrad r;
    r.keep_bytes = keep_bytes;
    const double e1 = ccdetail::triples_closed_shell_grad(t1, t2, ovvv, ovoo, ovov, eo, ev, 3, r);
    REQUIRE_FALSE(r.kept);
    CHECK(r.threads_used == (keep_bytes < 2 ? 1 : 3));
    double dd = 0;
    for (const auto& [x, y] : {std::pair{&g.foo, &r.foo}, std::pair{&g.fvv, &r.fvv}, std::pair{&g.t1, &r.t1}, std::pair{&g.t2, &r.t2},
                               std::pair{&g.fov, &r.fov}})
      for (std::size_t m = 0; m < x->d.size(); ++m) dd = std::max(dd, std::abs(x->d[m] - y->d[m]));
    std::printf("cc PRINT closed-shell (T) kept / recomputed (keep_bytes %g): E diff %.2e, max derivative diff %.2e\n", keep_bytes,
                e0 - e1, dd);
    CHECK(std::abs(e0 - e1) < 1e-12);
    CHECK(dd < 1e-12);
  }
}

// AA4 (relaxed CCSD(T)): the derivatives of the closed-shell (T) energy with respect to (ia|bc), (ia|jk) and (ia|jb)
// (grad.ints) on made-up inputs as above. E is quadratic in the integrals (W linear in (ia|bc), (ia|jk); V linear in
// (ia|jb)), so a central difference along a direction equals the directional derivative to rounding. The direction in
// (ia|jb) keeps its pair symmetry (the evaluated function equals E only there); (ia|bc) and (ia|jk) arbitrary. Also:
// ints on changes no other derivative and the energy, and kept equals recomputed for them. Tolerances fixed before the
// run: 1e-9 relative (quadratic), 1e-12 (same arithmetic).
TEST_CASE("cc: closed-shell (T) integral derivatives are the finite differences of its energy; kept equals recomputed") {
  const std::size_t o = 4, v = 6;
  auto fill = [](tn::Tensor& t, double scale, double seed) {
    for (std::size_t m = 0; m < t.d.size(); ++m) t.d[m] = scale * std::sin(seed + 0.731 * double(m) + 0.013 * double(m * m % 97));
  };
  auto pair_symmetric = [&](tn::Tensor& t) {  // [i][a][j][b] = [j][b][i][a]
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t j = 0; j < o; ++j)
          for (std::size_t b = 0; b < v; ++b) t.d[((j * v + b) * o + i) * v + a] = t.d[((i * v + a) * o + j) * v + b];
  };
  tn::Tensor t1 = tn::make({o, v}), t2 = tn::make({o, o, v, v}), ovvv = tn::make({o, v, v, v}), ovoo = tn::make({o, v, o, o}),
             ovov = tn::make({o, v, o, v});
  fill(t1, 0.02, 0.1), fill(t2, 0.05, 0.7), fill(ovvv, 0.3, 1.3), fill(ovoo, 0.3, 2.1), fill(ovov, 0.3, 2.9);
  pair_symmetric(ovov);
  const std::vector<double> eo = {-1.3, -0.9, -0.62, -0.41}, ev = {0.15, 0.27, 0.4, 0.66, 0.9, 1.4};
  tn::Tensor d3 = tn::make(ovvv.dim), d4 = tn::make(ovoo.dim), d5 = tn::make(ovov.dim);
  fill(d3, 1.0, 5.1), fill(d4, 1.0, 5.9), fill(d5, 1.0, 6.7);
  pair_symmetric(d5);
  for (const bool blocks : {true, false}) {
    CAPTURE(blocks);
    ccdetail::ClosedShellTriplesGrad plain, g;
    plain.fock_blocks = g.fock_blocks = blocks;
    g.ints = true;
    const double e_plain = ccdetail::triples_closed_shell_grad(t1, t2, ovvv, ovoo, ovov, eo, ev, 3, plain);
    const double e0 = ccdetail::triples_closed_shell_grad(t1, t2, ovvv, ovoo, ovov, eo, ev, 3, g);
    REQUIRE(g.kept == blocks);  // the canonical formula has no occupied-block pass to keep them for
    REQUIRE(g.ovvv.d.size() == ovvv.d.size());
    REQUIRE(g.ovoo.d.size() == ovoo.d.size());
    REQUIRE(g.ovov.d.size() == ovov.d.size());
    double same = std::abs(e_plain - e0);
    for (const auto& [x, y] : {std::pair{&g.foo, &plain.foo}, std::pair{&g.fvv, &plain.fvv}, std::pair{&g.t1, &plain.t1},
                               std::pair{&g.t2, &plain.t2}, std::pair{&g.fov, &plain.fov}})
      for (std::size_t m = 0; m < x->d.size(); ++m) same = std::max(same, std::abs(x->d[m] - y->d[m]));
    CHECK(same < 1e-12);
    double an = 0;
    for (std::size_t m = 0; m < d3.d.size(); ++m) an += g.ovvv.d[m] * d3.d[m];
    for (std::size_t m = 0; m < d4.d.size(); ++m) an += g.ovoo.d[m] * d4.d[m];
    for (std::size_t m = 0; m < d5.d.size(); ++m) an += g.ovov.d[m] * d5.d[m];
    const double h = 1e-3;
    auto shifted = [&](double x) {
      tn::Tensor a3 = ovvv, a4 = ovoo, a5 = ovov;
      for (std::size_t m = 0; m < a3.d.size(); ++m) a3.d[m] += x * d3.d[m];
      for (std::size_t m = 0; m < a4.d.size(); ++m) a4.d[m] += x * d4.d[m];
      for (std::size_t m = 0; m < a5.d.size(); ++m) a5.d[m] += x * d5.d[m];
      ccdetail::ClosedShellTriplesGrad r;
      r.fock_blocks = false;
      return ccdetail::triples_closed_shell_grad(t1, t2, a3, a4, a5, eo, ev, 2, r);
    };
    const double fd = (shifted(h) - shifted(-h)) / (2 * h);
    std::printf("cc PRINT closed-shell (T) dE along the integrals (fock_blocks %d): analytic %.12e, FD %.12e, diff %.2e; ints on "
                "changes the rest by %.2e\n",
                int(blocks), an, fd, an - fd, same);
    CHECK(std::abs(an) > 1e-3);
    CHECK(std::abs(an - fd) < 1e-9 * std::abs(an));
    // recomputed (one thread, one pair at a time: keep_bytes 1) and three threads with their own sums (1e6 bytes)
    for (double keep_bytes : {1.0, 1e6}) {
      ccdetail::ClosedShellTriplesGrad r;
      r.fock_blocks = blocks, r.ints = true, r.keep_bytes = keep_bytes;
      ccdetail::triples_closed_shell_grad(t1, t2, ovvv, ovoo, ovov, eo, ev, 3, r);
      double dd = 0;
      for (const auto& [x, y] : {std::pair{&g.ovvv, &r.ovvv}, std::pair{&g.ovoo, &r.ovoo}, std::pair{&g.ovov, &r.ovov}})
        for (std::size_t m = 0; m < x->d.size(); ++m) dd = std::max(dd, std::abs(x->d[m] - y->d[m]));
      std::printf("cc PRINT closed-shell (T) integral derivatives, keep_bytes %g (kept %d): max diff to the default %.2e\n", keep_bytes,
                  int(r.kept), dd);
      CHECK(dd < 1e-12);
    }
  }
}

// The closed-shell CCSD(T) density (spin-adapted equations, cc_rhf.cpp) against the spin-orbital route
// (spin_adapted = false). Both solve their own amplitude and Lambda equations (conv_residual 1e-12), so they agree to
// that, not to rounding. Tolerance fixed before the run: 1e-10 (AO density elements, energies).
static void closed_vs_spin_orbital(Sys& sys, int nfc, bool semicanonical) {
  constexpr double kRouteTol = 1e-10;
  CCOptions o;
  o.frozen_core = nfc, o.conv_energy = 1e-13, o.conv_residual = 1e-12, o.triples_density = true;
  o.triples_semicanonical = semicanonical;
  CCOptions oso = o;
  oso.spin_adapted = false;
  const CCResult a = cc(sys.scf, sys.hf, o), b = cc(sys.scf, sys.hf, oso);
  double dd = 0, big = 0;
  for (int s = 0; s < 2; ++s)
    for (std::size_t m = 0; m < a.D[s].a.size(); ++m)
      dd = std::max(dd, std::abs(a.D[s].a[m] - b.D[s].a[m])), big = std::max(big, std::abs(a.D[s].a[m]));
  std::printf("cc PRINT %s vs spin-orbital CCSD(T) density %s, %d frozen, %s (T): E_(T) %.12f diff %.2e, E diff %.2e, "
              "max |D| diff %.2e (max |D| %.2f)\n",
              sys.hf.wfn.unrestricted ? "spin-blocked" : "closed-shell", sys.name.c_str(), nfc, semicanonical ? "invariant" : "canonical-formula", a.e_triples, a.e_triples - b.e_triples,
              a.e_total - b.e_total, dd, big);
  CHECK(std::abs(a.e_triples - b.e_triples) < kRouteTol);
  CHECK(std::abs(a.e_total - b.e_total) < kRouteTol);
  CHECK(dd < kRouteTol);
}

TEST_CASE("cc: closed-shell CCSD(T) unrelaxed density equals the spin-orbital route (frozen core too)") {
  closed_vs_spin_orbital(water_svp(), 0, true);
  closed_vs_spin_orbital(water_svp(), 1, true);
  closed_vs_spin_orbital(water_svp(), 0, false);
}

// The same for a UHF reference: the spin-blocked route (cc_uhf.cpp: spin-blocked CCSD and Lambda, the (T) derivatives
// of the spin-orbital formula on tensors assembled from the spin blocks, mapped back as the Lambda source and the
// density) against the spin-orbital route. Doublet and triplet, both (T) choices, frozen core. Tolerance as above.
TEST_CASE("cc: UHF CCSD(T) unrelaxed density through the spin-blocked route equals the spin-orbital one (frozen core too)") {
  closed_vs_spin_orbital(oh_svp(), 0, true);
  closed_vs_spin_orbital(oh_svp(), 1, true);
  closed_vs_spin_orbital(oh_svp(), 0, false);
  Sys ch2("ch2", "def2-svp", make_mol({{6, {0.0, 0.0, 0.0}}, {1, {0.992, 0.0, 0.421}}, {1, {-0.992, 0.0, 0.421}}}, 0, 3), true);
  closed_vs_spin_orbital(ch2, 1, true);
}

TEST_CASE("slow-cc: UHF CCSD(T) unrelaxed density through the spin-blocked route equals the spin-orbital one, CH3 and NO2") {
  Sys ch3("ch3", "def2-svp", methyl(), true);
  closed_vs_spin_orbital(ch3, 0, true);
  Sys no2("no2", "def2-svp", make_mol({{7, {0.0, 0.0, 0.0}}, {8, {1.1023, 0.0, 0.4669}}, {8, {-1.1023, 0.0, 0.4669}}}, 0, 2), true);
  closed_vs_spin_orbital(no2, 1, true);
}

// The closed-shell CCSD(T) density with the blocks on disk (memory_mb 0.05: (ac|bd), (ia|bc) and the DIIS history on
// disk, (ia|bc) read back whole for the (T) derivatives, the triples recomputed on one thread) equals the default run
// (in memory, triples kept). Tolerance fixed before the run: 1e-10 (another order of the sums, amplitudes converged to
// 1e-12).
TEST_CASE("cc: closed-shell CCSD(T) density with the blocks on disk equals the in-memory run") {
  Sys s("water", "def2-svp", read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/water.xyz", 0, 1), false);
  CCOptions o;
  o.frozen_core = 1, o.conv_energy = 1e-13, o.conv_residual = 1e-12, o.triples_density = true;
  const CCResult ref = cc(s.scf, s.hf, o);
  s.scf.options().memory_mb = 0.05;
  s.scf.options().scratch_dir = temp_dir().string();  // not the working directory: tests run in parallel there
  REQUIRE(ccdetail::ccsd_ovvv_on_disk(4, 19, s.scf.options()));  // water def2-SVP, one frozen: 4 occupied, 19 virtual
  const CCResult disk = cc(s.scf, s.hf, o);
  double dd = 0;
  for (int sp = 0; sp < 2; ++sp)
    for (std::size_t m = 0; m < ref.D[sp].a.size(); ++m) dd = std::max(dd, std::abs(ref.D[sp].a[m] - disk.D[sp].a[m]));
  std::printf("cc PRINT closed-shell CCSD(T) density water nfc 1, blocks on disk: E diff %.2e, max |D| diff %.2e (kept %d / %d)\n",
              disk.e_total - ref.e_total, dd, int(ref.triples_kept), int(disk.triples_kept));
  CHECK(ref.triples_kept);
  CHECK_FALSE(disk.triples_kept);
  CHECK(std::abs(disk.e_total - ref.e_total) < 1e-10);
  CHECK(dd < 1e-10);
}

// The same for a UHF reference: memory_mb at the estimate of the (T) derivatives leaves the CCSD blocks nothing, so
// ovvv, vovv, vvvo, vvvv and the DIIS history go to disk (the blocks stay through the (T) derivatives: without that
// reservation their memory came on top of the estimate). Same density as the in-memory run; tolerance as above.
TEST_CASE("cc: UHF CCSD(T) density with memory_mb at its (T) estimate (CCSD blocks on disk) equals the in-memory run") {
  Sys& s = oh_svp();
  CCOptions o;
  o.conv_energy = 1e-13, o.conv_residual = 1e-12, o.triples_density = true;
  const CCResult ref = cc(s.scf, s.hf, o);
  const double mb = s.scf.options().memory_mb;
  const std::string scratch = s.scf.options().scratch_dir;
  const std::size_t oo[2] = {5, 4}, ov[2] = {14, 15};  // OH def2-SVP: 5 + 4 occupied, 14 + 15 virtual
  s.scf.options().memory_mb = ccdetail::uhf_triples_density_bytes(oo, ov, true) / 1048576.0;
  s.scf.options().scratch_dir = temp_dir().string();  // not the working directory: tests run in parallel there
  Options left = s.scf.options();
  left.memory_mb = 0;  // what the (T) derivatives leave the CCSD blocks
  const std::size_t no[2] = {5, 4}, nv[2] = {14, 15};
  REQUIRE(ccdetail::ccsd_uhf_ovvv_on_disk(no, nv, left));
  const CCResult disk = cc(s.scf, s.hf, o);
  s.scf.options().memory_mb = mb, s.scf.options().scratch_dir = scratch;
  double dd = 0;
  for (int sp = 0; sp < 2; ++sp)
    for (std::size_t m = 0; m < ref.D[sp].a.size(); ++m) dd = std::max(dd, std::abs(ref.D[sp].a[m] - disk.D[sp].a[m]));
  std::printf("cc PRINT UHF CCSD(T) density OH, memory_mb at the (T) estimate: E diff %.2e, max |D| diff %.2e (kept %d / %d)\n",
              disk.e_total - ref.e_total, dd, int(ref.triples_kept), int(disk.triples_kept));
  // AG2: the triples kept by their spin boxes in the default run, recomputed (rows by spin boxes) at the estimate
  CHECK(ref.triples_kept);
  CHECK_FALSE(disk.triples_kept);
  CHECK(std::abs(disk.e_total - ref.e_total) < 1e-10);
  CHECK(dd < 1e-10);
}

TEST_CASE("slow-cc: closed-shell CCSD(T) unrelaxed density equals the spin-orbital route, CH3CHO frozen core") {
  Sys s("ch3cho", "def2-svp",
        make_mol({{6, {0.0, 0.0, 0.0}}, {8, {0.0, 1.21, 0.0}}, {1, {0.942, -0.585, 0.0}}, {6, {-1.286, -0.792, 0.0}},
                  {1, {-2.144, -0.115, 0.0}}, {1, {-1.317, -1.440, 0.880}}, {1, {-1.317, -1.440, -0.880}}}),
        false);
  closed_vs_spin_orbital(s, 1, true);
}

TEST_CASE("cc: ccsdt-density water RHF against pyscf") { compare(water_svp(), 0); }

TEST_CASE("cc: ccsdt-density OH UHF against pyscf") { compare(oh_svp(), 0); }

TEST_CASE("cc: ccsdt-density OH UHF frozen core against pyscf") { compare(oh_svp(), 1); }

TEST_CASE("cc: ccsdt-density OH UHF frozen core is the fixed-orbital derivative of the CCSD(T) energy") {
  finite_difference(oh_svp(), 1, false);
}

TEST_CASE("cc: ccsdt-density options that do not fit are refused") {
  Sys& s = oh_svp();
  CHECK_THROWS_AS(cc(s.scf, s.hf, {.triples = false, .triples_density = true}), std::invalid_argument);
  CHECK_THROWS_AS(cc(s.scf, s.hf, {.density = false, .triples_density = true}), std::invalid_argument);
  const Matrix small(2, 2);
  CHECK_THROWS_AS(cc(s.scf, s.hf, {.density = false, .frozen_orbital_perturbation = &small}), std::invalid_argument);
  Matrix skew = position(s.basis, 2);
  skew(0, 1) += 1e-3;
  CHECK_THROWS_AS(cc(s.scf, s.hf, {.density = false, .frozen_orbital_perturbation = &skew}), std::invalid_argument);
  // the spin-blocked UHF route checks the (T) derivatives' memory before any integral: OH needs about 5 MB
  const std::size_t oo[2] = {5, 4}, ov[2] = {14, 15};
  const double need = ccdetail::uhf_triples_density_bytes(oo, ov, true) / 1048576.0, mb = s.scf.options().memory_mb;
  CHECK(need > 2.0);
  s.scf.options().memory_mb = need / 2.5;
  CHECK_THROWS_AS(cc(s.scf, s.hf, {.triples_density = true}), std::runtime_error);
  s.scf.options().memory_mb = mb;
}

TEST_CASE("slow-cc: ccsdt-density water RHF frozen core against pyscf") { compare(water_svp(), 1); }

TEST_CASE("slow-cc: ccsdt-density water RHF def2-SVPD frozen core against pyscf") {
  Sys s("water", "def2-svpd", read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/water.xyz", 0, 1), false);
  compare(s, 1);
}

TEST_CASE("slow-cc: ccsdt-density CH3 UHF frozen core against pyscf") {
  Sys s("ch3", "def2-svp", methyl(), true);
  compare(s, 1);
}

TEST_CASE("slow-cc: ccsdt-density water RHF and OH UHF are the fixed-orbital derivatives of the energy") {
  finite_difference(water_svp(), 0, true);
  finite_difference(oh_svp(), 0, true);
}
