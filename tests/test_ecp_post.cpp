// Post-HF methods and densities on an ECP reference, the calls of NoSpherA2's `-occ` driver (ccsd_density.cpp): CCSD and
// CCSD(T) energies and unrelaxed densities against pyscf (tools/gen_ecp_post_refs.py), MP3/MP4 energies against ORCA
// (tools/gen_ecp_post_orca.py), relaxed MP2/CCSD/CCSD(T) dipoles against the finite-field derivative of DUSK's own energy,
// the untruncated local CCSD density against the canonical one, the relaxed TDDFT difference dipole against dw/dF.
// HI and CH3I, def2-SVP orbital basis and def2 ECP on I, frozen core = chemical_core (ECP core taken out of the count).
// Tolerances fixed before the first run: energies 1e-8, densities (dipole, natural occupations, matrix elements) 1e-7,
// dipole against finite field 1e-6 au.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "doctest.h"

#include <bite/drivers.hpp>

#include "common.hpp"
#include "core/linalg.hpp"
#include "dusk/cc.hpp"
#include "dusk/ecp.hpp"
#include "dusk/io.hpp"
#include "dusk/local.hpp"
#include "dusk/mp2.hpp"
#include "dusk/mpn.hpp"
#include "dusk/perturbation.hpp"
#include "dusk/tddft.hpp"

using namespace dusk;
using namespace testing_dusk;

namespace {

constexpr double kEnergyTol = 1e-8;   // Eh
constexpr double kDensityTol = 1e-7;  // dipole component, natural occupation, density element
constexpr double kFdTol = 1e-6;       // au, dipole of a relaxed density or difference density against the field derivative

struct PyscfRef {
  const char* mol;
  int nfc;
  double e_hf, e_ccsd, e_t, e_mp2_fc, e_mp2_ae;
  std::array<double, 3> mu_ccsd, mu_t;
  std::vector<double> occ_ccsd, occ_t;
};
const std::vector<PyscfRef>& pyscf_refs() {
  static const std::vector<PyscfRef> r = {
#include "ref/ecp_post_pyscf.inc"
  };
  return r;
}
const PyscfRef& pyscf_ref(const std::string& mol) {
  for (const PyscfRef& r : pyscf_refs())
    if (mol == r.mol) return r;
  throw std::runtime_error("no pyscf reference for " + mol);
}

struct OrcaRef {
  const char* mol;
  int nfc;
  double e_scf, e2, e3, e4_sdq, e4;
};
const std::vector<OrcaRef>& orca_refs() {
  static const std::vector<OrcaRef> r = {
#include "ref/ecp_post_orca.inc"
  };
  return r;
}

Options conv() {
  Options o = tight(false);
  o.convergence = {1e-13, 1e-10, 1e-10, 1e-11, 1e-10};
  o.jk = JKMethod::Direct;
  return o;
}

// one molecule with its def2 ECP, an electric field along z (strength 0) and the SCF; stable addresses (SCF refers to the basis)
struct Sys {
  Molecule mol;
  bite::Basis basis;
  SCF scf;
  std::size_t field = 0;
  Sys(const std::string& name, Options o = conv())
      : mol(read_xyz(std::string(DUSK_TEST_DIR) + "/ref/geom/" + name + ".xyz", 0, 1)), basis(load_basis(mol, "def2-svp")), scf(mol, basis, o) {
    scf.set_ecp(load_ecp(mol, "def2-svp"));
    field = scf.add_perturbation(electric_field(scf, {0, 0, 1}), 0.0);
  }
  Result run(double strength = 0) {
    scf.set_strength(field, strength);
    const Result r = scf.run();
    REQUIRE(r.converged);
    return r;
  }
  int nfc() const { return chemical_core(scf.molecule()); }
};

Matrix position(const bite::Basis& b, int x) {
  const std::size_t n = b.nbf();
  const auto m = bite::multipole(b, {0, 0, 0}, 1);
  Matrix M(n, n);
  std::copy(m.begin() + x * n * n, m.begin() + (x + 1) * n * n, M.a.begin());
  return M;
}

// dipole of AO spin densities, origin 0, effective nuclear charges
std::array<double, 3> dipole(const Sys& s, const std::array<Matrix, 2>& D) {
  std::array<double, 3> mu{};
  for (int x = 0; x < 3; ++x) {
    const Matrix M = position(s.basis, x);
    for (int k = 0; k < 2; ++k) mu[x] -= la::dot(D[k], M);
    const Molecule& m = s.scf.molecule();
    for (std::size_t i = 0; i < m.atoms.size(); ++i) mu[x] += m.z_eff(i) * m.atoms[i].position[x];
  }
  return mu;
}

// natural occupations per spin (RHF: alpha), ascending, from the MO-basis density C^T S D S C
std::vector<double> natural_occupations(const Sys& s, const Result& hf, const Matrix& D) {
  const Matrix& S = s.scf.overlap();
  const Matrix SC = la::gemm(S, false, hf.wfn.C[0], false);
  const Matrix G = la::gemm(la::gemm(SC, true, D, false), false, SC, false);
  std::vector<double> occ;
  la::eigh(G, occ);
  return occ;
}

double max_dev(const std::vector<double>& a, const std::vector<double>& b) {
  REQUIRE(a.size() == b.size());
  double m = 0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}

double max_dev(const std::array<Matrix, 2>& A, const std::array<Matrix, 2>& B) {
  double m = 0;
  for (int s = 0; s < 2; ++s)
    for (std::size_t k = 0; k < A[s].a.size(); ++k) m = std::max(m, std::abs(A[s].a[k] - B[s].a[k]));
  return m;
}

double dev3(const std::array<double, 3>& a, const std::array<double, 3>& b) {
  return std::max({std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2])});
}

void compare_density(const char* what, const std::string& mol, const Sys& s, const Result& hf, const std::array<Matrix, 2>& D,
                     const std::array<double, 3>& mu_ref, const std::vector<double>& occ_ref) {
  const double dmu = dev3(dipole(s, D), mu_ref), docc = max_dev(natural_occupations(s, hf, D[0]), occ_ref);
  const double tr = la::dot(D[0], s.scf.overlap()) - hf.wfn.nalpha;
  std::printf("ecp PRINT %s %s density: dipole diff %.2e, natural occupations diff %.2e, trace %.1e\n", what, mol.c_str(), dmu, docc, tr);
  CHECK(dmu < kDensityTol);
  CHECK(docc < kDensityTol);
  CHECK(std::abs(tr) < 1e-9);
}

// central differences of f(strength) at h and h/2, Richardson: d f / d F
template <class F>
double richardson(F&& f, double h) {
  const double d1 = (f(h) - f(-h)) / (2 * h), d2 = (f(h / 2) - f(-h / 2)) / h;
  return (4 * d2 - d1) / 3;
}

CCOptions cc_opts(int nfc, bool triples) {
  return {.frozen_core = nfc, .conv_energy = 1e-13, .conv_residual = 1e-11, .triples = triples};
}

}  // namespace

TEST_CASE("ecp: CCSD and CCSD(T) energies and CCSD density with an ECP against pyscf (HI, CH3I)") {
  for (const char* name : {"hi", "ch3i"}) {
    const PyscfRef& rf = pyscf_ref(name);
    Sys s(name);
    const Result hf = s.run();
    CAPTURE(name);
    REQUIRE(s.nfc() == rf.nfc);  // the frozen-core count first (ECP cores out of the count)
    const CCResult c = cc(s.scf, hf, cc_opts(rf.nfc, true));
    std::printf("ecp PRINT %s: E_HF diff %.2e, E_CCSD,c diff %.2e, E_(T) diff %.2e\n", name, c.e_hf - rf.e_hf, c.e_ccsd_corr - rf.e_ccsd,
                c.e_triples - rf.e_t);
    CHECK(std::abs(c.e_hf - rf.e_hf) < kEnergyTol);
    CHECK(std::abs(c.e_ccsd_corr - rf.e_ccsd) < kEnergyTol);
    CHECK(std::abs(c.e_triples - rf.e_t) < kEnergyTol);
    compare_density("CCSD", name, s, hf, c.D, rf.mu_ccsd, rf.occ_ccsd);
    if (std::string(name) == "hi") {  // the CCSD(T) density runs the spin-orbital equations: HI only
      CCOptions o = cc_opts(rf.nfc, true);
      o.triples_density = true;
      const CCResult ct = cc(s.scf, hf, o);
      compare_density("CCSD(T)", name, s, hf, ct.D, rf.mu_t, rf.occ_t);
    }
  }
}

namespace {
void mpn_against_orca(const char* molecule) {
  int n = 0;
  for (const OrcaRef& rf : orca_refs()) {
    if (std::string(rf.mol) != molecule) continue;
    ++n;
    Sys s(rf.mol);
    const Result hf = s.run();
    const int nfc = rf.nfc;
    CAPTURE(rf.mol);
    CAPTURE(nfc);
    if (nfc > 0) REQUIRE(s.nfc() == nfc);  // ORCA's frozen-core count equals DUSK's chemical_core
    const MPnResult m = mpn(s.scf, hf, {.method = MPnMethod::MP4, .frozen_core = nfc, .density = false});
    std::printf("ecp PRINT %s %d frozen: E_SCF %.2e E2 %.2e E3 %.2e E4(SDQ) %.2e E4(T) %.2e (DUSK - ORCA)\n", rf.mol, nfc, m.e_hf - rf.e_scf,
                m.e2 - rf.e2, m.e3 - rf.e3, m.e4_sdq - rf.e4_sdq, m.e4_t - (rf.e4 - rf.e4_sdq));
    CHECK(std::abs(m.e_hf - rf.e_scf) < 5e-8);  // the SCF: the bound of the three-way ECP test (test_ecp.cpp), ORCA is the judge
    // E2: pyscf is the judge. ORCA's AutoCI E2 of CH3I is 1.9e-8 off pyscf and DUSK, reproducibly (also with SCF Thresh 1e-14
    // TCut 1e-16; E_SCF agrees to 2e-10, DUSK's CCSD agrees with pyscf to 5e-12), so there it is only printed.
    const PyscfRef& py = pyscf_ref(rf.mol);
    CHECK(std::abs(m.e2 - (nfc > 0 ? py.e_mp2_fc : py.e_mp2_ae)) < kEnergyTol);
    if (std::string(rf.mol) == "hi") CHECK(std::abs(m.e2 - rf.e2) < kEnergyTol);
    CHECK(std::abs(m.e3 - rf.e3) < kEnergyTol);
    CHECK(std::abs(m.e4_sdq - rf.e4_sdq) < kEnergyTol);
    CHECK(std::abs(m.e4_t - (rf.e4 - rf.e4_sdq)) < kEnergyTol);
  }
  CHECK(n == 2);  // all electron and frozen core
}
}  // namespace

TEST_CASE("ecp: MPn energies with an ECP against ORCA") { mpn_against_orca("hi"); }
TEST_CASE("slow-ecp: MPn energies with an ECP against ORCA, CH3I") { mpn_against_orca("ch3i"); }

TEST_CASE("ecp: relaxed MP2, CCSD and CCSD(T) dipoles are dE/dF with an ECP") {
  Sys s("hi");
  const int nfc = s.nfc();
  REQUIRE(nfc == 4);
  const Result r0 = s.run();
  const MP2Result m = mp2(s.scf, r0, {.frozen_core = nfc});
  CCOptions oc = cc_opts(nfc, true);
  oc.relaxed_density = true;
  const CCResult cs = cc(s.scf, r0, oc);
  oc.triples_density = true;
  const CCResult ct = cc(s.scf, r0, oc);
  const double h = 4e-3;
  auto fd = [&](auto&& energy) { return -richardson([&](double f) { return energy(s.run(f)); }, h); };
  const double fd_mp2 = fd([&](const Result& r) { return mp2(s.scf, r, {.frozen_core = nfc, .relaxed = false, .density = false}).e_total; });
  auto cc_energy = [&](const Result& r) {
    CCOptions o = cc_opts(nfc, true);
    o.density = false;
    const CCResult c = cc(s.scf, r, o);
    return std::array<double, 2>{c.e_ccsd, c.e_total};
  };
  const double fd_ccsd = fd([&](const Result& r) { return cc_energy(r)[0]; });
  const double fd_ccsdt = fd([&](const Result& r) { return cc_energy(r)[1]; });
  s.run(0);
  struct Row {
    const char* name;
    double analytic, unrelaxed, fd;
  };
  const Row rows[] = {{"MP2", dipole(s, m.D_relaxed)[2], dipole(s, m.D_unrelaxed)[2], fd_mp2},
                      {"CCSD", dipole(s, cs.D_relaxed)[2], dipole(s, cs.D)[2], fd_ccsd},
                      {"CCSD(T)", dipole(s, ct.D_relaxed)[2], dipole(s, ct.D)[2], fd_ccsdt}};
  for (const Row& x : rows) {
    std::printf("ecp PRINT HI relaxed %s: dipole %.10f, finite field %.10f, diff %.2e (unrelaxed %.10f)\n", x.name, x.analytic, x.fd,
                x.analytic - x.fd, x.unrelaxed);
    CHECK(std::abs(x.analytic - x.fd) < kFdTol);
    CHECK(std::abs(x.unrelaxed - x.fd) > 1e-4);  // relaxation matters, else the check would not test the Z-vector
  }
}

TEST_CASE("ecp: untruncated local CCSD density equals the canonical one with an ECP") {
  Sys s("hi");
  const int nfc = s.nfc();
  const Result hf = s.run();
  const MP2Result m = mp2(s.scf, hf, {.frozen_core = nfc, .relaxed = false});
  const CCResult c = cc(s.scf, hf, {.frozen_core = nfc, .conv_energy = 1e-13, .conv_residual = 1e-11, .triples = false});
  for (double dom : {0.0, 1e-30}) {
    const LocalCorrelationResult r = local_correlation(
        s.scf, hf, {.frozen_core = nfc, .lno_threshold = 0, .domain_threshold = dom, .ccsd = true, .density = true,
                    .conv_residual = 1e-11, .conv_energy = 1e-13});
    const double dm = max_dev(r.D_mp2, m.D_unrelaxed), dc = max_dev(r.D_ccsd, c.D);
    const double dmu = dev3(dipole(s, r.D_ccsd), dipole(s, c.D));
    std::printf("ecp PRINT local HI domain %.0e: MP2 max element %.2e, CCSD max element %.2e, CCSD dipole %.2e, E_CCSD %.2e, E_MP2 %.2e\n", dom, dm, dc,
                dmu, r.e_ccsd - c.e_ccsd_corr, r.e_mp2 - m.e_corr);
    CHECK(dm < kDensityTol);
    CHECK(dc < kDensityTol);
    CHECK(dmu < kDensityTol);
    CHECK(std::abs(r.e_ccsd - c.e_ccsd_corr) < kEnergyTol);
    CHECK(std::abs(r.e_mp2 - m.e_corr) < kEnergyTol);
  }
}

namespace {
// dw/dF of root 0 (singlet, RPA) for HI against the relaxed difference density dipole; a field along z in the Hamiltonian
void tddft_relaxed(const char* method) {
  Options o = conv();
  o.method = method;
  o.grid_level = 3;
  Sys s("hi", o);
  TDOptions t;
  t.nroots = 1;
  t.kind = TDKind::RPA;
  t.residual = 1e-8;
  const double fd = richardson([&](double f) { return tddft(s.scf, s.run(f), t).states[0].energy; }, 1e-3);
  const Result r = s.run(0);
  t.relaxed = true;
  const ExcitedState st = tddft(s.scf, r, t).states[0];
  double relaxed = 0, unrelaxed = 0;
  const Matrix Z = position(s.basis, 2);
  for (int k = 0; k < 2; ++k) {
    relaxed += la::dot(st.relaxed_difference_density[k], Z);
    unrelaxed += la::dot(st.difference_density[k], Z);
  }
  std::printf("ecp PRINT HI %s TDDFT: dw/dF relaxed %.10f, finite field %.10f, diff %.2e (unrelaxed %.10f)\n", method, relaxed, fd, relaxed - fd, unrelaxed);
  CAPTURE(method);
  CHECK(std::abs(relaxed - fd) < kFdTol);
  CHECK(std::abs(unrelaxed - fd) > 1e-4);
}
}  // namespace

TEST_CASE("ecp: TDDFT relaxed difference dipole is dw/dF (HI HF, PBE)") {
  tddft_relaxed("hf");
  tddft_relaxed("pbe");
}
