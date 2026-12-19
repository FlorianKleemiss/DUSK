"""pyscf analytic Hessians, harmonic analysis and RRHO thermochemistry for tests/test_hessian.cpp
(Linux, pyscf 2.15.1, geomeTRIC 1.1.1 were used).
    python -I tools/gen_hessian_refs.py [--only <part of an id>] [--threads 4] --out tests/ref/hessian_pyscf.inc

Per case: the minimum of pyscf + geomeTRIC (tight criteria of tools/gen_opt_refs.py), there the analytic Hessian
(pyscf.hessian.rhf / rks), pyscf.hessian.thermo.harmonic_analysis (isotope-averaged masses, translations and rotations
projected out) and pyscf.hessian.thermo.thermo at two (T, p) with the rotational symmetry number given here (pyscf would
take it from the point group). Comparable with DUSK because pyscf reads DUSK's own data/basis/*.gbs; DFT runs on DUSK's
grid (dusk_grid of tools/gen_pyscf_gradient_refs.py) at the case's grid level. pyscf's CPU RKS Hessian has no grid
response (DUSK's finite differences of its gradient have it): the DFT cases use grid level 5, where that term is small.
SCF: conv_tol 1e-12, conv_tol_grad 1e-9, direct_scf_tol 1e-14.
Ids ending in _ri (for dusk::hessian_analytic with density fitting): mf.density_fit with DUSK's
data/basis/def2-universal-jkfit.gbs for J and K, minimum of that energy, pyscf.df.hessian with auxbasis_response = 2
(the exact second derivative of the fitted energy, the auxiliary functions moving with their atoms).
Range-separated hybrids with _ri: DUSK fits ax K(1/r) + bx K(erfc(omega r)/r) (the short-range exchange with erfc in
the three-index integrals AND the metric), pyscf hyb K(1/r) + (alpha - hyb) K(erf) (the long-range part fitted in the
erf metric): a different approximation of the same exact energy. dusk_rsh() makes pyscf fit DUSK's: its
rsh_and_hybrid_coeff returns (-omega, hyb, alpha) instead of (omega, alpha, hyb), so pyscf's
hyb' K + (alpha' - hyb') K(omega') becomes alpha K + (hyb - alpha) K(erfc) = ax K + bx K(erfc) in the SCF, the
gradients (geomeTRIC), the response and the df Hessian alike (omega' < 0: erfc in libcint, mol and auxmol).
Output: one C++ initialiser row per case, in the order of the struct HessRef in tests/test_hessian.cpp:
  {"id", "method", grid_level, sigma, {Z...}, {xyz (bohr)...}, E0, {H (3N x 3N, row-major, index 3 * atom + xyz)...},
   {frequencies (cm^-1, all of harmonic_analysis, imaginary ones negative)...},
   {T, p, ZPE, E_tot, H_tot, S_tot, G_tot} at 298.15 K / 101325 Pa, {the same} at 500 K / 2e5 Pa, multiplicity, <S^2>},
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_pyscf_orca_refs import BOHR_PER_ANGSTROM, XC, gbs  # noqa: E402
from gen_pyscf_gradient_refs import dusk_grid  # noqa: E402

GEOM = {  # starting geometries, angstrom
    "water": [("O", (0, 0, 0.12)), ("H", (0.02, 0.80, -0.50)), ("H", (0, -0.78, -0.47))],
    "nh3": [("N", (0.0, 0.0, 0.12)), ("H", (0.0, 0.95, -0.25)), ("H", (0.82, -0.47, -0.26)), ("H", (-0.80, -0.48, -0.27))],
    "co2": [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 0.0, 1.17)), ("O", (0.0, 0.0, -1.15))],
    "nh2": [("N", (0.0, 0.0, 0.12)), ("H", (0.0, 0.82, -0.52)), ("H", (0.0, -0.80, -0.50))],
    "ch2": [("C", (0.0, 0.0, 0.03)), ("H", (0.0, 0.99, -0.42)), ("H", (0.0, -0.97, -0.44))],  # triplet
    "ch3": [("C", (0.0, 0.0, 0.02)), ("H", (0.0, 1.08, 0.0)), ("H", (0.94, -0.54, -0.01)), ("H", (-0.93, -0.55, 0.0))],  # doublet
    "allyl": [("C", (0.0, 0.0, 0.42)), ("H", (0.0, 0.01, 1.51)), ("C", (1.23, 0.0, -0.21)), ("C", (-1.22, 0.0, -0.20)),
              ("H", (2.16, 0.0, 0.35)), ("H", (1.27, 0.0, -1.30)), ("H", (-2.15, 0.0, 0.36)), ("H", (-1.28, 0.0, -1.29))],  # doublet
}
CASES = [  # id, geometry, basis, method, grid level, rotational symmetry number (open-shell cases: S6, UHF/UKS, last two)
    ("water_svp_hf", "water", "def2-svp", "hf", 0, 2),
    ("nh3_svp_hf", "nh3", "def2-svp", "hf", 0, 3),
    ("co2_svp_hf", "co2", "def2-svp", "hf", 0, 2),
    ("water_svp_pbe", "water", "def2-svp", "pbe", 5, 2),
    ("nh3_svp_pbe", "nh3", "def2-svp", "pbe", 5, 3),
    ("nh2_svp_uhf", "nh2", "def2-svp", "hf", 0, 2, 2),
    ("nh2_svp_upbe", "nh2", "def2-svp", "pbe", 5, 2, 2),
    ("ch2_svp_uhf", "ch2", "def2-svp", "hf", 0, 2, 3),
    ("ch2_svp_upbe", "ch2", "def2-svp", "pbe", 5, 2, 3),
    ("water_svp_hf_ri", "water", "def2-svp", "hf", 0, 2),
    ("nh3_svp_hf_ri", "nh3", "def2-svp", "hf", 0, 3),
    ("co2_svp_hf_ri", "co2", "def2-svp", "hf", 0, 2),
    ("water_svp_pbe_ri", "water", "def2-svp", "pbe", 5, 2),
    ("water_g3_svp_pbe", "water", "def2-svp", "pbe", 3, 2),
    ("water_svp_lda", "water", "def2-svp", "lda", 3, 2),      # for dusk::hessian_analytic: LDA, hybrids, range separation
    ("water_svp_b3lyp", "water", "def2-svp", "b3lyp", 3, 2),
    ("water_svp_wb97x", "water", "def2-svp", "wb97x", 3, 2),
    # unrestricted, for dusk::hessian_analytic (U9): exact and density-fitted UHF (NO was tried: pyscf's UHF did not
    # converge along geomeTRIC's path); UKS on the grid of level 3 with
    # DUSK's points only (last field True: pyscf's points of weight < 1e-15 removed, as DUSK drops them)
    ("ch2_svp_uhf_ri", "ch2", "def2-svp", "hf", 0, 2, 3),
    ("nh2_svp_uhf_ri", "nh2", "def2-svp", "hf", 0, 2, 2),
    ("ch3_svp_uhf", "ch3", "def2-svp", "hf", 0, 6, 2),
    ("allyl_svp_uhf", "allyl", "def2-svp", "hf", 0, 2, 2),
    ("allyl_svp_uhf_ri", "allyl", "def2-svp", "hf", 0, 2, 2),
    ("ch2_g3_svp_upbe", "ch2", "def2-svp", "pbe", 3, 2, 3, True),
    ("ch2_g3_svp_ub3lyp", "ch2", "def2-svp", "b3lyp", 3, 2, 3, True),
    ("nh2_g3_svp_upbe", "nh2", "def2-svp", "pbe", 3, 2, 2, True),
    # range-separated hybrids with RI-JK (V8): DUSK's fit of the short-range exchange (dusk_rsh), grid level 3 without
    # pyscf's points of weight < 1e-15
    ("water_g3_svp_wb97x_ri", "water", "def2-svp", "wb97x", 3, 2, 1, True),
    ("nh3_g3_svp_wb97x_ri", "nh3", "def2-svp", "wb97x", 3, 3, 1, True),
    ("water_g3_svp_camb3lyp_ri", "water", "def2-svp", "hyb_gga_xc_cam_b3lyp", 3, 2, 1, True),
    ("ch2_g3_svp_uwb97x_ri", "ch2", "def2-svp", "wb97x", 3, 2, 3, True),
    ("ch2_g3_svp_ucamb3lyp_ri", "ch2", "def2-svp", "hyb_gga_xc_cam_b3lyp", 3, 2, 3, True),
    # tau meta-GGAs (V9): pyscf hessian.rks / uks with MGGA, grid level 5 without pyscf's points of weight < 1e-15
    ("water_svp_tpss", "water", "def2-svp", "tpss", 5, 2, 1, True),
    ("water_svp_r2scan", "water", "def2-svp", "r2scan", 5, 2, 1, True),
    ("nh3_svp_tpss", "nh3", "def2-svp", "tpss", 5, 3, 1, True),
    ("nh3_svp_r2scan", "nh3", "def2-svp", "r2scan", 5, 3, 1, True),
    ("water_svp_m06l", "water", "def2-svp", "mgga_x_m06_l,mgga_c_m06_l", 5, 2, 1, True),
    ("ch2_svp_utpss", "ch2", "def2-svp", "tpss", 5, 2, 3, True),
    ("ch2_svp_ur2scan", "ch2", "def2-svp", "r2scan", 5, 2, 3, True),
    ("ch2_svp_um06l", "ch2", "def2-svp", "mgga_x_m06_l,mgga_c_m06_l", 5, 2, 3, True),
    # the same at grid level 3 (cheaper, for the fast tests)
    ("water_g3_svp_tpss", "water", "def2-svp", "tpss", 3, 2, 1, True),
    ("water_g3_svp_r2scan", "water", "def2-svp", "r2scan", 3, 2, 1, True),
    ("ch2_g3_svp_utpss", "ch2", "def2-svp", "tpss", 3, 2, 3, True),
    ("ch2_g3_svp_ur2scan", "ch2", "def2-svp", "r2scan", 3, 2, 3, True),
    # a range-separated meta-GGA hybrid with RI-JK (V8's short-range fit, dusk_rsh): M11, grid level 5
    ("water_svp_m11_ri", "water", "def2-svp", "hyb_mgga_x_m11,mgga_c_m11", 5, 2, 1, True),
    ("ch2_svp_um11_ri", "ch2", "def2-svp", "hyb_mgga_x_m11,mgga_c_m11", 5, 2, 3, True),
]
AUX = "def2-universal-jkfit"
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
TIGHT = {"convergence_energy": 1e-9, "convergence_grms": 1e-6, "convergence_gmax": 1.5e-6,
         "convergence_drms": 1e-5, "convergence_dmax": 1.5e-5}
STATES = [(298.15, 101325.0), (500.0, 2.0e5)]


def mult(case):
    return case[6] if len(case) > 6 else 1


def drop_small(case):
    return len(case) > 7 and case[7]


def start_mol(case):
    from pyscf import gto
    cid, geom, basis, method, level, sigma = case[:6]
    atoms = [(s, tuple(x * BOHR_PER_ANGSTROM for x in p)) for s, p in GEOM[geom]]
    syms = sorted({s for s, _ in atoms})
    return gto.M(atom=atoms, unit="Bohr", basis={s: gbs(basis, s) for s in syms}, spin=mult(case) - 1, cart=False, verbose=0)


def dusk_rsh(mf):
    """pyscf's density-fitted range-separated exchange as DUSK fits it (see the module docstring)"""
    ni = mf._numint
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
    if omega != 0:
        ni.rsh_and_hybrid_coeff = lambda xc_code, spin=0, t=(-omega, hyb, alpha): t


def make_mf(mol, case):
    from pyscf import dft, scf
    if case[3] == "hf":
        mf = (scf.UHF if mult(case) > 1 else scf.RHF)(mol)
    else:
        mf = (dft.UKS if mult(case) > 1 else dft.RKS)(mol)
        mf.xc = XC.get(case[3], case[3]).upper()
        mf.small_rho_cutoff = 0
        dusk_grid(mf.grids, mol, case[4])
    if case[0].endswith("_ri"):
        mf = mf.density_fit(auxbasis={s: gbs(AUX, s) for s in sorted({mol.atom_symbol(i) for i in range(mol.natm)})})
        if case[3] != "hf":
            dusk_rsh(mf)
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-9, 1e-14, 200
    return mf


def minimum(case):
    from pyscf.geomopt.geometric_solver import kernel
    g = make_mf(start_mol(case), case).nuc_grad_method()
    if case[3] != "hf":
        g.grid_response = True
    conv, m = kernel(g, maxsteps=200, **TIGHT)
    if not conv:
        raise RuntimeError(case[0] + ": geomeTRIC did not converge")
    m.verbose = 0
    return m


def fmt(v):
    return "{" + ", ".join("%.12g" % x for x in v) + "}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True, help="the .inc file (geomeTRIC logs to stdout)")
    a = ap.parse_args()
    import geometric
    import numpy as np
    import pyscf
    from pyscf import lib
    from pyscf.hessian import thermo
    lib.num_threads(a.threads)
    out = open(a.out, "w")
    out.write("// tools/gen_hessian_refs.py: pyscf %s, geomeTRIC %s; bohr, hartree, cm^-1, K, Pa\n"
              % (pyscf.__version__, geometric.__version__))
    for case in CASES:
        if a.only not in case[0]:
            continue
        m = minimum(case)
        mf = make_mf(m, case)
        if drop_small(case):  # DUSK's grid: no points of weight < 1e-15 (H-Ne)
            mf.grids.alignment = 0
            mf.grids.build(with_non0tab=True)
            keep = mf.grids.weights >= 1e-15
            print(case[0], "drops", int(np.sum(~keep)), "of", keep.size, "grid points", file=sys.stderr)
            mf.grids.coords, mf.grids.weights = mf.grids.coords[keep], mf.grids.weights[keep]
            mf.grids.non0tab = mf.grids.make_mask(m, mf.grids.coords)
            mf.grids.screen_index = mf.grids.non0tab
        e0 = mf.kernel()
        hobj = mf.Hessian()
        if case[0].endswith("_ri"):
            hobj.auxbasis_response = 2
        h = hobj.kernel()  # natm x natm x 3 x 3
        n = m.natm
        H = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        ha = thermo.harmonic_analysis(m, h, imaginary_freq=False)
        thermo.rotational_symmetry_number = lambda mol, s=case[5]: s
        th = []
        for T, p in STATES:
            t = thermo.thermo(mf, ha["freq_au"], T, p)
            th.append(fmt([T, p, t["ZPE"][0], t["E_tot"][0], t["H_tot"][0], t["S_tot"][0], t["G_tot"][0]]))
        zs = [Z[m.atom_symbol(i)] for i in range(n)]
        out.write('    {"%s", "%s", %d, %d, {%s}, %s, %.12f, %s, %s, %s, %s, %d, %.10f},\n' % (
            case[0], case[3], case[4], case[5], ", ".join(map(str, zs)), fmt(m.atom_coords().ravel()), e0,
            fmt(H.ravel()), fmt(np.asarray(ha["freq_wavenumber"]).real), th[0], th[1], mult(case),
            mf.spin_square()[0] if mult(case) > 1 else 0.0))
        out.flush()
        print(case[0], "done", "freq", ha["freq_wavenumber"], file=sys.stderr)
