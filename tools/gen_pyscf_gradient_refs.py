"""pyscf analytic nuclear gradients for tests/test_gradient.cpp (Linux only, pyscf 2.15.1 was used).
    python -I tools/gen_pyscf_gradient_refs.py [--only <part of an id>] [--threads 2] > rows.txt
prints one C++ initialiser row per case, {"id", {dE/dx1, dE/dy1, dE/dz1, dE/dx2, ...}} in hartree/bohr; paste the rows
into the table kPyscf of tests/test_gradient.cpp.

Comparable with DUSK because: the geometries below are the ones of the test file (angstrom, converted with bite's
constant and given to pyscf in bohr); pyscf reads DUSK's own data/basis/*.gbs (def2 ECP on iodine: pyscf's built-in
def2-svp ECP); functionals by the libxc names of src/dft/xc.cpp; DFT on an unpruned (150, 974) grid on every atom
with small_rho_cutoff = 0. DFT cases come twice: grid_response False (_gr0, pyscf's default) and True (_gr1).
VV10 functionals (VV10_XC below): the VV10 double integral on its own unpruned (75, 302) grid (mf.nlcgrids, the grid of
tools/gen_vv10_refs.py; --nlgrid changes it and adds _nl<r>x<a> to the id); pyscf's full nlc grid response with _gr1. --dusk-grid L,M builds DUSK's own grids in pyscf instead (dusk_grid below: the
Mura-Knowles radial rule, Lebedev orders, pruning and atom-size adjusted Becke partition of src/dft/grid.cpp make_grid at
grid_level L for XC and M for VV10; id suffix _duskLxM), so that the two programs integrate on the same points.
Density fitting (ids with _ri): mf.density_fit with DUSK's data/basis/def2-universal-jkfit.gbs as the auxiliary basis for J
and K, pyscf's gradient with the auxiliary-basis response (its default). pyscf fits a range-separated hybrid with both
full-range and long-range exchange (wB97X) as K(1/r) and K(erf), DUSK as K(1/r) and K(erfc): those two agree to the
fitting error only; a functional with short-range exchange alone (HSE06) is fitted with erfc by both.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_pyscf_orca_refs import BOHR_PER_ANGSTROM, XC, gbs  # noqa: E402

GEOM = {  # angstrom, as in tests/test_gradient.cpp
    "water": [("O", (0, 0, 0.117790)), ("H", (0.05, 0.755453, -0.471161)), ("H", (0, -0.80, -0.45))],
    "h2s": [("S", (0, 0, 0.10)), ("H", (0, 0.97, -0.82)), ("H", (0.10, -0.95, -0.85))],
    "ch3": [("C", (0, 0, 0.05)), ("H", (1.079, 0, 0)), ("H", (-0.5395, 0.934441, 0.10)), ("H", (-0.5395, -0.934441, -0.05))],
    "hi": [("I", (0, 0, 0)), ("H", (0.10, 0, 1.609))],
    "ar2": [("Ar", (0, 0, 0)), ("Ar", (0.10, -0.05, 3.76))],
}
# libxc names of src/dft/xc.cpp's VV10 aliases
VV10_XC = {"vv10": "gga_xc_vv10", "wb97x-v": "hyb_gga_xc_wb97x_v", "b97m-v": "mgga_xc_b97m_v", "wb97m-v": "hyb_mgga_xc_wb97m_v"}
# id, geometry, basis, method, unrestricted, multiplicity
CASES = [
    ("water_svp_hf", "water", "def2-svp", "hf", False, 1),
    ("water_tzvp_hf", "water", "def2-tzvp", "hf", False, 1),
    ("h2s_svp_hf", "h2s", "def2-svp", "hf", False, 1),
    ("ch3_svp_uhf", "ch3", "def2-svp", "hf", True, 2),
    ("hi_svp_hf", "hi", "def2-svp", "hf", False, 1),
    ("water_svp_lda", "water", "def2-svp", "lda", False, 1),
    ("water_svp_pbe", "water", "def2-svp", "pbe", False, 1),
    ("water_svp_b3lyp", "water", "def2-svp", "b3lyp", False, 1),
    ("water_svp_wb97x", "water", "def2-svp", "wb97x", False, 1),
    ("water_svp_tpss", "water", "def2-svp", "tpss", False, 1),
    ("h2s_svp_pbe", "h2s", "def2-svp", "pbe", False, 1),
    ("ch3_svp_pbe_uks", "ch3", "def2-svp", "pbe", True, 2),
    ("ch3_svp_b3lyp_uks", "ch3", "def2-svp", "b3lyp", True, 2),
    ("hi_svp_pbe", "hi", "def2-svp", "pbe", False, 1),
]
VV10_CASES = [
    ("water_svp_vv10", "water", "def2-svp", "vv10", False, 1),
    ("water_svp_wb97x-v", "water", "def2-svp", "wb97x-v", False, 1),
    ("water_svp_b97m-v", "water", "def2-svp", "b97m-v", False, 1),
    ("water_svp_wb97m-v", "water", "def2-svp", "wb97m-v", False, 1),
    ("ar2_svp_vv10", "ar2", "def2-svp", "vv10", False, 1),
    ("ch3_svp_wb97x-v_uks", "ch3", "def2-svp", "wb97x-v", True, 2),
]
AUX = "def2-universal-jkfit"

# src/dft/grid.cpp make_grid: radial points per level and row (H-He, Li-Ne, Na-Ar, K-Kr, Rb-Xe, Cs-Rn), the Lebedev
# ladder, the pruning bounds (units of the Bragg radius, angstrom table kBragg up to Ar) and region rules
DUSK_NRAD = [[30, 40, 50, 50, 70, 90], [45, 60, 70, 70, 90, 110], [60, 75, 90, 90, 110, 130],
             [90, 110, 130, 130, 130, 150], [150, 150, 200, 200, 200, 200]]
DUSK_LADDER = [50, 110, 194, 302, 434, 1454]
DUSK_BOUNDS = [(0.25, 0.5, 1.0, 4.5), (0.1667, 0.5, 0.9, 3.5), (0.1, 0.4, 0.8, 2.5)]
DUSK_BRAGG = [0.35, 1.40, 1.45, 1.05, 0.85, 0.70, 0.65, 0.60, 0.50, 1.50, 1.80, 1.50, 1.25, 1.10, 1.00, 1.00, 1.00, 1.80]


def dusk_row(z):
    return 0 if z <= 2 else 1 if z <= 10 else 2 if z <= 18 else 3 if z <= 36 else 4 if z <= 54 else 5


def dusk_grid(grids, mol, level):
    """DUSK's make_grid(mol, level) in a pyscf Grids object (Becke partition: pyscf's original_becke with the
    Treutler size adjustment on Bragg radii, which is DUSK's; DUSK also drops points of weight < 1e-15, which pyscf keeps)."""
    import numpy as np
    rule = [0, max(0, min(1, level - 1)), level - 1, level, level - 1]

    def radial(n, charge, *args, **kwargs):
        alpha = 7.0 if charge in (3, 4, 11, 12, 19, 20, 37, 38, 55, 56) else 5.0
        x = (np.arange(n) + 0.5) / n
        return -alpha * np.log(1 - x**3), 3 * alpha * x * x / ((1 - x**3) * n)

    def prune(charge, rads, n_ang):
        if level == 5:
            return [DUSK_LADDER[5]] * len(rads)
        R = DUSK_BRAGG[charge - 1] * BOHR_PER_ANGSTROM
        b = DUSK_BOUNDS[min(dusk_row(charge), 2)]
        return [DUSK_LADDER[rule[sum(1 for x in b if r >= x * R)]] for r in rads]

    grids.atom_grid = {mol.atom_symbol(i): (DUSK_NRAD[level - 1][dusk_row(mol.atom_charge(i))], DUSK_LADDER[level])
                       for i in range(mol.natm)}
    grids.radi_method, grids.prune = radial, prune
RI_CASES = [  # the same, density-fitted
    ("water_svp_lda_ri", "water", "def2-svp", "lda", False, 1),
    ("water_svp_pbe_ri", "water", "def2-svp", "pbe", False, 1),
    ("water_svp_tpss_ri", "water", "def2-svp", "tpss", False, 1),
    ("h2s_svp_pbe_ri", "h2s", "def2-svp", "pbe", False, 1),
    ("ch3_svp_pbe_uks_ri", "ch3", "def2-svp", "pbe", True, 2),
    ("hi_svp_pbe_ri", "hi", "def2-svp", "pbe", False, 1),
    ("water_svp_hf_ri", "water", "def2-svp", "hf", False, 1),
    ("water_tzvp_hf_ri", "water", "def2-tzvp", "hf", False, 1),
    ("h2s_svp_hf_ri", "h2s", "def2-svp", "hf", False, 1),
    ("ch3_svp_uhf_ri", "ch3", "def2-svp", "hf", True, 2),
    ("hi_svp_hf_ri", "hi", "def2-svp", "hf", False, 1),
    ("water_svp_b3lyp_ri", "water", "def2-svp", "b3lyp", False, 1),
    ("ch3_svp_b3lyp_uks_ri", "ch3", "def2-svp", "b3lyp", True, 2),
    ("water_svp_wb97x_ri", "water", "def2-svp", "wb97x", False, 1),
    ("water_svp_hse06_ri", "water", "def2-svp", "hyb_gga_xc_hse06", False, 1),
    ("ch3_svp_hse06_uks_ri", "ch3", "def2-svp", "hyb_gga_xc_hse06", True, 2),
]
# exact-integral partners of density-fitted cases that CASES does not hold
CASES += [
    ("water_svp_hse06", "water", "def2-svp", "hyb_gga_xc_hse06", False, 1),
    ("ch3_svp_hse06_uks", "ch3", "def2-svp", "hyb_gga_xc_hse06", True, 2),
]


def run(case, threads, grid=(150, 974), nlgrid=(75, 302), dgrid=None):
    from pyscf import dft, gto, lib, scf
    lib.num_threads(threads)
    cid, geom, basis, method, uhf, mult = case
    atoms = [(s, tuple(x * BOHR_PER_ANGSTROM for x in p)) for s, p in GEOM[geom]]
    syms = sorted({s for s, _ in atoms})
    mol = gto.M(atom=atoms, unit="Bohr", basis={s: gbs(basis, s) for s in syms}, spin=mult - 1,
                ecp={s: "def2-svp" for s in syms if gto.charge(s) > 36}, cart=False, verbose=0)
    if method == "hf":
        mf = (scf.UHF if uhf else scf.RHF)(mol)
    else:
        mf = (dft.UKS if uhf else dft.RKS)(mol)
        mf.xc = VV10_XC.get(method, XC.get(method, method)).upper()
        mf.grids.atom_grid, mf.grids.prune, mf.small_rho_cutoff = grid, None, 0
        if method in VV10_XC:
            mf.nlcgrids.atom_grid, mf.nlcgrids.prune = nlgrid, None
            if nlgrid != (75, 302):
                cid += "_nl%dx%d" % nlgrid
        if dgrid:
            dusk_grid(mf.grids, mol, dgrid[0])
            if method in VV10_XC:
                dusk_grid(mf.nlcgrids, mol, dgrid[1])
            cid += "_dusk%dx%d" % dgrid
        if grid != (150, 974):
            name_grid = "_g%dx%d" % grid
            cid = cid[:-3] + name_grid + "_ri" if cid.endswith("_ri") else cid + name_grid
    if cid.endswith("_ri"):
        mf = mf.density_fit(auxbasis={s: gbs(AUX, s) for s in syms})
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-9, 1e-14, 200
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(cid + ": SCF not converged")
    for gr in ([None] if method == "hf" else [False, True]):
        g = mf.nuc_grad_method()
        if gr is not None:
            g.grid_response = gr
        de = g.kernel()
        name = cid if gr is None else f"{cid}_gr{int(gr)}"
        print('    {"%s", {%s}},  // E = %.10f' % (name, ", ".join("%.12f" % x for x in de.ravel()), mf.e_tot), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--grid", default="150,974", help="radial,angular points per atom (grid convergence study)")
    ap.add_argument("--nlgrid", default="75,302", help="radial,angular points per atom of the VV10 grid")
    ap.add_argument("--dusk-grid", default="", help="DUSK grid_level,nl_grid_level: DUSK's grids instead of --grid/--nlgrid")
    a = ap.parse_args()
    for c in CASES + RI_CASES + VV10_CASES:
        if a.only in c[0]:
            run(c, a.threads, tuple(int(x) for x in a.grid.split(",")), tuple(int(x) for x in a.nlgrid.split(",")),
                tuple(int(x) for x in a.dusk_grid.split(",")) if a.dusk_grid else None)
