"""Open-shell COSX (sgX) references from pyscf for tests/test_cosx_open.cpp (S6): UHF and UKS-B3LYP energies of CH3, NH2 and
HI+ (def2-SVP; iodine with its ECP) on pyscf's own sgX grid, as tools/gen_cosx_refs.py does for water.

Writes tests/ref/cosx_open_<id>_grid.txt (pyscf sgx_jk.get_gridss level 0, grids_thrd 1e-10, ORCA-optimised grids; zero-weight
padding dropped; x y z w in bohr) and tests/ref/cosx_open_pyscf.inc, one row per molecule:
  {"id", charge, multiplicity, {Z...}, {xyz (bohr)...}, hf_exact, hf_fit, hf_nofit, b3_exact, b3_fit, b3_nofit, <S^2> of hf_fit,
   <S^2> of b3_fit},
total energies (hartree). The sgX runs use exactly that grid with exact J (direct_j, no dfj), the non-P-junction K path
(optk = False) and the overlap fit on/off; the B3LYP XC grid is DUSK's grid_level 3 (dusk_grid of
tools/gen_pyscf_gradient_refs.py: Mura-Knowles radial rule, pruning, weight cut-off), so the total energies are comparable;
not for HI+ (iodine: no pruning rows in dusk_grid), whose B3LYP numbers are only used as E(sgX) - E(exact).
Basis sets are read from DUSK's data/basis/*.gbs (gbs of tools/gen_pyscf_orca_refs.py).

Run: python -I tools/gen_cosx_open_refs.py <repo root> [--threads 8]   (pyscf 2.15.1)
"""
import sys
from pathlib import Path

import numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_pyscf_orca_refs import BOHR_PER_ANGSTROM, gbs  # noqa: E402
from gen_pyscf_gradient_refs import dusk_grid  # noqa: E402

import pyscf  # noqa: E402
from pyscf import dft, gto, lib, scf, sgx  # noqa: E402
from pyscf.sgx import sgx_jk  # noqa: E402

root = sys.argv[1] if len(sys.argv) > 1 else "."
lib.num_threads(int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 8)
LEVEL, THRD = 0, 1e-10
CASES = [  # id, atoms (angstrom), charge, multiplicity
    ("ch3", [("C", (0, 0, 0)), ("H", (1.079, 0, 0)), ("H", (-0.5395, 0.934441, 0)), ("H", (-0.5395, -0.934441, 0))], 0, 2),
    ("nh2", [("N", (0, 0, 0)), ("H", (0, 0.7989, 0.6356)), ("H", (0, -0.7989, 0.6356))], 0, 2),
    ("hi_cation", [("I", (0, 0, 0)), ("H", (0.10, 0, 1.609))], 1, 2),
]
only = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ""


def build(atoms, charge, mult):
    a = [(s, tuple(x * BOHR_PER_ANGSTROM for x in p)) for s, p in atoms]
    syms = sorted({s for s, _ in a})
    return gto.M(atom=a, unit="Bohr", basis={s: gbs("def2-svp", s) for s in syms}, charge=charge, spin=mult - 1,
                 ecp={s: "def2-svp" for s in syms if gto.charge(s) > 36}, cart=False, verbose=0)


def run(mol, hf, fit, coords):
    mf = scf.UHF(mol) if hf else dft.UKS(mol, xc="hyb_gga_xc_b3lyp")
    if not hf and max(mol.atom_charges()) <= 18:  # dusk_grid has no pruning rows beyond argon: HI+ uses pyscf's grid, compared as
        dusk_grid(mf.grids, mol, 3)                 # E(sgX) - E(exact K) (tests/test_cosx_open.cpp)
        mf.small_rho_cutoff = 0
    if fit is not None:
        mf = sgx.sgx_fit(mf)
        d = mf.with_df
        d.grids_level_i = d.grids_level_f = LEVEL
        d.grids_thrd = THRD
        d.use_opt_grids = True
        d.dfj, d.optk, d.direct_j = False, False, True
        d.fit_ovlp = fit
    mf.conv_tol, mf.max_cycle = 1e-10, 500
    for shift in (0.1, 0.3, 0.6, 1.0):  # degenerate pi states (HI+) need a level shift now and then
        mf.level_shift = shift
        e = mf.kernel()
        if mf.converged:
            break
    assert mf.converged, (hf, fit)
    if fit is not None:
        g = mf.with_df.grids
        assert numpy.allclose(g.coords[g.weights != 0], coords, atol=0, rtol=0)
    return e, mf.spin_square()[0]


rows = []
for cid, atoms, charge, mult in CASES:
    if only not in cid:
        continue
    mol = build(atoms, charge, mult)
    grids = sgx_jk.get_gridss(mol, LEVEL, THRD, True)
    keep = grids.weights != 0
    coords, weights = grids.coords[keep], grids.weights[keep]
    with open(f"{root}/tests/ref/cosx_open_{cid}_grid.txt", "w") as f:
        f.write(f"# pyscf {pyscf.__version__} sgx_jk.get_gridss({cid} def2-SVP, level {LEVEL}, {THRD}, use_opt_grids=True); "
                f"{weights.size} points: x y z w (bohr)\n")
        for c, w in zip(coords, weights):
            f.write(f"{float(c[0])!r} {float(c[1])!r} {float(c[2])!r} {float(w)!r}\n")
    v = {}
    for hf in (True, False):
        t = "hf" if hf else "b3"
        v[t + "_exact"], _ = run(mol, hf, None, coords)
        v[t + "_fit"], v[t + "_s2"] = run(mol, hf, True, coords)
        v[t + "_nofit"], _ = run(mol, hf, False, coords)
    print(cid, weights.size, v, file=sys.stderr)
    zs = [gto.charge(s) for s, _ in atoms]
    rows.append('    {"%s", %d, %d, {%s}, {%s}, %.12f, %.12f, %.12f, %.12f, %.12f, %.12f, %.10f, %.10f},\n' % (
        cid, charge, mult, ", ".join(map(str, zs)), ", ".join("%.12f" % x for x in mol.atom_coords().ravel()),
        v["hf_exact"], v["hf_fit"], v["hf_nofit"], v["b3_exact"], v["b3_fit"], v["b3_nofit"], v["hf_s2"], v["b3_s2"]))
with open(f"{root}/tests/ref/cosx_open_pyscf.inc", "w") as f:
    f.write(f"// tools/gen_cosx_open_refs.py, pyscf {pyscf.__version__}: total UHF and UKS-B3LYP energies (hartree), def2-SVP\n")
    f.writelines(rows)
