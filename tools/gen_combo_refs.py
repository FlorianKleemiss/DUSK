"""pyscf references for the feature-combination tests of tests/test_combo.cpp (T1; Linux, pyscf 2.15.1, geomeTRIC 1.1.1).
    python -I tools/gen_combo_refs.py pcm|opt|hess|td|x2c [--only <part of an id>] [--threads 4] > tests/ref/combo_<kind>.inc
One C++ initialiser row per case; hartree, bohr.
  pcm:  {"id", E_total, E_solvent, E_mp2_total, E_ccsd_total}   (the MP2/CCSD columns are NaN where not computed)
  opt:  {"id", {Z...}, {start xyz}, {minimum xyz}, E_min}       geomeTRIC, very tight criteria of tools/gen_opt_refs.py
  hess: {"id", {Z...}, {xyz}, E0, {H 3N x 3N row-major}}        pyscf's analytic Hessian at the (non-stationary) geometry: the
                                                                finite differences of analytic gradients are the same matrix
  td:   {"id", {tda singlets}, {rpa singlets}}                  four lowest roots (HI)
  x2c:  {"id", E_HF, E_MP2, E_CCSD, {tda}, {tdhf}}              HBr, sfX2C-1e reference
Conventions of the other generators: basis from DUSK's data/basis/*.gbs (gbs of gen_pyscf_orca_refs.py), geometries in angstrom
converted with bite's constant, SCF conv_tol 1e-12, conv_tol_grad 1e-9, direct_scf_tol 1e-14. Auxiliary basis of density
fitting: DUSK's def2-universal-jkfit. PCM: C-PCM, eps 78.3553, Bondi x 1.2, Lebedev order 29 (302 points), as gen_pcm_refs.py.
DFT with light atoms only: DUSK's grid level 3 (dusk_grid: Mura-Knowles radial rule alpha 5 / 7, pruning, weight cut-off) and
small_rho_cutoff 0, so the total energies are comparable (S3/S6 lesson). Iodine cases: the converged grid pyscf (400, 1454)
unpruned, grids.cutoff 1e-300, small_rho_cutoff 0, matched by DUSK's level 5 with 400 radial points (tools/gen_dh_refs.py);
the ECP is pyscf's def2-SVP one. X2C: tests/ref/dzp-dkh.gbs, sfx2c1e with pyscf's defaults (tools/gen_x2c_refs.py).
A failure is a result: written as NaN with the message in a comment, never filled in by hand."""
import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from gen_pyscf_orca_refs import BOHR_PER_ANGSTROM, XC, gbs  # noqa: E402
from gen_pyscf_gradient_refs import dusk_grid  # noqa: E402
import gen_x2c_refs  # noqa: E402

EPS = 78.3553
AUX = "def2-universal-jkfit"
GEOM = {  # angstrom; the distorted water of gen_pcm_refs.py, HI and HBr as the tests use them
    "water": [("O", (0, 0, 0.117790)), ("H", (0.05, 0.755453, -0.471161)), ("H", (0, -0.80, -0.45))],
    "water_opt": [("O", (0, 0, 0.12)), ("H", (0.02, 0.80, -0.50)), ("H", (0, -0.78, -0.47))],
    "hi": [("I", (0, 0, 0)), ("H", (0.10, 0, 1.609))],
    "hi_opt": [("I", (0, 0, 0)), ("H", (0, 0, 1.70))],
    "hbr": [("Br", (0, 0, 0)), ("H", (0, 0, 1.45))],
}
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "Br": 35, "I": 53}


def build(geom, basis="def2-svp", ecp=True, x2c_basis=False):
    from pyscf import gto
    atoms = [(s, tuple(x * BOHR_PER_ANGSTROM for x in p)) for s, p in GEOM[geom]]
    syms = sorted({s for s, _ in atoms})
    b = {s: (gen_x2c_refs.gbs(s) if x2c_basis else gbs(basis, s)) for s in syms}
    return gto.M(atom=atoms, unit="Bohr", basis=b, cart=False, verbose=0,
                 ecp={s: "def2-svp" for s in syms if ecp and gto.charge(s) > 36})


def make_mf(mol, method="hf", ri=False, pcm=False, x2c=False, grid="dusk"):
    from pyscf import dft, scf
    if method == "hf":
        mf = scf.RHF(mol)
    else:
        mf = dft.RKS(mol)
        mf.xc = XC.get(method, method).upper()
        mf.small_rho_cutoff = 0
        if grid == "dusk":
            dusk_grid(mf.grids, mol, 3)
        else:  # the converged grid
            mf.grids.atom_grid, mf.grids.prune, mf.grids.cutoff = (400, 1454), None, 1e-300
    if x2c:
        mf = mf.sfx2c1e()
    if ri:
        mf = mf.density_fit(auxbasis={s: gbs(AUX, s) for s in sorted({mol.atom_symbol(i) for i in range(mol.natm)})})
    if pcm:
        mf = mf.PCM()
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.eps = EPS
        mf.with_solvent.lebedev_order = 29
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-9, 1e-14, 200
    return mf


def nan_row(cid, ncols):
    return '    {"%s", %s},' % (cid, ", ".join(["NAN"] * ncols))


# ---------------------------------------------------------------- pcm
PCM_CASES = [  # id, geometry, method, ri, x2c, correlation, basis kind
    ("water_hf_pcm_ri", "water", "hf", True, False, False),
    ("water_pbe_pcm_ri", "water", "pbe", True, False, False),
    ("hi_hf_pcm_ecp", "hi", "hf", False, False, False),
    ("hi_hf_pcm_ecp_ri", "hi", "hf", True, False, False),
    ("hbr_hf_pcm_x2c", "hbr", "hf", False, True, False),
    ("water_hf_pcm_mp2_ccsd", "water", "hf", False, False, True),
]


def pcm_rows(only):
    for cid, geom, method, ri, x2c, corr in PCM_CASES:
        if only not in cid:
            continue
        mol = build(geom, x2c_basis=x2c)
        grid = "dusk" if geom == "water" else "converged"
        mf = make_mf(mol, method, ri=ri, pcm=True, x2c=x2c, grid=grid)
        e = mf.kernel()
        assert mf.converged, cid
        mp2 = ccsd = math.nan
        if corr:
            from pyscf import cc, mp
            m = mp.MP2(mf)
            m.kernel()
            mp2 = m.e_tot
            c = cc.CCSD(mf)
            c.conv_tol, c.conv_tol_normt = 1e-11, 1e-9
            c.kernel()
            assert c.converged
            ccsd = c.e_tot
        num = lambda x: "NAN" if math.isnan(x) else "%.12f" % x  # noqa: E731
        print('    {"%s", %.12f, %.12f, %s, %s},' % (cid, e, mf.with_solvent.e, num(mp2), num(ccsd)))
        sys.stdout.flush()


# ---------------------------------------------------------------- opt
TIGHT = {"convergence_energy": 1e-9, "convergence_grms": 1e-6, "convergence_gmax": 1.5e-6,
         "convergence_drms": 1e-5, "convergence_dmax": 1.5e-5}
OPT_CASES = [  # id, geometry, ri, pcm
    ("water_hf_ri", "water_opt", True, False),
    ("hi_hf_ecp", "hi_opt", False, False),
    ("water_hf_pcm", "water_opt", False, True),
]


def fmt(v):
    return "{" + ", ".join("%.10f" % x for x in v) + "}"


def opt_rows(only):
    from pyscf.geomopt.geometric_solver import kernel
    for cid, geom, ri, pcm in OPT_CASES:
        if only not in cid:
            continue
        mol0 = build(geom)
        g = make_mf(mol0, "hf", ri=ri, pcm=pcm).nuc_grad_method()
        conv, m = kernel(g, maxsteps=200, **TIGHT)
        assert conv, cid
        m.verbose = 0
        e = make_mf(m, "hf", ri=ri, pcm=pcm).kernel()
        zs = [Z[mol0.atom_symbol(i)] for i in range(mol0.natm)]
        print('    {"%s", {%s}, %s, %s, %.10f},' % (cid, ", ".join(map(str, zs)), fmt(mol0.atom_coords().ravel()),
                                                    fmt(m.atom_coords().ravel()), e))
        sys.stdout.flush()


# ---------------------------------------------------------------- hessian
HESS_CASES = [("water_hf_ri", "water_opt", True, False), ("hi_hf_ecp", "hi", False, False), ("water_hf_pcm", "water_opt", False, True)]


def hess_rows(only):
    for cid, geom, ri, pcm in HESS_CASES:
        if only not in cid:
            continue
        mol = build(geom)
        mf = make_mf(mol, "hf", ri=ri, pcm=pcm)
        e = mf.kernel()
        assert mf.converged
        H = mf.Hessian().kernel()  # (natm, natm, 3, 3)
        n = mol.natm
        flat = H.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
        zs = [Z[mol.atom_symbol(i)] for i in range(n)]
        print('    {"%s", {%s}, %s, %.12f, %s},' % (cid, ", ".join(map(str, zs)), fmt(mol.atom_coords().ravel()), e,
                                                    "{" + ", ".join("%.12e" % x for x in flat.ravel()) + "}"))
        sys.stdout.flush()


# ---------------------------------------------------------------- tddft
def td_rows(only):
    for cid, method in [("hi_hf_ecp", "hf"), ("hi_pbe_ecp", "pbe")]:
        if only not in cid:
            continue
        mol = build("hi")
        mf = make_mf(mol, method, grid="converged")
        mf.kernel()
        assert mf.converged
        out = []
        for kind in ("TDA", "TDHF" if method == "hf" else "TDDFT"):
            td = getattr(mf, kind)()
            td.nstates, td.conv_tol, td.max_cycle, td.singlet = 5, 1e-10, 200, True
            td.kernel()
            assert all(td.converged[:4]), (cid, kind)
            out.append("{" + ", ".join("%.12f" % x for x in td.e[:4]) + "}")
        print('    {"%s", %s, %s},' % (cid, out[0], out[1]))
        sys.stdout.flush()


# ---------------------------------------------------------------- x2c (post-HF and TDHF on an sfX2C-1e reference)
def x2c_rows(only):
    if only not in "hbr_x2c":
        return
    from pyscf import cc, mp
    mol = build("hbr", x2c_basis=True)
    mf = make_mf(mol, "hf", x2c=True)
    e = mf.kernel()
    assert mf.converged
    m = mp.MP2(mf)
    m.kernel()
    c = cc.CCSD(mf)
    c.conv_tol, c.conv_tol_normt = 1e-11, 1e-9
    c.kernel()
    assert c.converged
    import numpy as np
    from pyscf import tdscf  # noqa: F401
    A, B = mf.TDHF().get_ab()  # restricted: singlet matrices (nocc, nvir, nocc, nvir)
    n = A.shape[0] * A.shape[1]
    A, B = A.reshape(n, n), B.reshape(n, n)
    wm, U = np.linalg.eigh(A - B)
    h = U @ np.diag(np.sqrt(wm)) @ U.T
    out = ["{" + ", ".join("%.12f" % x for x in np.linalg.eigvalsh(A)[:4]) + "}",
           "{" + ", ".join("%.12f" % x for x in np.sqrt(np.linalg.eigvalsh(h @ (A + B) @ h))[:4]) + "}"]
    print('    {"hbr_x2c", %.12f, %.12f, %.12f, %s, %s},' % (e, m.e_tot, c.e_tot, out[0], out[1]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["pcm", "opt", "hess", "td", "x2c"])
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import pyscf
    from pyscf import lib
    lib.num_threads(a.threads)
    print("// tools/gen_combo_refs.py %s: pyscf %s; bohr, hartree" % (a.kind, pyscf.__version__))
    {"pcm": pcm_rows, "opt": opt_rows, "hess": hess_rows, "td": td_rows, "x2c": x2c_rows}[a.kind](a.only)
