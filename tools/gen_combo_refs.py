"""pyscf references for the feature-combination tests of tests/test_combo.cpp (T1; Linux, pyscf 2.15.1, geomeTRIC 1.1.1).
    python -I tools/gen_combo_refs.py pcm|opt|hess|td|x2c [--only <part of an id>] [--threads 4] > tests/ref/combo_<kind>.inc
U7 (2026-12-19), Linux, pyscf 2.15.1: vv (wB97X-V water: PCM energy, FD Hessian of analytic gradients, geomeTRIC minimum), x2cx
(HBr sfX2C-1e with RI-JK, a field, wB97X-V), cosx (sgX: PCM, B2PLYP, X2C; also writes tests/ref/combo_cosx_hbr_grid.txt); rows of
vv --only water_wb97xv_pcm, x2cx and cosx -> combo_u7_e.inc, vv --only water_wb97xv_hess -> combo_u7_hess.inc, ..._opt -> combo_u7_opt.inc.
DFT grids: DUSK's own (dusk_grid), the weight cut-off as zero weights (rows removed would desynchronise pyscf's screening index).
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
from gen_pyscf_gradient_refs import dusk_grid, VV10_XC  # noqa: E402
import gen_x2c_refs  # noqa: E402

EPS = 78.3553
AUX = "def2-universal-jkfit"
GEOM = {  # angstrom; the distorted water of gen_pcm_refs.py, HI and HBr as the tests use them
    "water": [("O", (0, 0, 0.117790)), ("H", (0.05, 0.755453, -0.471161)), ("H", (0, -0.80, -0.45))],
    "water_sym": [("O", (0, 0, 0.117790)), ("H", (0, 0.755453, -0.471161)), ("H", (0, -0.755453, -0.471161))],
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



# ================================================================ U7 (2026-12-19): the cells T1 left untested
# Matched DFT grids: DUSK's own (dusk_grid) AND its weight cut-off (points of weight < 1e-15 are dropped, pyscf keeps them),
# for the XC grid and the VV10 grid (DUSK's VV10 level 1 with grid level 3). Results go to tests/ref/combo_u7_*.inc.
FIELD = (0.01, 0.0, 0.02)  # atomic units, electrons +F.r, nuclei -F.sum(Z R) (gen_pyscf_orca_refs.py)


def extend_bragg():
    """DUSK's Bragg radii for Z > 18 (src/dft/grid.cpp kBragg) into dusk_grid's table"""
    import re
    import gen_pyscf_gradient_refs as g
    body = (ROOT / "src" / "dft" / "grid.cpp").read_text().split("kBragg[118] = {")[1].split("};")[0]
    vals = [float(x) for x in re.findall(r"\d+\.\d*", re.sub(r"//[^\n]*", "", body))]
    assert len(vals) == 118 and vals[:18] == g.DUSK_BRAGG[:18], len(vals)
    g.DUSK_BRAGG[:] = vals


def cut_grids(mol, level, radial=0):
    """DUSK's grid of `level` (radial: DUSK's grid_radial_points, 0 = the table). Weights below 1e-15 are dropped (DUSK:
    1e-15/Z^3 for Z > 10 on the atom's own points; one global 1e-15/Z_max^3 here for heavy molecules, a difference of ~1e-15 Eh)"""
    from pyscf.dft import gen_grid
    zmax = max(mol.atom_charge(i) for i in range(mol.natm))
    cut = 1e-15 if zmax <= 10 else 1e-15 / zmax ** 3

    class CutGrids(gen_grid.Grids):
        def build(self, *a, **k):
            super().build(*a, **k)
            # zero weight = dropped point; removing the rows would leave pyscf's screening index (per block) out of step
            self.weights = self.weights * (self.weights >= cut)
            return self

    g = CutGrids(mol)
    dusk_grid(g, mol, level)
    if radial:
        g.atom_grid = {s: (radial, a) for s, (_, a) in g.atom_grid.items()}
    return g


def make_ks(mol, method, level=3, nl=1, radial=0, x2c=False, pcm=False, ri=False):
    """RKS on DUSK's grids (small_rho_cutoff 0); the VV10 grid only for functionals with a VV10 part"""
    from pyscf import dft
    mf = dft.RKS(mol)
    mf.xc = VV10_XC.get(method, XC.get(method, method)).upper() if method not in ("b2plyp",) else "0.53*HF+0.47*GGA_X_B88,0.73*GGA_C_LYP"
    mf.small_rho_cutoff = 0
    mf.grids = cut_grids(mol, level, radial)
    if mf.do_nlc():
        mf.nlcgrids = cut_grids(mol, nl)
    if x2c:
        mf = mf.sfx2c1e()
    if ri:
        mf = mf.density_fit(auxbasis={s: gbs(AUX, s) for s in sorted({mol.atom_symbol(i) for i in range(mol.natm)})})
    if pcm:
        mf = mf.PCM()
        mf.with_solvent.method, mf.with_solvent.eps, mf.with_solvent.lebedev_order = "C-PCM", EPS, 29
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-9, 1e-14, 200
    return mf


def add_field(mf, mol, F=FIELD):
    import numpy as np
    h, enuc = mf.get_hcore(), mol.energy_nuc()
    q, R = mol.atom_charges().astype(float), mol.atom_coords()
    mol.set_common_orig([0, 0, 0])
    h = h + np.einsum("x,xij->ij", np.array(F), mol.intor("int1e_r", comp=3))
    enuc -= np.array(F) @ (q @ R)
    mf.get_hcore = lambda *a, **k: h
    mf.energy_nuc = lambda *a, **k: enuc


def sgx_hf_like(mf, grid_file=None):
    """sgX with the settings of gen_cosx_refs.py (level 0, thrd 1e-10, optk off, overlap fit); returns the SCF object and the
    grid it uses (zero-weight padding dropped)"""
    from pyscf import sgx
    mf = sgx.sgx_fit(mf)
    d = mf.with_df
    d.grids_level_i = d.grids_level_f = 0
    d.grids_thrd = 1e-10
    d.use_opt_grids = True
    d.dfj, d.optk, d.direct_j = False, False, True
    d.fit_ovlp = True
    return mf


def sgx_grid(mol):
    from pyscf.sgx import sgx_jk
    g = sgx_jk.get_gridss(mol, 0, 1e-10, True)
    k = g.weights != 0
    return g.coords[k], g.weights[k]


def write_grid(path, coords, weights, what):
    with open(path, "w") as f:
        f.write("# tools/gen_combo_refs.py cosx: pyscf %s sgx_jk.get_gridss(%s, level 0, 1e-10, True); %d points: x y z w (bohr)\n"
                % (__import__("pyscf").__version__, what, weights.size))
        for c, w in zip(coords, weights):
            f.write("%r %r %r %r\n" % (float(c[0]), float(c[1]), float(c[2]), float(w)))


def pyscf_at(geom, x):
    from pyscf import gto
    syms = [s for s, _ in GEOM[geom]]
    b = {s: gbs("def2-svp", s) for s in sorted(set(syms))}
    return gto.M(atom=[(s, tuple(x[3 * i:3 * i + 3])) for i, s in enumerate(syms)], unit="Bohr", basis=b, cart=False, verbose=0)


# ---------------------------------------------------------------- VV10 (wB97X-V, water): PCM energy, FD Hessian, opt
def vv_rows(only):
    import numpy as np
    mol = build("water", ecp=False)
    if only in "water_wb97xv_pcm":
        mf = make_ks(mol, "wb97x-v", pcm=True)
        e = mf.kernel()
        assert mf.converged
        print('    {"water_wb97xv_pcm", %.12f, %.12f},' % (e, mf.with_solvent.e))
        sys.stdout.flush()
    if only in "water_wb97xv_hess":  # central differences (4th order, h = 0.01 bohr) of pyscf's analytic gradients
        mol0 = build("water_opt", ecp=False)
        x0 = mol0.atom_coords().ravel()

        def grad(x):
            m = pyscf_at("water_opt", x)
            mf = make_ks(m, "wb97x-v")
            mf.kernel()
            assert mf.converged
            g = mf.nuc_grad_method()
            g.grid_response = True
            return g.kernel().ravel(), mf.e_tot

        h, n = 0.01, x0.size
        H = np.zeros((n, n))
        for i in range(n):
            gs = []
            for k in (2, 1, -1, -2):
                x = x0.copy()
                x[i] += k * h
                gs.append(grad(x)[0])
            H[i] = (-gs[0] + 8 * gs[1] - 8 * gs[2] + gs[3]) / (12 * h)
        e0 = grad(x0)[1]
        print("    // asymmetry of the FD Hessian: %.2e" % np.abs(H - H.T).max())
        print('    {"water_wb97xv_hess", {8, 1, 1}, %s, %.12f, {%s}},' % (fmt(x0), e0, ", ".join("%.12e" % v for v in (H + H.T).ravel() / 2)))
        sys.stdout.flush()
    if only in "water_wb97xv_opt":
        from pyscf.geomopt.geometric_solver import kernel
        mol0 = build("water_opt", ecp=False)
        mf = make_ks(mol0, "wb97x-v")
        g = mf.nuc_grad_method()
        g.grid_response = True
        conv, m = kernel(g, maxsteps=200, **TIGHT)
        assert conv
        m.verbose = 0
        mf2 = make_ks(m, "wb97x-v")
        e = mf2.kernel()
        print('    {"water_wb97xv_opt", {8, 1, 1}, %s, %s, %.10f},' % (fmt(mol0.atom_coords().ravel()), fmt(m.atom_coords().ravel()), e))
        sys.stdout.flush()


# ---------------------------------------------------------------- X2C with RI-JK, VV10 and a field (HBr, DZP-DKH)
def x2cx_rows(only):
    extend_bragg()
    mol = build("hbr", x2c_basis=True)
    for cid, kind in [("hbr_x2c_ri", "ri"), ("hbr_x2c_field", "field"), ("hbr_x2c_wb97xv", "vv10")]:
        if only not in cid:
            continue
        if kind == "vv10":
            mf = make_ks(mol, "wb97x-v", level=3, nl=1, x2c=True)
        else:
            mf = make_mf(mol, "hf", ri=kind == "ri", x2c=True)
            if kind == "field":
                add_field(mf, mol)
        e = mf.kernel()
        assert mf.converged, cid
        print('    {"%s", %.12f, 0.0},' % (cid, e))
        sys.stdout.flush()


# ---------------------------------------------------------------- COSX: DUSK's CosxBuilder on pyscf's sgX grid, with PCM, X2C, a double hybrid
def cosx_rows(only):
    import numpy as np
    from pyscf import mp
    wmol = build("water_sym", ecp=False)
    if only in "water_hf_pcm_cosx":
        mf = sgx_hf_like(make_mf(wmol, "hf", pcm=True))
        e = mf.kernel()
        assert mf.converged
        print('    {"water_hf_pcm_cosx", %.12f, %.12f},' % (e, mf.with_solvent.e))
    if only in "water_b2plyp_cosx":
        mf = sgx_hf_like(make_ks(wmol, "b2plyp"))
        e = mf.kernel()
        assert mf.converged
        import numpy as np
        from pyscf import scf
        ref = scf.RHF(wmol)  # exact integrals, the KS orbitals and eigenvalues of the sgX run (as DUSK's double_hybrid)
        ref.mo_coeff, ref.mo_occ, ref.mo_energy = mf.mo_coeff, mf.mo_occ, mf.mo_energy
        m = mp.MP2(ref, frozen=1)
        eris = m.ao2mo()
        eris.fock, eris.mo_energy = np.diag(mf.mo_energy)[1:, 1:], mf.mo_energy[1:]
        m.kernel(eris=eris)
        print('    // E_scf %.12f, MP2 correlation (unscaled) %.12f' % (e, m.e_corr))
        print('    {"water_b2plyp_cosx", %.12f, %.12f},' % (e, 0.27 * m.e_corr))
    if only in "hbr_x2c_hf_cosx":
        hmol = build("hbr", x2c_basis=True)
        c, w = sgx_grid(hmol)
        write_grid(str(ROOT / "tests" / "ref" / "combo_cosx_hbr_grid.txt"), c, w, "HBr DZP-DKH")
        mf = sgx_hf_like(make_mf(hmol, "hf", x2c=True))
        e = mf.kernel()
        assert mf.converged
        print('    {"hbr_x2c_hf_cosx", %.12f, 0.0},' % e)
    sys.stdout.flush()

# ================================================================ V4 (2026-12-19): TDDFT with a field and point charges
# water (the distorted geometry of gen_pcm_refs.py), def2-SVP, singlets, four lowest roots; the field (FIELD) and the point
# charges (PCHARGES, bohr) enter the hcore of the SCF; DFT on DUSK's grid 3 with the weight cut-off (make_ks).
PCHARGES = [(0.5, (0.0, 0.0, 5.0)), (-0.3, (2.0, -1.0, -4.0))]


def add_point_charges(mf, mol, charges=PCHARGES):
    import numpy as np
    h, enuc = mf.get_hcore(), mol.energy_nuc()
    q, R = mol.atom_charges().astype(float), mol.atom_coords()
    for c, pos in charges:
        v = mol.intor("int1e_grids", grids=np.array([pos]))[0]
        h = h - c * v
        enuc += c * sum(q[i] / np.linalg.norm(R[i] - np.array(pos)) for i in range(len(q)))
    mf.get_hcore = lambda *a, **k: h
    mf.energy_nuc = lambda *a, **k: enuc


def tdf_rows(only):
    for cid, method, field, pc in [("water_hf_field", "hf", True, False), ("water_hf_pc", "hf", False, True),
                                   ("water_pbe_field_pc", "pbe", True, True)]:
        if only not in cid:
            continue
        mol = build("water", ecp=False)
        mf = make_mf(mol, "hf") if method == "hf" else make_ks(mol, "pbe")
        if field:
            add_field(mf, mol)
        if pc:
            add_point_charges(mf, mol)
        mf.kernel()
        assert mf.converged, cid
        out = []
        for kind in ("TDA", "TDHF" if method == "hf" else "TDDFT"):
            td = getattr(mf, kind)()
            td.nstates, td.conv_tol, td.max_cycle, td.singlet = 4, 1e-10, 200, True
            td.kernel()
            assert all(td.converged[:4]), (cid, kind)
            out.append("{" + ", ".join("%.12f" % x for x in td.e[:4]) + "}")
        print('    {"%s", %s, %s},' % (cid, out[0], out[1]))
        sys.stdout.flush()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["pcm", "opt", "hess", "td", "x2c", "vv", "x2cx", "cosx", "tdf"])
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    import pyscf
    from pyscf import lib
    lib.num_threads(a.threads)
    print("// tools/gen_combo_refs.py %s: pyscf %s; bohr, hartree" % (a.kind, pyscf.__version__))
    {"pcm": pcm_rows, "opt": opt_rows, "hess": hess_rows, "td": td_rows, "x2c": x2c_rows, "vv": vv_rows, "x2cx": x2cx_rows, "cosx": cosx_rows, "tdf": tdf_rows}[a.kind](a.only)
