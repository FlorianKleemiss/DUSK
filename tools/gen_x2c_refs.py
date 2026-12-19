"""Spin-free X2C-1e references for tests/test_x2c.cpp ("x2c: ...").

    python -I tools/gen_x2c_refs.py gbs              tests/ref/dzp-dkh.gbs (H, Br, Ag, I) from pyscf's library
    python -I tools/gen_x2c_refs.py refs [threads]   tests/ref/x2c_pyscf.inc
    python -I tools/gen_x2c_refs.py rows threads method [id]   only the rows of one method (hf, pbe) [and case id], printed
    python -I tools/gen_x2c_refs.py grads [threads]  tests/ref/x2c_grad_pyscf.inc (gradients, HBr minimum)

gbs: pyscf 2.15.1's `dzp-dkh` (all-electron, contracted; general contractions split into one shell per coefficient
column, zero coefficients dropped, numbers written with repr: exact round trip).
refs: pyscf reads the basis back from tests/ref/dzp-dkh.gbs, so both programs use the same file (segmented shells
sharing exponents: pyscf's decontract_basis merges them per atom and l, as DUSK does). Coordinates tests/ref/geom/*.xyz
in Angstrom converted to bohr with bite's constant. X2C: `scf.RHF(mol).sfx2c1e()` (or UHF/RKS) with pyscf's defaults
(approx '1e', xuncontract True, point nuclei, LIGHT_SPEED 137.03599967994); the non-relativistic energy of the same
case is stored as well. DFT: PBE (libxc gga_x_pbe + gga_c_pbe) on (400, 1454) unpruned, grids.cutoff 1e-300,
small_rho_cutoff 0: a converged grid, matched by DUSK's level 5 with 400 radial points (docs/crosscheck.md, "Grid for
heavy elements": 1e-10 Eh for all-electron AgH and HI). conv_tol 1e-12, conv_tol_grad 1e-8, direct_scf_tol 1e-14.
Run with pyscf 2.15.1 on the AKL cluster in a Slurm job (the PBE cases take minutes).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOHR_PER_ANGSTROM = 1.8897261246257702  # bite::bohr_per_angstrom
LETTER = "SPDFGHI"
GBS = ROOT / "tests" / "ref" / "dzp-dkh.gbs"
ELEMENTS = ["H", "Br", "Ag", "I", "C"]  # C appended 2026-12-19 for CH3I (V6); the others unchanged

# id, xyz, charge, multiplicity, method
CASES = [("hbr", "hbr.xyz", 0, 1, "hf"), ("hbr", "hbr.xyz", 0, 1, "pbe"),
         ("agh", "agh.xyz", 0, 1, "hf"), ("agh", "agh.xyz", 0, 1, "pbe"),
         ("hi", "hi.xyz", 0, 1, "hf"), ("hi", "hi.xyz", 0, 1, "pbe"),
         ("hi_cation", "hi.xyz", 1, 2, "hf")]


def write_gbs():
    from pyscf import gto
    out = ["!----------------------------------------------------------------------",
           "! Basis set: DZP-DKH (all-electron, for Douglas-Kroll-Hess and X2C Hamiltonians), H, Br, Ag, I, C",
           "! Source: the basis library of PySCF 2.15.1 (https://github.com/pyscf/pyscf, Apache License 2.0,",
           "! Copyright The PySCF Developers, file dzp-dkh.dat), converted to Gaussian94 format by",
           "! tools/gen_x2c_refs.py gbs: general contractions split into one shell per coefficient column, zero",
           "! coefficients dropped.",
           "! References (as in pyscf's file): H, C, Br: F. E. Jorge, A. Canal Neto, G. G. Camiletti, S. F. Machado,",
           "! J. Chem. Phys. 130, 064108 (2009). Ag, I: C. L. Barros, P. J. P. de Oliveira, F. E. Jorge, A. Canal Neto,",
           "! M. Campos, Mol. Phys. 108, 1965 (2010).",
           "!----------------------------------------------------------------------", ""]
    for sym in ELEMENTS:
        shells = gto.basis.load("dzp-dkh", sym)
        out.append("%-6s 0" % sym)
        for sh in shells:
            l, prims = sh[0], sh[1:]
            if not isinstance(prims[0], list):  # kappa entry
                prims = prims[1:]
            for col in range(1, len(prims[0])):
                rows = [(p[0], p[col]) for p in prims if p[col] != 0]
                out.append("%s %4d   1.00" % (LETTER[l], len(rows)))
                out += ["  %r  %r" % (e, c) for e, c in rows]
        out.append("****")
    GBS.write_text("\n".join(out) + "\n")


def gbs(sym, path=GBS):
    lines = path.read_text().splitlines()
    i = next(k for k, s in enumerate(lines) if s.split()[1:] == ["0"] and s.split()[0].lower() == sym.lower()) + 1
    out = []
    while not lines[i].startswith("****"):
        t, n = lines[i].split()[:2]
        out.append([LETTER.index(t.upper())] + [[float(x) for x in lines[i + 1 + k].split()] for k in range(int(n))])
        i += 1 + int(n)
    return out


def atoms_bohr(xyz):
    lines = (ROOT / "tests" / "ref" / "geom" / xyz).read_text().splitlines()
    rows = [(t[0], tuple(map(float, t[1:4]))) for t in (s.split() for s in lines[2:2 + int(lines[0])])]
    return [(s.capitalize(), tuple(x * BOHR_PER_ANGSTROM for x in p)) for s, p in rows]


def energy(mol, method, x2c):
    from pyscf import dft, scf
    uhf = mol.spin != 0
    if method == "hf":
        mf = (scf.UHF if uhf else scf.RHF)(mol)
    else:
        mf = (dft.UKS if uhf else dft.RKS)(mol)
        mf.xc = "gga_x_pbe,gga_c_pbe"
        mf.grids.atom_grid, mf.grids.prune, mf.grids.cutoff, mf.small_rho_cutoff = (400, 1454), None, 1e-300, 0
    if x2c:
        mf = mf.sfx2c1e()
        assert mf.with_x2c.approx == "1e" and mf.with_x2c.xuncontract and mf.with_x2c.basis is None
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-8, 1e-14, 200
    e = mf.kernel()
    if not mf.converged:
        raise RuntimeError("pyscf did not converge")
    return e


def refs(threads, only=None, only_id=None):
    import pyscf
    from pyscf import gto, lib
    assert pyscf.__version__ == "2.15.1", pyscf.__version__
    assert lib.param.LIGHT_SPEED == 137.03599967994
    lib.num_threads(threads)
    rows = []
    for cid, xyz, charge, mult, method in CASES:
        if (only and method != only) or (only_id and cid != only_id):
            continue
        atoms = atoms_bohr(xyz)
        mol = gto.M(atom=atoms, unit="Bohr", basis={s: gbs(s) for s, _ in atoms}, charge=charge, spin=mult - 1,
                    cart=False, verbose=0)
        ex, en = energy(mol, method, True), energy(mol, method, False)
        rows.append('{"%s", "%s", %d, %d, "%s", %r, %r},' % (cid, xyz, charge, mult, method, float(ex), float(en)))
        print(rows[-1], flush=True)
    if only:
        return
    head = ["// tools/gen_x2c_refs.py refs (pyscf %s): id, xyz, charge, multiplicity, method, E(sfX2C-1e), E(non-relativistic)"
            % pyscf.__version__]
    (ROOT / "tests" / "ref" / "x2c_pyscf.inc").write_text("\n".join(head + rows) + "\n")


# gradients (V6, 2026-12-19): id, xyz, basis file (relative to the repository), charge, multiplicity, method
GRAD_CASES = [("hbr_svp", "hbr_tilt.xyz", "data/basis/def2-svp.gbs", 0, 1, "hf"),
              ("hbr_svp", "hbr_tilt.xyz", "data/basis/def2-svp.gbs", 0, 1, "pbe"),
              ("hi", "hi_tilt.xyz", "tests/ref/dzp-dkh.gbs", 0, 1, "hf"),
              ("hi", "hi_tilt.xyz", "tests/ref/dzp-dkh.gbs", 0, 1, "pbe"),
              ("hi_cation", "hi_tilt.xyz", "tests/ref/dzp-dkh.gbs", 1, 2, "hf"),
              ("ch3i", "ch3i.xyz", "tests/ref/dzp-dkh.gbs", 0, 1, "hf"),
              ("ch3i", "ch3i.xyz", "tests/ref/dzp-dkh.gbs", 0, 1, "pbe")]


def make_mol(atoms, basis_file, charge, mult):
    from pyscf import gto
    return gto.M(atom=atoms, unit="Bohr", basis={s: gbs(s, ROOT / basis_file) for s, _ in atoms}, charge=charge,
                 spin=mult - 1, cart=False, verbose=0)


def gradient(mol, method, x2c):
    """E and the analytic gradient of pyscf (sfx2c1e: pyscf.x2c.sfx2c1e_grad, the exact derivative of the decoupling);
    DFT with the grid response on the (400, 1454) unpruned grid of energy(), but with pyscf's default grids.cutoff and
    small_rho_cutoff: with grids.cutoff = 1e-300 pyscf 2.15.1's grid-response gradient is wrong by 0.04 Eh/bohr on
    HBr def2-SVP PBE (the energy and the gradient without grid response are unaffected; checked 2026-12-19)."""
    from pyscf import dft, scf
    uhf = mol.spin != 0
    if method == "hf":
        mf = (scf.UHF if uhf else scf.RHF)(mol)
    else:
        mf = (dft.UKS if uhf else dft.RKS)(mol)
        mf.xc = "gga_x_pbe,gga_c_pbe"
        mf.grids.atom_grid, mf.grids.prune = (400, 1454), None
    if x2c:
        mf = mf.sfx2c1e()
        assert mf.with_x2c.approx == "1e" and mf.with_x2c.xuncontract and mf.with_x2c.basis is None
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-8, 1e-14, 200
    e = mf.kernel()
    if not mf.converged:
        raise RuntimeError("pyscf did not converge")
    g = mf.nuc_grad_method()
    if method != "hf":
        g.grid_response = True
    return e, g.kernel()


def hbr_minimum():
    """r_e of HBr HF/def2-SVP sfX2C-1e: zero of the analytic bond gradient (secant on r, |g| < 1e-9 Eh/bohr), E there
    and the force constant d2E/dr2."""
    def g_of(r):
        mol = make_mol([("Br", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))], "data/basis/def2-svp.gbs", 0, 1)
        e, g = gradient(mol, "hf", True)
        return e, g[1][2]
    r0, r1 = 2.65, 2.70
    (_, g0), (e1, g1) = g_of(r0), g_of(r1)
    for _ in range(30):
        r0, r1, g0 = r1, r1 - g1 * (r1 - r0) / (g1 - g0), g1
        e1, g1 = g_of(r1)
        if abs(g1) < 1e-9:
            h = 1e-3
            return r1, e1, (g_of(r1 + h)[1] - g_of(r1 - h)[1]) / (2 * h)
    raise RuntimeError("no minimum")


def grads(threads):
    import pyscf
    from pyscf import lib
    assert pyscf.__version__ == "2.15.1", pyscf.__version__
    assert lib.param.LIGHT_SPEED == 137.03599967994
    lib.num_threads(threads)
    rows = []
    for cid, xyz, bas, charge, mult, method in GRAD_CASES:
        mol = make_mol(atoms_bohr(xyz), bas, charge, mult)
        ex, gx = gradient(mol, method, True)
        en, gn = gradient(mol, method, False)
        num = lambda g: ", ".join(repr(float(v)) for v in g.ravel())
        rows.append('{"%s", "%s", "%s", %d, %d, "%s", %r, {%s}, {%s}},' % (cid, xyz, bas, charge, mult, method, float(ex),
                                                                         num(gx), num(gn)))
        print(rows[-1], flush=True)
    head = ["// tools/gen_x2c_refs.py grads (pyscf %s): id, xyz, basis, charge, multiplicity, method, E(sfX2C-1e), "
            "gradient sfX2C-1e (natom x 3, Eh/bohr), gradient non-relativistic" % pyscf.__version__]
    (ROOT / "tests" / "ref" / "x2c_grad_pyscf.inc").write_text("\n".join(head + rows) + "\n")
    r, e, k = hbr_minimum()
    out = ["// tools/gen_x2c_refs.py grads (pyscf %s): HBr HF/def2-SVP sfX2C-1e minimum (Br at the origin, H on +z):" % pyscf.__version__,
           "// r_e (bohr), E (Eh), d2E/dr2 at r_e (Eh/bohr^2, central difference of the analytic gradient, step 1e-3 bohr)",
           "constexpr double kHBrMinR = %r, kHBrMinE = %r, kHBrMinK = %r;" % (float(r), float(e), float(k))]
    print(out[-1], flush=True)
    (ROOT / "tests" / "ref" / "x2c_opt_pyscf.inc").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "gbs":
        write_gbs()
    elif sys.argv[1] == "refs":
        refs(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif sys.argv[1] == "grads":
        grads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif sys.argv[1] == "rows":
        refs(int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        sys.exit(__doc__)
