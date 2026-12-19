"""pyscf + geomeTRIC reference minima for tests/test_opt.cpp (Linux, pyscf 2.15.1, geomeTRIC 1.1.1 were used).
    python -I tools/gen_opt_refs.py [--only <part of an id>] [--threads 4] --out tests/ref/opt_pyscf.inc

Per case two geomeTRIC runs from the same start (pyscf's geometric_solver, redundant internal coordinates, geomeTRIC's
own defaults otherwise):
  * the reference minimum: very tight criteria (energy 1e-9 Eh, grms 1e-6, gmax 1.5e-6 Eh/bohr, drms 1e-5, dmax 1.5e-5 A);
  * the step count: geomeTRIC's default criteria (GAU: 1e-6, 3e-4, 4.5e-4, 1.2e-3 A, 1.8e-3 A), gradient evaluations
    counted, final energy.
Comparable with DUSK because pyscf reads DUSK's own data/basis/*.gbs; DFT runs on DUSK's grid (grid_level 3, built by
dusk_grid of tools/gen_pyscf_gradient_refs.py) with grid_response = True, so both programs minimise the same energy.
SCF: conv_tol 1e-12, conv_tol_grad 1e-9, direct_scf_tol 1e-14.
Output: one C++ initialiser row per case (bohr), in the order of the struct OptRef in tests/test_opt.cpp:
  {"id", "method", {Z...}, {start xyz...}, {minimum xyz...}, E_min, steps_default, E_default, multiplicity},
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_pyscf_orca_refs import BOHR_PER_ANGSTROM, XC, gbs  # noqa: E402
from gen_pyscf_gradient_refs import dusk_grid  # noqa: E402

GEOM = {  # starting geometries, angstrom (also the starts of tests/test_opt.cpp, which reads them from the .inc)
    "water": [("O", (0, 0, 0.12)), ("H", (0.02, 0.80, -0.50)), ("H", (0, -0.78, -0.47))],
    # anti ethanol, distorted by a few hundredths of an angstrom
    "ethanol": [("C", (1.1879, -0.3829, 0.02)), ("C", (0.0, 0.5526, 0.0)), ("O", (-1.1867, -0.2472, -0.03)),
                ("H", (-1.9237, 0.3850, 0.05)), ("H", (2.1234, 0.1823, 0.0)), ("H", (1.1638, -1.0245, 0.8845)),
                ("H", (1.2038, -1.0045, -0.8645)), ("H", (0.0328, 1.2014, 0.8885)), ("H", (0.0328, 1.2214, -0.9085))],
    # methyl radical (doublet), pyramidalised and with unequal C-H bonds; amino radical (doublet), bent
    "ch3": [("C", (0.0, 0.0, 0.08)), ("H", (1.10, 0.0, -0.05)), ("H", (-0.52, 0.96, -0.02)), ("H", (-0.56, -0.93, -0.06))],
    "nh2": [("N", (0.0, 0.0, 0.12)), ("H", (0.0, 0.85, -0.50)), ("H", (0.0, -0.80, -0.45))],
    # hydrogen peroxide, O-O 1.45, O-H 0.97, angles 100 deg, dihedral 90 deg: the torsion is soft (floppy)
    "h2o2": [("O", (0.0, 0.725, 0.0)), ("O", (0.0, -0.725, 0.0)), ("H", (0.9553, 0.8934, 0.0)), ("H", (0.0, -0.8934, 0.9553))],
    # n-butane, gauche start (dihedral ~70 deg): floppy, ends in the gauche minimum
    "butane": [("C", (-1.9157, -0.5216, -0.2330)), ("C", (-0.6620, 0.3410, -0.1700)), ("C", (0.6620, -0.3410, 0.1700)),
               ("C", (1.7957, 0.6526, 0.4630)), ("H", (-2.7990, 0.0947, -0.4130)), ("H", (-1.8202, -1.2700, -1.0200)),
               ("H", (-2.0600, -1.0450, 0.7140)), ("H", (-0.8040, 1.0920, -0.9500)), ("H", (-0.5150, 0.8800, 0.7700)),
               ("H", (0.8920, -0.9030, -0.7400)), ("H", (0.5480, -1.0710, 0.9800)), ("H", (2.7200, 0.1100, 0.6800)),
               ("H", (1.9500, 1.3200, -0.3900)), ("H", (1.5500, 1.2700, 1.3300))],
}
CASES = [  # id, geometry, basis, method
    ("water_svp_hf", "water", "def2-svp", "hf"),
    ("water_svp_pbe", "water", "def2-svp", "pbe"),
    ("ethanol_svp_hf", "ethanol", "def2-svp", "hf"),
    ("h2o2_svp_hf", "h2o2", "def2-svp", "hf"),
    ("ethanol_svp_pbe", "ethanol", "def2-svp", "pbe"),
    ("butane_svp_hf", "butane", "def2-svp", "hf"),
    ("ch3_svp_uhf", "ch3", "def2-svp", "hf", 2),  # open shell (S6): UHF, multiplicity last
    ("nh2_svp_uhf", "nh2", "def2-svp", "hf", 2),
]
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
TIGHT = {"convergence_energy": 1e-9, "convergence_grms": 1e-6, "convergence_gmax": 1.5e-6,
         "convergence_drms": 1e-5, "convergence_dmax": 1.5e-5}


def start_mol(case):
    from pyscf import gto
    cid, geom, basis, method = case[:4]
    atoms = [(s, tuple(x * BOHR_PER_ANGSTROM for x in p)) for s, p in GEOM[geom]]
    syms = sorted({s for s, _ in atoms})
    return gto.M(atom=atoms, unit="Bohr", basis={s: gbs(basis, s) for s in syms}, spin=(case[4] - 1 if len(case) > 4 else 0), cart=False, verbose=0)


def make_mf(mol, method):
    from pyscf import dft, scf
    if method == "hf":
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol)
        mf.xc = XC.get(method, method).upper()
        mf.small_rho_cutoff = 0
        dusk_grid(mf.grids, mol, 3)
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-9, 1e-14, 200
    return mf


def optimise(case, params):
    from pyscf.geomopt.geometric_solver import kernel
    mol = start_mol(case)
    g = make_mf(mol, case[3]).nuc_grad_method()
    if case[3] != "hf":
        g.grid_response = True
    energies = []

    def cb(envs):
        energies.append(float(envs["energy"]))

    conv, m = kernel(g, maxsteps=200, callback=cb, **params)
    if not conv:
        raise RuntimeError(case[0] + ": geomeTRIC did not converge")
    m.verbose = 0
    e = make_mf(m, case[3]).kernel()
    return mol, m, e, len(energies)


def fmt(v):
    return "{" + ", ".join("%.10f" % x for x in v) + "}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True, help="the .inc file (geomeTRIC logs to stdout)")
    a = ap.parse_args()
    import geometric
    import pyscf
    from pyscf import lib
    lib.num_threads(a.threads)
    out = open(a.out, "w")
    out.write("// tools/gen_opt_refs.py: pyscf %s, geomeTRIC %s; bohr, hartree\n" % (pyscf.__version__, geometric.__version__))
    for case in CASES:
        if a.only not in case[0]:
            continue
        mol0, mt, et, _ = optimise(case, TIGHT)
        _, _, ed, nd = optimise(case, {})
        zs = [Z[mol0.atom_symbol(i)] for i in range(mol0.natm)]
        out.write('    {"%s", "%s", {%s}, %s, %s, %.10f, %d, %.10f, %d},\n' % (
            case[0], case[3], ", ".join(map(str, zs)), fmt(mol0.atom_coords().ravel()), fmt(mt.atom_coords().ravel()),
            et, nd, ed, mol0.spin + 1))
        out.flush()
