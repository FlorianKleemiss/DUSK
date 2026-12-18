"""DFT beyond Rn (F8a, 2026-12-18): all-electron basis file and pyscf references on DUSK's own grid.

    python -I tools/heavy_z_refs.py basis <out.gbs> [El,El,...]
        writes pyscf's dyall-v2z (uncontracted, all-electron; used non-relativistically: grid and SAD tests only) for
        the given elements (default Fr-Lr) plus pyscf's def2-SVP for H. tests/ref/heavy_z.gbs is this file.
    python -I tools/heavy_z_refs.py ecp <out.gbs>
        writes pyscf's CRENBL basis and ECP (78 core electrons) for Ra and Th plus def2-SVP for H, in DUSK's Gaussian94
        layout (tests/ref/heavy_z_ecp.gbs). pyscf ECP channel lists are indexed by the NWChem power n of r^(n-2), which
        is also the Gaussian94 power.
    python -I tools/heavy_z_refs.py pyscf <gbs> <threads> <case>:<level> [...]
        case ra (Ra atom) or thh4 (Td ThH4, Th-H 2.03 A) in <gbs>, or ra_ecp / thh4_ecp in pyscf's own CRENBL basis and
        ECP (H def2-SVP; <gbs> unused); PBE, RKS. The grid is DUSK's grid of that level
        (dft::make_grid) rebuilt in pyscf: the same Mura-Knowles radial points (alpha 7 for the s block Li Be Na Mg K Ca
        Rb Sr Cs Ba Fr Ra, else 5; x = (i + 1/2) / n) and counts per row, the same Lebedev rule per radial shell (pruning
        by r against the Bragg radius as in make_grid, none on level 5), Becke partition with Bragg radii and Treutler
        adjustment (pyscf's defaults, which are DUSK's), grids.cutoff 1e-300 (DUSK drops weights below 1e-15 / Z^3),
        small_rho_cutoff 0. Prints one JSON line per case: energy and the grid's electron count.
    python -I tools/heavy_z_refs.py radial <threads> El,El,...
        radial error of closed-shell atoms (docs/crosscheck.md, "Grid beyond Rn"): RKS PBE in dyall-v2z converged on 600
        radial points of the radial scheme above (302-point Lebedev, no pruning), then E(n) - E(600) at that density.
"""
import json
import math
import sys

import numpy as np

HEAVY = ["Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"]
S_BLOCK = {3, 4, 11, 12, 19, 20, 37, 38, 55, 56, 87, 88}
R_THH = 2.03 / math.sqrt(3)
GEOM = {
    "ra": "Ra 0 0 0",
    "thh4": "Th 0 0 0; " + "; ".join(f"H {sx * R_THH:.12f} {sy * R_THH:.12f} {sz * R_THH:.12f}"
                                     for sx, sy, sz in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))),
}


NRAD = [[30, 40, 50, 50, 70, 90, 110], [45, 60, 70, 70, 90, 110, 130], [60, 75, 90, 90, 110, 130, 150],
        [90, 110, 130, 130, 130, 150, 170], [150, 150, 200, 200, 200, 200, 250]]  # dft::make_grid nrad
LADDER = [50, 110, 194, 302, 434, 1454]
BOUNDS = [[0.25, 0.5, 1.0, 4.5], [0.1667, 0.5, 0.9, 3.5], [0.1, 0.4, 0.8, 2.5]]


def row(z):
    return sum(z > b for b in (2, 10, 18, 36, 54, 86))


def dusk_prune(level):
    def prune(nuc, rads, n_ang, radii=None):
        from pyscf.dft import radi
        if level == 5:
            return np.full(len(rads), LADDER[5], dtype=int)
        k, b = level, BOUNDS[min(row(nuc), 2)]
        rule = [0, max(0, min(1, k - 1)), k - 1, k, k - 1]
        R = radi.BRAGG_RADII[nuc]
        return np.array([LADDER[rule[sum(r >= x * R for x in b)]] for r in rads], dtype=int)
    return prune


def mura_knowles(n, charge, *args, **kwargs):
    alpha = 7.0 if charge in S_BLOCK else 5.0
    x = (np.arange(n) + 0.5) / n
    x3 = x ** 3
    return -alpha * np.log(1 - x3), 3 * alpha * x * x / ((1 - x3) * n)


def write_basis(path, heavy):
    from pyscf import gto
    out = []
    for el in heavy:
        out.append(f"{el}     0")
        for s in gto.basis.load("dyall-v2z", el):
            for p in (x for x in s[1:] if isinstance(x, list)):
                assert len(p) == 2, (el, s)
                out += [f"{'SPDFGH'[s[0]]}   1   1.00", f"  {p[0]:.10E}  1.0000000000E+00"]
        out.append("****")
    out.append("H     0")
    for s in gto.basis.load("def2-svp", "H"):
        out.append(f"{'SPDF'[s[0]]}   {len(s) - 1}   1.00")
        out += [f"  {p[0]:.10E}  {p[1]:.10E}" for p in s[1:]]
    out.append("****")
    open(path, "w").write("\n".join(out) + "\n")


def write_ecp(path):
    from pyscf import gto
    out = []
    for el in ("Ra", "Th", "H"):
        out.append(f"{el}     0")
        for sh in gto.basis.load("def2-svp" if el == "H" else "crenbl", el):
            out.append(f"{'SPDFGH'[sh[0]]}   {len(sh) - 1}   1.00")
            assert all(len(p) == 2 for p in sh[1:]), (el, sh)
            out += [f"  {p[0]:.10E}  {p[1]:.10E}" for p in sh[1:]]
        out.append("****")
    for el in ("Ra", "Th"):
        ncore, chans = gto.basis.load_ecp("crenbl", el)
        lmax = max(l for l, _ in chans) + 1
        out += [f"{el}     0", f"{el}-ECP   {lmax}   {ncore}"]
        for l, terms in sorted(chans, key=lambda c: (c[0] >= 0, c[0])):  # the local (ul) channel first
            name = "SPDFGHI"[lmax] + "-ul" if l < 0 else "SPDFGHI"[l].lower() + "-ul"
            rows = [(n, e, c) for n, t in enumerate(terms) for e, c in t]
            out += [f"{name.lower()} potential", f"  {len(rows)}"]
            out += [f"{n}   {e:.10f}   {c:.10f}" for n, e, c in rows]
    open(path, "w").write("\n".join(out) + "\n")


def run_pyscf(gbs, threads, case):
    from pyscf import dft, gto, lib
    from pyscf.gto.basis import parse_gaussian
    lib.num_threads(threads)
    name, level = case.split(":")
    level = int(level)
    ecp = name.endswith("_ecp")
    geom = GEOM[name.removesuffix("_ecp")]
    els = {a.split()[0] for a in geom.split(";")}
    if ecp:
        mol = gto.M(atom=geom, basis={e: "def2-svp" if e == "H" else "crenbl" for e in els},
                    ecp={e: "crenbl" for e in els if e != "H"}, verbose=0)
    else:
        mol = gto.M(atom=geom, basis={e: parse_gaussian.load(gbs, e) for e in els}, verbose=0)
    mf = dft.RKS(mol)
    mf.xc = "pbe"
    mf.grids.radi_method = mura_knowles
    mf.grids.atom_grid = {e: (NRAD[level - 1][row(gto.charge(e))], LADDER[level]) for e in els}
    mf.grids.prune = dusk_prune(level)
    mf.grids.cutoff = 1e-300
    mf.small_rho_cutoff = 0
    mf.init_guess = "atom"
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol = 1e-11, 1e-7, 1e-14
    e = mf.kernel()
    return {"case": case, "nao": mol.nao, "converged": bool(mf.converged), "energy": e, "npoints": int(mf.grids.weights.size),
            "nelec_grid": float(mf._numint.nr_rks(mol, mf.grids, mf.xc, mf.make_rdm1())[0])}


def radial(threads, elements):
    from pyscf import dft, gto, lib
    lib.num_threads(threads)
    for el in elements:
        mol = gto.M(atom=f"{el} 0 0 0", basis="dyall-v2z", verbose=0)
        mf = dft.RKS(mol)
        mf.xc = "pbe"
        mf.grids.radi_method = mura_knowles
        mf.grids.atom_grid, mf.grids.prune, mf.grids.cutoff = (600, 302), None, 1e-300
        mf.small_rho_cutoff, mf.conv_tol, mf.init_guess = 0, 1e-10, "atom"
        e0 = mf.kernel()
        dm = mf.make_rdm1()
        out = {"el": el, "converged": bool(mf.converged), "E600": e0}
        for n in (70, 90, 110, 130, 150, 170, 200, 250, 300):
            g = dft.gen_grid.Grids(mol)
            g.radi_method, g.atom_grid, g.prune, g.cutoff = mura_knowles, (n, 302), None, 1e-300
            mf.grids = g.build()
            out[n] = mf.energy_tot(dm) - e0
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "radial":
        radial(int(sys.argv[2]), sys.argv[3].split(","))
    elif sys.argv[1] == "ecp":
        write_ecp(sys.argv[2])
    elif sys.argv[1] == "basis":
        write_basis(sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else HEAVY)
    else:
        for c in sys.argv[4:]:
            print(json.dumps(run_pyscf(sys.argv[2], int(sys.argv[3]), c)), flush=True)
