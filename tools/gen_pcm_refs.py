"""pyscf PCM references (solvent.PCM: C-PCM, IEF-PCM, COSMO; SWIG surface) for tests/test_pcm.cpp (Linux, pyscf 2.15.1).
    python -I tools/gen_pcm_refs.py [--threads 4] > tests/ref/pyscf_pcm.inc
prints one C++ initialiser row per case:
    {"id", surface points, E_total, E_vacuum, E_solvent, {gradient [atom][xyz] or empty}},
energies in hartree, the gradient in hartree/bohr. E_solvent is pyscf's with_solvent.e (1/2 q.V at the converged
density); E_total includes it. Basis: DUSK's data/basis files (def2-SVP), spherical; geometries in angstrom (converted
with bite's constant). PCM: Bondi radii (H 1.1 A) x 1.2, no probe, lebedev_order 29 (302 points) unless named.
DFT: pyscf's default grid (level 3) for both runs, only the solvation shift E_total - E_vacuum is compared there.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_pyscf_orca_refs import BOHR_PER_ANGSTROM, gbs  # noqa: E402

GEOM = {
    "water": [("O", (0, 0, 0.117790)), ("H", (0.05, 0.755453, -0.471161)), ("H", (0, -0.80, -0.45))],
    "water+": [("O", (0, 0, 0.117790)), ("H", (0.05, 0.755453, -0.471161)), ("H", (0, -0.80, -0.45))],
    "formaldehyde": [("C", (0, 0, -0.53)), ("O", (0.02, 0, 0.675)), ("H", (0, 0.94, -1.12)), ("H", (0.05, -0.93, -1.10))],
    "acetate": [("C", (-1.52, 0.0, 0.0)), ("H", (-1.90, 1.025, 0.0)), ("H", (-1.90, -0.512, 0.888)),
                ("H", (-1.88, -0.512, -0.888)), ("C", (0.02, 0.0, 0.02)), ("O", (0.60, 1.11, 0.0)),
                ("O", (0.62, -1.10, -0.05))],
}
CHARGE = {"water+": (1, 2), "acetate": (-1, 1)}
EPS_WATER = 78.3553
# id, molecule, method (hf / pbe), unrestricted, model, eps, lebedev order, gradient
CASES = [
    ("water_hf_cpcm", "water", "hf", False, "C-PCM", EPS_WATER, 29, True),
    ("water_hf_iefpcm", "water", "hf", False, "IEF-PCM", EPS_WATER, 29, True),
    ("water_hf_cosmo_chloroform", "water", "hf", False, "COSMO", 4.7113, 29, True),
    ("water_hf_cpcm_194", "water", "hf", False, "C-PCM", EPS_WATER, 23, False),
    ("formaldehyde_hf_cpcm_acetonitrile", "formaldehyde", "hf", False, "C-PCM", 35.688, 29, True),
    ("formaldehyde_hf_iefpcm", "formaldehyde", "hf", False, "IEF-PCM", EPS_WATER, 29, False),
    ("acetate_hf_cpcm", "acetate", "hf", False, "C-PCM", EPS_WATER, 29, True),
    ("acetate_hf_iefpcm", "acetate", "hf", False, "IEF-PCM", EPS_WATER, 29, True),
    ("water+_uhf_cpcm", "water+", "hf", True, "C-PCM", EPS_WATER, 29, True),
    ("water_pbe_cpcm", "water", "pbe", False, "C-PCM", EPS_WATER, 29, False),
    ("acetate_pbe_iefpcm", "acetate", "pbe", False, "IEF-PCM", EPS_WATER, 29, False),
    ("water+_upbe_cpcm", "water+", "pbe", True, "C-PCM", EPS_WATER, 29, False),
]


def make(name):
    from pyscf import gto
    atoms = [(s, tuple(x * BOHR_PER_ANGSTROM for x in p)) for s, p in GEOM[name]]
    syms = sorted({s for s, _ in atoms})
    charge, mult = CHARGE.get(name, (0, 1))
    return gto.M(atom=atoms, unit="Bohr", basis={s: gbs("def2-svp", s) for s in syms}, charge=charge, spin=mult - 1,
                 cart=False, verbose=0)


def scf_obj(mol, method, uhf):
    from pyscf import dft, scf
    if method == "hf":
        mf = (scf.UHF if uhf else scf.RHF)(mol)
    else:
        mf = (dft.UKS if uhf else dft.RKS)(mol)
        mf.xc = "PBE"
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    return mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    from pyscf import lib
    lib.num_threads(args.threads)
    print("// pyscf 2.15.1 PCM references, written by tools/gen_pcm_refs.py: {id, surface points, E_total, E_vacuum, E_solvent, {[atom][xyz]}}")
    for cid, name, method, uhf, model, eps, order, grad in CASES:
        mol = make(name)
        vac = scf_obj(mol, method, uhf)
        e_vac = vac.kernel()
        assert vac.converged
        mf = scf_obj(mol, method, uhf).PCM()
        mf.with_solvent.method = model
        mf.with_solvent.eps = eps
        mf.with_solvent.lebedev_order = order
        e = mf.kernel()
        assert mf.converged
        g = mf.nuc_grad_method().kernel().ravel() if grad else []
        gs = ", ".join(f"{x:.12f}" for x in g)
        npts = mf.with_solvent.surface["grid_coords"].shape[0]
        print(f'    {{"{cid}", {npts}, {e:.12f}, {e_vac:.12f}, {mf.with_solvent.e:.12f}, {{{gs}}}}},')
        sys.stdout.flush()


if __name__ == "__main__":
    main()
