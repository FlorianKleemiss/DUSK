"""pyscf references for DUSK's RI-MP2 relaxed density (MP2Options::aux_basis; tests/test_mp2.cpp).

Exact-integral RHF/UHF (tight), then pyscf's native DF-MP2 (pyscf.mp.dfmp2_native.DFRMP2 / dfump2_native.DFUMP2):
fitted MP2 energy and the relaxed density (make_rdm1(relaxed=True): fitted Lagrangian, CPHF with the exact-integral
orbital Hessian of the SCF), the same definition as DUSK's. Orbital and auxiliary basis are read from DUSK's own files
(data/basis/def2-svp.gbs, def2-svp-rifit.gbs) with pyscf's Gaussian94 parser, so both programs use the same functions.
The AO density is written in DUSK's (bite's) function order: p shells y z x (pyscf: x y z), the rest m = -l..l as pyscf.
Writes tests/ref/ri_mp2_relaxed_pyscf.txt:
  case <label> <uhf> <nfc> <nbf> <e_hf> <e_corr> <mu_x> <mu_y> <mu_z>   (dipole of the relaxed density, origin 0, au)
  then per spin stored (RHF: the total density, UHF: alpha then beta) one line with the lower triangle, row by row.
Usage (pyscf 2.15.1): python tools/gen_ri_mp2_relaxed_refs.py [--with-alanine]   (from the repository root)
"""
import os
import sys

import numpy as np
import pyscf
from pyscf import gto, scf
from pyscf.gto.basis import parse_gaussian
from pyscf.mp import dfmp2_native, dfump2_native

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORB = os.path.join(ROOT, "data", "basis", "def2-svp.gbs")
AUX = os.path.join(ROOT, "data", "basis", "def2-svp-rifit.gbs")
GEOM = os.path.join(ROOT, "tests", "ref", "geom")


def xyz(name):
    with open(os.path.join(GEOM, name)) as f:
        lines = f.read().splitlines()
    n = int(lines[0])
    return "; ".join(" ".join(l.split()[:4]) for l in lines[2:2 + n])


# label, geometry (Angstrom), spin (2S), uhf, frozen core
CASES = [
    ("water", xyz("water.xyz"), 0, False, 0),
    ("water", xyz("water.xyz"), 0, False, 1),
    ("nh3", xyz("nh3.xyz"), 0, False, 1),
    ("nh2", "N 0 0 0; H 0 0.803615 0.634655; H 0 -0.803615 0.634655", 1, True, 1),
    ("nh2", "N 0 0 0; H 0 0.803615 0.634655; H 0 -0.803615 0.634655", 1, True, 0),
]
ALANINE = [("alanine", xyz("alanine.xyz"), 0, False, 6)]


def dusk_order(mol):
    """perm[k] = pyscf AO index of DUSK AO k (spherical; p: y z x)."""
    perm = []
    off = 0
    for b in range(mol.nbas):
        l, nc = mol.bas_angular(b), mol.bas_nctr(b)
        for _ in range(nc):
            idx = list(range(off, off + 2 * l + 1))
            if l == 1:
                idx = [idx[1], idx[2], idx[0]]
            perm += idx
            off += 2 * l + 1
    assert off == mol.nao
    return np.array(perm)


def run(label, atom, spin, uhf, nfc):
    elems = sorted(set(gto.M(atom=atom, basis="sto-3g", spin=spin).elements))
    mol = gto.M(atom=atom, unit="Angstrom", spin=spin, verbose=0, cart=False,
                basis={e: parse_gaussian.load(ORB, e) for e in elems})
    aux = {e: parse_gaussian.load(AUX, e) for e in elems}
    mf = (scf.UHF if uhf else scf.RHF)(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-9, 300
    mf.kernel()
    assert mf.converged
    m = (dfump2_native.DFUMP2 if uhf else dfmp2_native.DFRMP2)(mf, frozen=nfc, auxbasis=aux)
    m.cphf_tol, m.cphf_max_cycle = 1e-12, 200
    m.kernel()
    D = m.make_rdm1(relaxed=True, ao_repr=True)
    Dt = D[0] + D[1] if uhf else D
    mu = -np.einsum("xij,ji->x", mol.intor("int1e_r"), Dt) + np.einsum("i,ix->x", mol.atom_charges(), mol.atom_coords())
    p = dusk_order(mol)
    mats = [D[0], D[1]] if uhf else [D]
    head = "case %s %d %d %d %.12f %.12f %.12f %.12f %.12f" % (label, int(uhf), nfc, mol.nao, mf.e_tot, m.e_corr, *mu)
    body = []
    for M in mats:
        Mp = M[np.ix_(p, p)]
        body.append(" ".join("%.12e" % Mp[i, j] for i in range(mol.nao) for j in range(i + 1)))
    print(head, file=sys.stderr)
    return [head] + body


def main():
    cases = CASES + (ALANINE if "--with-alanine" in sys.argv else [])
    out = ["# pyscf %s dfmp2_native/dfump2_native relaxed DF-MP2 density, data/basis/def2-svp.gbs + def2-svp-rifit.gbs, "
           "exact-integral SCF (conv_tol 1e-13), cphf_tol 1e-12; tools/gen_ri_mp2_relaxed_refs.py" % pyscf.__version__]
    for c in cases:
        out += run(*c)
    path = os.path.join(ROOT, "tests", "ref", "ri_mp2_relaxed_pyscf.txt")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
