"""RDKit's UFF energies and minima for tests/test_uff.cpp (RDKit 2026.09.3 was used).
    python tools/gen_uff_refs.py --out tests/ref/uff_rdkit.inc

The structures are RDKit embeddings with a random shift of every coordinate (standard deviation 0.08 angstrom). RDKit gives the total
energy only; its terms are rebuilt here from its own parameters (GetUFF*Params) and rules, and their sum is checked against its total.
`skip`: terms where dusk's force field differs on purpose (docs/geomopt.md, "UFF"), as UffTerm bits.
Output, one row per molecule in the order of the struct UffRef: {"name", {Z...}, {start xyz...}, "bonds", {stretch, bend, torsion,
inversion, van der Waals}, total, skip, {minimum xyz...} (RDKit's from that start; empty where it is not compared)}, angstrom, kcal/mol
"""
import argparse
import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem import rdForceFieldHelpers as H

BOND, ANGLE, INVERSION = 1, 2, 8
MOLECULES = [  # name, SMILES, skip, compare the minimum
    ("ethane", "CC", 0, 1), ("benzene", "c1ccccc1", 0, 1), ("formamide", "NC=O", 0, 1), ("dimethyl sulfone", "CS(=O)(=O)C", 0, 1),
    ("trimethyl phosphate", "COP(=O)(OC)OC", 0, 1), ("propyne", "CC#C", 0, 1), ("trimethylborane", "CB(C)C", 0, 1),
    ("phenylboronic acid", "OB(O)c1ccccc1", 0, 1), ("tetramethylsilane", "C[Si](C)(C)C", 0, 1), ("propene", "CC=C", 0, 1),
    ("pyridine", "c1ccncc1", 0, 1), ("nitrobenzene", "[O-][N+](=O)c1ccccc1", 0, 1), ("dimethyl sulfoxide", "CS(=O)C", 0, 1),
    ("hydrogen peroxide", "OO", 0, 1), ("dimethyl disulfide", "CSSC", 0, 1), ("trimethylphosphine", "CP(C)C", 0, 1),
    ("caffeine", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", 0, 1), ("thioanisole", "CSc1ccccc1", 0, 0), ("cyclohexane", "C1CCCCC1", 0, 1),
    ("methanesulfonanilide", "CS(=O)(=O)Nc1ccccc1", 0, 1), ("bromoethanol", "OCCBr", 0, 1), ("tetramethylammonium", "C[N+](C)(C)C", 0, 1),
    ("methylgermane", "C[GeH3]", 0, 1),
    ("allene", "C=C=C", BOND | ANGLE, 0), ("acetic acid", "CC(=O)O", ANGLE, 0), ("phenol", "Oc1ccccc1", ANGLE | INVERSION, 0),
    ("thiophene", "c1ccsc1", ANGLE, 0), ("N-methylmethanimine", "CN=C", ANGLE, 0)]
SP, SP2, SP3 = Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3


def angle(x, i, j, k):
    u, v = x[i] - x[j], x[k] - x[j]
    return math.atan2(np.linalg.norm(np.cross(u, v)), u @ v)


def dihedral(x, i, j, k, l):
    b = x[k] - x[j]
    A, B = np.cross(x[i] - x[j], b), np.cross(x[l] - x[k], b)
    return math.atan2(np.cross(A, B) @ b / np.linalg.norm(b), A @ B)


def terms(m):
    x, n, atoms = m.GetConformer().GetPositions(), m.GetNumAtoms(), list(m.GetAtoms())
    hyb, near, e = [a.GetHybridization() for a in atoms], set(), [0.0] * 5
    for b in m.GetBonds():
        i, j = sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
        k, r = H.GetUFFBondStretchParams(m, i, j)
        near.add((i, j))
        e[0] += 0.5 * k * (np.linalg.norm(x[i] - x[j]) - r) ** 2
    for a in atoms:
        j, nb = a.GetIdx(), [b.GetIdx() for b in a.GetNeighbors()]
        for i, k in ((i, k) for i in nb for k in nb if i < k):
            near.add((i, k))
            K, t0 = H.GetUFFAngleBendParams(m, i, j, k)
            t0, t = math.radians(t0), angle(x, i, j, k)
            if hyb[j] == SP:
                e[1] += K * (1 + math.cos(t))
            elif hyb[j] == SP2:
                e[1] += K / 9 * (1 - math.cos(3 * t))
            else:
                c2, c = 1 / (4 * math.sin(t0) ** 2), math.cos(t0)
                e[1] += K * (c2 * (2 * c * c + 1) - 4 * c2 * c * math.cos(t) + c2 * math.cos(2 * t))
        K = H.GetUFFInversionParams(m, nb[0], j, nb[1], nb[2]) if len(nb) == 3 else None
        if K is not None:
            c0, c1, c2 = 1, -1, 0
            if a.GetAtomicNum() == 15:
                c = math.cos(math.radians(84.4339))
                c0, c1, c2 = 4 * c * c - (2 * c * c - 1), -4 * c, 1
            for s in range(3):
                u, v, w = (x[nb[(s + q) % 3]] - x[j] for q in (1, 2, 0))
                N = np.cross(u, v)
                sw = N @ w / np.linalg.norm(N) / np.linalg.norm(w)
                e[3] += K * (c0 + c1 * math.sqrt(1 - sw * sw) + c2 * (1 - 2 * sw * sw))
    sixth = (8, 16, 34, 52, 84)
    for j, k in m.GetSubstructMatches(Chem.MolFromSmarts("[!$(*#*)&!D1]~[!$(*#*)&!D1]")):
        if hyb[j] not in (SP2, SP3) or hyb[k] not in (SP2, SP3):
            continue
        single, found = m.GetBondBetweenAtoms(j, k).GetBondTypeAsDouble() == 1, []
        for i in (b.GetIdx() for b in atoms[j].GetNeighbors()):
            for l in (b.GetIdx() for b in atoms[k].GetNeighbors()):
                if i == k or l == j or i == l:
                    continue
                o6 = [atoms[q].GetAtomicNum() in sixth for q in (j, k)]
                if hyb[j] == hyb[k]:
                    o, s = (2, 1) if hyb[j] == SP2 else (2, -1) if single and all(o6) else (3, -1)
                else:
                    sp3_6, sp2_6 = o6 if hyb[j] == SP3 else o6[::-1]
                    o, s = (2, -1) if single and sp3_6 and not sp2_6 else (3, -1) if single and SP2 in (hyb[i], hyb[l]) else (6, 1)
                found.append(H.GetUFFTorsionParams(m, i, j, k, l) / 2 * (1 - s * math.cos(o * dihedral(x, i, j, k, l))))
        e[2] += sum(found) / max(1, len(found))
    for i, j in ((i, j) for j in range(n) for i in range(j) if (i, j) not in near):
        r0, D = H.GetUFFVdWParams(m, i, j)
        s6 = (r0 / np.linalg.norm(x[i] - x[j])) ** 6
        e[4] += D * (s6 * s6 - 2 * s6)
    return e


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    rows = ["// tools/gen_uff_refs.py: RDKit 2026.09.3 UFF; angstrom, kcal/mol\n"]
    shift = np.random.default_rng(1)
    numbers = lambda v: "{" + ", ".join(f"{q:.6f}" for q in v) + "}"
    for name, smiles, skip, minimum in MOLECULES:
        m = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(m, randomSeed=7) == 0
        x = np.round(m.GetConformer().GetPositions() + shift.normal(0, 0.08, (m.GetNumAtoms(), 3)), 6)
        for i, r in enumerate(x):
            m.GetConformer().SetAtomPosition(i, r.tolist())
        e = terms(m)
        ff = H.UFFGetMoleculeForceField(m, vdwThresh=1e6, ignoreInterfragInteractions=False)
        ff.Initialize()
        total = ff.CalcEnergy()
        assert abs(sum(e) - total) < 1e-8, name
        end = []
        if minimum:
            while ff.Minimize(maxIts=5000, forceTol=1e-6, energyTol=1e-12):
                pass
            end = m.GetConformer().GetPositions().ravel()
        z = ", ".join(str(a.GetAtomicNum()) for a in m.GetAtoms())
        bonds = ", ".join(f"{b.GetBeginAtomIdx() + 1}-{b.GetEndAtomIdx() + 1}:{b.GetBondTypeAsDouble():g}" for b in m.GetBonds())
        rows.append(f'    {{"{name}", {{{z}}}, {numbers(x.ravel())}, "{bonds}", {numbers(e)}, {total:.6f}, {skip}, {numbers(end)}}},\n')
    open(p.parse_args().out, "w", newline="\n").writelines(rows)


main()
