"""pyscf references for dusk::chemical_core (tests/test_mp2.cpp, tests/test_dh.cpp).
Linux only. On the AKL head node (nice, at most 4 threads):
    nice $D/env/pyscf/bin/python -I tools/gen_chemcore_refs.py [--threads 4] [--no-dh]
Writes
* tests/ref/chemcore_counts.inc: pyscf.data.elements.chemcore for one atom of every Z = 1 .. 86, all-electron and with
  pyscf's own def2-SVP ECP (gto.M(ecp="def2-svp"); for Ce-Lu, where pyscf has none, a dummy ECP with the core electron
  count of DUSK's def2 file); the ECP's core electrons are written too, so that the test sees that DUSK's def2 file
  replaces the same number;
* tests/ref/dh_chemcore.inc: B2PLYP/def2-SVP of HBr (all-electron) and HI (def2 ECP on I), the MP2 part with
  frozen = chemcore(mol). Grid and settings as tools/gen_dh_refs.py (pyscf (400, 1454) unpruned, to be matched by DUSK's
  level 5 with 400 radial points); orbital basis read from DUSK's data/basis/def2-svp.gbs, ECP pyscf's def2-SVP.
A failure is a result: written as NaN with the message in a comment, never filled in by hand."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from gen_dh_refs import DH  # noqa: E402
from gen_pyscf_orca_refs import atoms_bohr, gbs  # noqa: E402

ZMAX = 86


def dusk_def2_ecp_electrons():
    """Z -> core electrons of the ECP in DUSK's data/basis/def2-svp.gbs ("Sym-ECP lmax ncore" headers)."""
    from pyscf.data import elements
    out = {}
    for line in (ROOT / "data" / "basis" / "def2-svp.gbs").read_text().splitlines():
        t = line.split()
        if len(t) == 3 and t[0].upper().endswith("-ECP"):
            out[elements.charge(t[0][:-4])] = int(t[2])
    return out


def counts():
    """chemcore per Z; the ECP is pyscf's def2-SVP one, or, where pyscf 2.15.1 has none (Ce-Lu), a dummy pyscf ECP with
    the core electron count of DUSK's def2 file (chemcore only reads mol.atom_charge)."""
    from pyscf import gto
    from pyscf.data import elements
    dusk_ne = dusk_def2_ecp_electrons()
    ae, ecp, ecp_ne, borrowed = [0], [0], [0], []
    for z in range(1, ZMAX + 1):
        sym = elements.ELEMENTS[z]
        tiny = {sym: [[0, [1.0, 1.0]]]}  # chemcore needs no real basis
        m = gto.M(atom=f"{sym} 0 0 0", basis=tiny, spin=z % 2, verbose=0)
        ae.append(elements.chemcore(m))
        spec = None
        try:
            ne = z - gto.M(atom=f"{sym} 0 0 0", basis=tiny, ecp={sym: "def2-svp"}, spin=z % 2, verbose=0).atom_charge(0)
            spec = "def2-svp" if ne else None
        except Exception:  # noqa: BLE001 - pyscf has no def2 ECP for this element
            ne = 0
        if spec is None and z in dusk_ne:
            ne = dusk_ne[z]
            spec = [ne, [[-1, [[], [], [[1.0, 0.0]]]]]]
            borrowed.append(sym)
        m = gto.M(atom=f"{sym} 0 0 0", basis=tiny, ecp={sym: spec} if spec else {}, spin=(z - ne) % 2, verbose=0)
        ecp.append(elements.chemcore(m))
        ecp_ne.append(ne)
    return ae, ecp, ecp_ne, borrowed


def dh(xyz, threads, f="b2plyp"):
    import numpy
    from pyscf import dft, gto, lib, mp
    from pyscf.data import elements
    lib.num_threads(threads)
    atoms = atoms_bohr(xyz)
    syms = sorted({s for s, _ in atoms})
    mol = gto.M(atom=atoms, unit="Bohr", basis={s: gbs("def2-svp", s) for s in syms},
                ecp={s: "def2-svp" for s in syms if gto.charge(s) > 36}, cart=False, verbose=0)
    ax, comps, _, _, _ = DH[f]
    mf = dft.RKS(mol)
    mf.xc = f"{ax!r}*HF + " + " + ".join(f"{w!r}*{n}" for n, w, _ in comps if "_X_" in n) + ", " + \
        " + ".join(f"{w!r}*{n}" for n, w, _ in comps if "_C_" in n)
    mf.grids.atom_grid, mf.grids.prune, mf.grids.cutoff, mf.small_rho_cutoff = (400, 1454), None, 1e-300, 0
    mf.conv_tol, mf.conv_tol_grad, mf.direct_scf_tol, mf.max_cycle = 1e-12, 1e-8, 1e-14, 200
    # DUSK's radial grid is Mura-Knowles (alpha 5, 7 for Li, Be, Na, Mg, ...; pyscf's mura_knowles has 5.2), pyscf's default is
    # Treutler-Ahlrichs. Both are
    # converged at 400 points for B2PLYP (agree to 1e-10 Eh), but P86 is grid-noisy in the density tail: 4e-8 Eh on LiH,
    # 4e-7 on MgH2 and LiF between the two radial schemes. So pyscf gets DUSK's radial scheme here, and DUSK's weight cutoff
    # (Becke weight < 1e-15, < 1e-15/Z^3 beyond Ne, src/dft/grid.cpp; worth only 1e-9 Eh)

    def mura_knowles(n, charge=None, *args, **kwargs):
        far = 7.0 if charge in (3, 4, 11, 12, 19, 20) else 5.0
        x = (numpy.arange(n) + 0.5) / n
        return -far * numpy.log(1 - x**3), far * 3 * x * x / ((1 - x**3) * n)
    mf.grids.radi_method = mura_knowles
    g = mf.grids.build()
    zs = numpy.array([gto.charge(mol.atom_symbol(i)) for i in range(mol.natm)])
    cut = numpy.where(zs > 10, 1e-15 / zs**3, 1e-15)
    keep = (g.atm_idx >= 0) & (g.weights >= cut[numpy.maximum(g.atm_idx, 0)])
    g._select_grids(numpy.where(keep)[0])
    e_scf = mf.kernel()
    if not mf.converged:
        return None, "SCF not converged"
    fc = elements.chemcore(mol)
    pt = mp.MP2(mf, frozen=fc)
    pt.kernel()
    return (fc, float(e_scf), float(pt.e_corr_os), float(pt.e_corr_ss)), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--no-dh", action="store_true")
    ap.add_argument("--only-light", action="store_true", help="only tests/ref/dh_lightcore.inc")
    a = ap.parse_args()
    if not a.only_light:
        write_counts_and_hbr_hi(a)
    if not a.no_dh:
        light(a.threads)


def light(threads):
    """tests/ref/dh_lightcore.inc: B2PLYP and DSD-PBEP86 (gga_c_p86, as DUSK) of Li-Mg compounds, N1's automatic frozen
    core (Li, Be: 0; Na, Mg: 1)."""
    import pyscf
    out = [f"// generated by tools/gen_chemcore_refs.py with pyscf {pyscf.__version__}: do not edit",
           "// def2-SVP, MP2 part with frozen = pyscf chemcore(mol): {xyz, method, fast, frozen, e_scf, e_mp2_os, e_mp2_ss}"]
    for xyz, fast in (("lih", True), ("beh2", False), ("nah", True), ("mgh2", False), ("lif", False)):
        for f in ("b2plyp", "dsdpbep86"):
            r, err = dh(xyz, threads, f)
            if r is None:
                out.append(f'{{"{xyz}", "{f}", {str(fast).lower()}, -1, NAN, NAN, NAN}},  // {err}')
            else:
                out.append(f'{{"{xyz}", "{f}", {str(fast).lower()}, {r[0]}, {r[1]:.12f}, {r[2]:.12f}, {r[3]:.12f}}},')
            print(out[-1], flush=True)
    (ROOT / "tests" / "ref" / "dh_lightcore.inc").write_text("\n".join(out) + "\n")


def write_counts_and_hbr_hi(a):
    import pyscf
    ae, ecp, ne, borrowed = counts()
    out = [f"// generated by tools/gen_chemcore_refs.py with pyscf {pyscf.__version__}: do not edit",
           "// index Z = 0 .. 86: pyscf.data.elements.chemcore of one atom, all-electron; with pyscf's def2-SVP ECP;",
           "// the core electrons of that ECP (0: none). pyscf 2.15.1 has no def2 ECP for "
           + " ".join(borrowed) + ": there pyscf got",
           "// a dummy ECP with the core electron count of DUSK's data/basis/def2-svp.gbs"]
    for name, v in (("kPyChemcoreAe", ae), ("kPyChemcoreDef2", ecp), ("kPyDef2EcpElectrons", ne)):
        out.append(f"constexpr int {name}[{ZMAX + 1}] = {{" + ", ".join(map(str, v)) + "};")
    (ROOT / "tests" / "ref" / "chemcore_counts.inc").write_text("\n".join(out) + "\n")
    if a.no_dh:
        return
    out = [f"// generated by tools/gen_chemcore_refs.py with pyscf {pyscf.__version__}: do not edit",
           "// B2PLYP/def2-SVP, MP2 part with frozen = pyscf chemcore(mol): {xyz, ecp, frozen, e_scf, e_mp2_os, e_mp2_ss}"]
    for xyz, has_ecp in (("hbr", False), ("hi", True)):
        r, err = dh(xyz, a.threads)
        if r is None:
            out.append(f'{{"{xyz}", {str(has_ecp).lower()}, -1, NAN, NAN, NAN}},  // {err}')
        else:
            out.append(f'{{"{xyz}", {str(has_ecp).lower()}, {r[0]}, {r[1]:.12f}, {r[2]:.12f}, {r[3]:.12f}}},')
        print(out[-1], flush=True)
    (ROOT / "tests" / "ref" / "dh_chemcore.inc").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
