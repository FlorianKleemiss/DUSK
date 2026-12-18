"""pyscf PCM excitation energies with equilibrium solvation for tests/test_pcm.cpp (pyscf 2.15.1, Linux).
    python -I tools/gen_pcm_td_refs.py
Geometries, basis and SCF settings of tools/gen_pcm_refs.py; TDA / TDHF with equilibrium_solvation=True (the
reaction field follows the transition density, as DUSK's response products with Options::solvent), 4 states of which
the lowest 3 are used (pyscf's Davidson leaves the 4th short of conv_tol), eps of water. Prints per case the solvated
excitation energies and, for comparison, those without the solvent's response (the same orbitals, vacuum kernel).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_pcm_refs import EPS_WATER, make, scf_obj  # noqa: E402

CASES = [("water_hf_cpcm_tda", "water", False, "C-PCM", "tda", False),
         ("water_hf_iefpcm_rpa", "water", False, "IEF-PCM", "rpa", False),
         ("water_hf_cpcm_tda_triplet", "water", False, "C-PCM", "tda", True),
         ("water+_uhf_cpcm_tda", "water+", True, "C-PCM", "tda", False)]


def main():
    from pyscf import lib
    lib.num_threads(4)
    for cid, name, uhf, model, kind, triplet in CASES:
        mol = make(name)
        mf = scf_obj(mol, "hf", uhf).PCM()
        mf.with_solvent.method = model
        mf.with_solvent.eps = EPS_WATER
        mf.kernel()
        assert mf.converged
        out = []
        for td in ((mf.TDA if kind == "tda" else mf.TDHF)(equilibrium_solvation=True),
                   (mf.undo_solvent().TDA if kind == "tda" else mf.undo_solvent().TDHF)()):
            td.nstates = 4
            td.conv_tol = 1e-9
            td.max_cycle = 200
            if triplet:
                td.singlet = False
            td.kernel()
            assert all(td.converged[:3])
            out.append(" ".join(f"{x:.12f}" for x in td.e[:3]))
        print(cid, out[0], "| without the solvent response:", out[1])


if __name__ == "__main__":
    main()
