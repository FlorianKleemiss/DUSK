"""COSX (sgX) references from pyscf for tests/test_cosx.cpp.

Writes tests/ref/cosx_water_grid.txt (pyscf's sgX grid of water: get_gridss level 0, ORCA-optimised grids, grids_thrd
1e-10; zero-weight padding points dropped; x y z w in bohr) and tests/ref/cosx_pyscf.inc (energies).
The pyscf runs use exactly that grid (grids_level_i = grids_level_f = 0) with exact J (direct_j = True, dfj = False)
and the non-P-junction K path (optk = False): pyscf sgx_jk.get_jk_favorj, the formula of DUSK's CosxBuilder.
Overlap fit on and off. HF and B3LYP (libxc hyb_gga_xc_b3lyp, VWN-RPA); B3LYP is compared as E(sgX) - E(exact) on
each code's own XC grid (pyscf level 3, DUSK grid_level 3), which cancels the XC grid difference.

Run: python -I tools/gen_cosx_refs.py <repo root>   (pyscf 2.15.1)
"""
import sys
import numpy
import pyscf
from pyscf import gto, scf, dft, sgx
from pyscf.sgx import sgx_jk

root = sys.argv[1] if len(sys.argv) > 1 else '.'
mol = gto.M(atom='O 0 0 0.117790; H 0 0.755453 -0.471161; H 0 -0.755453 -0.471161', basis='def2-svp', verbose=0)
LEVEL, THRD = 0, 1e-10

grids = sgx_jk.get_gridss(mol, LEVEL, THRD, True)
keep = grids.weights != 0
coords, weights = grids.coords[keep], grids.weights[keep]
with open(f'{root}/tests/ref/cosx_water_grid.txt', 'w') as f:
    f.write(f'# pyscf {pyscf.__version__} sgx_jk.get_gridss(water def2-SVP, level {LEVEL}, {THRD}, use_opt_grids=True); '
            f'{weights.size} points: x y z w (bohr)\n')
    for c, w in zip(coords, weights):
        f.write(f'{float(c[0])!r} {float(c[1])!r} {float(c[2])!r} {float(w)!r}\n')


def run(mf, fit):
    if fit is not None:
        mf = sgx.sgx_fit(mf)
        d = mf.with_df
        d.grids_level_i = d.grids_level_f = LEVEL
        d.grids_thrd = THRD
        d.use_opt_grids = True
        d.dfj, d.optk, d.direct_j = False, False, True
        d.fit_ovlp = fit
    mf.conv_tol = 1e-12
    e = mf.kernel()
    assert mf.converged
    if fit is not None:
        g = mf.with_df.grids
        assert numpy.allclose(g.coords[g.weights != 0], coords, atol=0, rtol=0)
    return e


out = {}
out['hf_exact'] = run(scf.RHF(mol), None)
for fit in (True, False):
    tag = 'fit' if fit else 'nofit'
    out[f'hf_{tag}'] = run(scf.RHF(mol), fit)
b3 = lambda: dft.RKS(mol, xc='hyb_gga_xc_b3lyp')
out['b3lyp_exact'] = run(b3(), None)
for fit in (True, False):
    tag = 'fit' if fit else 'nofit'
    out[f'b3lyp_{tag}'] = run(b3(), fit) - out['b3lyp_exact']

with open(f'{root}/tests/ref/cosx_pyscf.inc', 'w') as f:
    f.write(f'// tools/gen_cosx_refs.py, pyscf {pyscf.__version__}: water def2-SVP on the grid of cosx_water_grid.txt '
            f'({weights.size} points). hf_*: total RHF energies; b3lyp_fit/nofit: E(sgX) - E(exact K), Eh.\n')
    for k, v in out.items():
        f.write(f'constexpr double cosx_ref_{k} = {float(v)!r};\n')
for k, v in out.items():
    print(k, v)
