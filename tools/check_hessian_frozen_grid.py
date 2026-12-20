"""Independent element-level check of the fixed-grid Kohn-Sham Hessians of tests/ref/hessian_pyscf.inc (V9 review):
central differences of pyscf's analytic gradients with the DFT grid FROZEN IN SPACE (the points and weights of the
reference geometry, DUSK's grid without points of weight < 1e-15, as tools/gen_hessian_refs.py builds it). With the
grid fixed in space, pyscf's gradient without grid response is the exact derivative of the energy, and its derivative
is exactly the fixed-grid Hessian that pyscf's hessian.rks / uks / df.hessian and dusk::hessian_analytic compute; so
this tests that pyscf's meta-GGA Hessian (and through the references, which DUSK matches to <= 3.7e-9, DUSK's) has
all terms, independent of both. 3-point differences at each step h, 5-point (4 D(h) - D(2h)) / 3, and 7-point
Richardson of the two smallest steps.
    python -I tools/check_hessian_frozen_grid.py tools tests/ref/hessian_pyscf.inc <case id> <threads>
Environment: STEPS (default 5e-4,1e-3,2e-3, each with its double among them), COLS (only these columns, 3 * atom + xyz),
CTG (SCF conv_tol_grad, default 1e-10), FIXMASK=1 (the reference geometry's AO screening mask everywhere), VERB=1.
Measured (pyscf 2.15.1, max over the elements computed, hartree/bohr^2): water_svp_m11_ri 5-point h = 5e-4 3.2e-8;
ch2_svp_um11_ri 3.1e-8; water_g3_svp_r2scan 5-point h = 2.5e-4 3.9e-7; ch2_svp_utpss 2e-8 in the H columns (h = 2.5e-4),
the C columns need small steps (the energy on a grid frozen in space ripples as the nucleus moves through the dense
near-nucleus points; FIXMASK=1 CTG=1e-11 COLS=0,1,2 STEPS=6.25e-5,1.25e-4,2.5e-4,5e-4): 5-point h = 6.25e-5 1.5e-7,
7-point 9.9e-8, while 3-point h = 1e-3 is off by 3.6e-5.
"""
import os
import re
import sys
import time
import numpy as np
TOOLS, INC, cid, nt = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
COLS = [int(x) for x in os.environ['COLS'].split(',')] if os.environ.get('COLS') else None
CTG = float(os.environ.get('CTG', '1e-10'))
STEPS = [float(x) for x in os.environ.get('STEPS', '5e-4,1e-3,2e-3').split(',')]
sys.path.insert(0, TOOLS)
import gen_hessian_refs as g
from pyscf import lib, gto
lib.num_threads(nt)
SYM = {1: 'H', 6: 'C', 7: 'N', 8: 'O'}

def parse(cid):
    txt = open(INC).read()
    i = txt.index('{"%s",' % cid)
    line = txt[i:txt.index('\n', i)]
    grp = re.findall(r'\{([^{}]*)\}', line)
    f = lambda s: np.array([float(x) for x in s.split(',')])
    return [int(x) for x in grp[0].split(',')], f(grp[1]).reshape(-1, 3), f(grp[2])

case = next(c for c in g.CASES if c[0] == cid)
Z, xyz0, Hinc = parse(cid)
n3 = 3 * len(Z)
Hinc = Hinc.reshape(n3, n3)

def mol_at(xyz):
    syms = sorted({SYM[z] for z in Z})
    return gto.M(atom=[(SYM[z], tuple(p)) for z, p in zip(Z, xyz)], unit='Bohr', basis={s: g.gbs(case[2], s) for s in syms},
                 spin=g.mult(case) - 1, cart=False, verbose=0)

MASK = None
VERB = bool(os.environ.get('VERB'))
def frozen(mf, mol, coords, weights):
    mf.grids.coords, mf.grids.weights = coords, weights
    mf.grids.non0tab = MASK if MASK is not None else mf.grids.make_mask(mol, coords)
    mf.grids.screen_index = mf.grids.non0tab

mol0 = mol_at(xyz0)
mf0 = g.make_mf(mol0, case)
mf0.grids.alignment = 0
mf0.grids.build(with_non0tab=True)
keep = mf0.grids.weights >= 1e-15
C0, W0 = mf0.grids.coords[keep].copy(), mf0.grids.weights[keep].copy()
frozen(mf0, mol0, C0, W0)
mf0.conv_tol_grad = CTG
if os.environ.get('FIXMASK'):
    MASK = mf0.grids.non0tab
e0 = mf0.kernel()
dm0 = mf0.make_rdm1()
hobj = mf0.Hessian()
if cid.endswith('_ri'):
    hobj.auxbasis_response = 2
t = time.time()
Hpy = hobj.kernel().transpose(0, 2, 1, 3).reshape(n3, n3)
print(cid, 'E', e0, 'hessian', round(time.time() - t), 's', flush=True)
print('max |H_pyscf(now) - H_ref(.inc)| = %.2e' % np.abs(Hpy - Hinc).max(), flush=True)

def grad_at(xyz):
    mol = mol_at(xyz)
    mf = g.make_mf(mol, case)
    frozen(mf, mol, C0, W0)
    mf.conv_tol_grad = CTG
    e = mf.kernel(dm0=dm0)
    if VERB: print('     E %.12f <S^2> %s' % (e, mf.spin_square()[0] if g.mult(case) > 1 else ''), flush=True)
    assert mf.converged, 'SCF not converged'
    gr = mf.nuc_grad_method()
    gv = gr.kernel().ravel()
    assert mf.grids.coords is C0 and mf.grids.weights is W0, 'grid was rebuilt'
    return gv

g0 = grad_at(xyz0)
print('gradient at the reference (frozen grid), max |g| = %.2e' % np.abs(g0).max(), flush=True)
D = {}
for h in STEPS:
    Dh = Hpy.copy()  # columns not computed (COLS) equal H_pyscf
    for k in (COLS if COLS else range(n3)):
        gp = grad_at((xyz0.ravel() + h * np.eye(n3)[k]).reshape(-1, 3))
        gm = grad_at((xyz0.ravel() - h * np.eye(n3)[k]).reshape(-1, 3))
        Dh[:, k] = (gp - gm) / (2 * h)
    D[h] = Dh
    E = np.abs(Dh - Hpy); i, j = np.unravel_index(E.argmax(), E.shape)
    print('   worst element (%d, %d); per column max:' % (i, j), ' '.join('%.1e' % x for x in E.max(axis=0)), flush=True)
    print('3-point h=%.1e: max |H_fd - H_pyscf| = %.2e, asym %.2e' % (h, np.abs(Dh - Hpy).max(), np.abs(Dh - Dh.T).max()), flush=True)
F5 = {}
for h in STEPS[:-1]:
    F5[h] = (4 * D[h] - D[2 * h]) / 3
    print('5-point h=%.1e: max |H_fd - H_pyscf| = %.2e, max |H_fd - H_ref(.inc; DUSK = it to the test tolerance)| = %.2e'
          % (h, np.abs(F5[h] - Hpy).max(), np.abs(F5[h] - Hinc).max()), flush=True)
h = STEPS[0]
F7 = (16 * F5[h] - F5[2 * h]) / 15
print('step study: max |5pt(%.1e) - 5pt(%.1e)| = %.2e; 7-point (Richardson of both) h=%.1e: max |H_fd - H_pyscf| = %.2e, - H_ref %.2e; max|H_pyscf| = %.2e'
      % (h, 2 * h, np.abs(F5[h] - F5[2 * h]).max(), h, np.abs(F7 - Hpy).max(), np.abs(F7 - Hinc).max(), np.abs(Hpy).max()))
print('DONE')
