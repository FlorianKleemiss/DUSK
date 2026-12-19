"""pyscf references for the rotational symmetry number and the quasi-RRHO thermochemistry (tests/test_hessian.cpp)
-> tests/ref/thermo_pyscf.inc. pyscf 2.15.1 (Linux):
    python -I tools/gen_thermo_refs.py --out tests/ref/thermo_pyscf.inc

* Symmetry numbers: idealised geometries built here (angstrom; adamantane as the Td orbit of four seed atoms), turned
  by a fixed random rotation, shifted, then every coordinate displaced by a uniform random amount in [-1e-5, 1e-5]
  bohr. Reference: pyscf.hessian.thermo.rotational_symmetry_number (pyscf.symm.detect_symm) of the turned geometry
  before the displacement, checked against the textbook value; pyscf's result for the displaced geometry is printed
  (its detect_symm tolerance is 1e-5, so it may already lose symmetry there).
  Row: {"id", sigma, {Z...}, {xyz (bohr, displaced)...}},
* Quasi-RRHO: ethanol (this geometry) with 21 fixed frequencies (cm^-1, one imaginary, low modes from 12 cm^-1) put
  into pyscf.hessian.thermo.thermo(qrrho, qrrho_enthalpy, qrrho_freq0, qrrho_bav) at two (T, p). The script checks pyscf
  against its own implementation of the published formulas (Grimme, Chem. Eur. J. 18, 9955 (2012), eqs. 2-6: entropy;
  Li, Gomes, Head-Gordon, J. Phys. Chem. C 119, 1840 (2015), eq. 4: energy) with CODATA 2018 constants.
  Row: {"id", qrrho, qrrho_enthalpy, freq0, bav (0 = 'molecule'), T, p, {S_vib, E_vib, S_tot, H_tot, G_tot (pyscf),
  S_vib, E_vib (the formulas here, CODATA 2018 throughout)}}; the
  geometry is the "ethanol" row of the symmetry part, the frequencies are FREQS (copied into tests/test_hessian.cpp).
The symmetry rows sit between #ifdef DUSK_THERMO_SYM / #endif, the quasi-RRHO rows between #ifdef DUSK_THERMO_QRRHO.
"""
import argparse
import math
import types

import numpy as np

BOHR_PER_ANGSTROM = 1.0 / 0.529177210903
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16, "Cl": 17, "B": 5}


def ring(sym, r, z, angles):
    return [(sym, (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), z)) for a in angles]


def adamantane():
    seeds = [("C", (0.89, 0.89, 0.89)), ("H", (1.519, 1.519, 1.519)), ("C", (1.778, 0.0, 0.0)),
             ("H", (2.378, 0.62, -0.62))]
    ops = []
    for perm in [(0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0)]:
        for signs in [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]:
            ops.append((perm, signs))
    atoms = []
    for s, x in seeds:
        pts = []
        for perm, signs in ops:
            y = tuple(signs[k] * x[perm[k]] for k in range(3))
            if all(max(abs(a - b) for a, b in zip(y, q)) > 1e-8 for q in pts):
                pts.append(y)
        atoms += [(s, p) for p in pts]
    return atoms


def chair():
    atoms, h = [], 0.25
    for k in range(6):
        a, sg = math.radians(60 * k), (1 if k % 2 == 0 else -1)
        c, s = math.cos(a), math.sin(a)
        atoms += [("C", (1.45 * c, 1.45 * s, sg * h)), ("H", (1.45 * c, 1.45 * s, sg * (h + 1.09))),
                  ("H", (2.48 * c, 2.48 * s, sg * (h - 0.36)))]
    return atoms


GEOM = {  # id: (atoms (angstrom), textbook sigma)
    "h2o": ([("O", (0, 0, 0.1173)), ("H", (0, 0.7572, -0.4692)), ("H", (0, -0.7572, -0.4692))], 2),
    "nh3": ([("N", (0, 0, 0.1))] + ring("H", 0.94, -0.27, [0, 120, 240]), 3),
    "ch4": ([("C", (0, 0, 0))] + [("H", tuple(0.63 * v for v in s)) for s in
                                    [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]], 12),
    "c6h6": (ring("C", 1.39, 0, range(0, 360, 60)) + ring("H", 2.47, 0, range(0, 360, 60)), 12),
    "co2": ([("C", (0, 0, 0)), ("O", (0, 0, 1.16)), ("O", (0, 0, -1.16))], 2),
    "hcn": ([("H", (0, 0, -1.066)), ("C", (0, 0, 0)), ("N", (0, 0, 1.156))], 1),
    "c2h6": ([("C", (0, 0, 0.765)), ("C", (0, 0, -0.765))] + ring("H", 1.01, 1.16, [0, 120, 240])
             + ring("H", 1.01, -1.16, [60, 180, 300]), 6),
    "sf6": ([("S", (0, 0, 0))] + [("F", tuple(1.56 * s * (k == j) for j in range(3))) for k in range(3)
                                    for s in (1, -1)], 24),
    "h2": ([("H", (0, 0, 0.37)), ("H", (0, 0, -0.37))], 2),
    "ch3cl": ([("C", (0, 0, 0)), ("Cl", (0, 0, 1.78))] + ring("H", 1.03, -0.36, [0, 120, 240]), 3),
    "allene": ([("C", (0, 0, 0)), ("C", (0, 0, 1.31)), ("C", (0, 0, -1.31)), ("H", (0.93, 0, 1.87)),
                ("H", (-0.93, 0, 1.87)), ("H", (0, 0.93, -1.87)), ("H", (0, -0.93, -1.87))], 4),
    "c6h12": (chair(), 6),
    "bf3": ([("B", (0, 0, 0))] + ring("F", 1.31, 0, [0, 120, 240]), 6),
    "adamantane": (adamantane(), 12),
    "ethanol": ([("C", (-1.168, -0.398, 0.0)), ("C", (0.236, 0.188, 0.0)), ("O", (1.143, -0.903, 0.0)),
                 ("H", (2.035, -0.531, 0.0)), ("H", (-1.896, 0.414, 0.0)), ("H", (-1.315, -1.020, 0.886)),
                 ("H", (-1.315, -1.020, -0.886)), ("H", (0.392, 0.821, 0.882)), ("H", (0.392, 0.821, -0.882))], 1),
}
FREQS = [-35.0, 12.0, 48.0, 95.0, 160.0, 250.0, 410.0, 800.0, 880.0, 1030.0, 1090.0, 1150.0, 1270.0, 1380.0, 1410.0,
         1460.0, 1500.0, 2950.0, 3000.0, 3050.0, 3700.0]
QCASES = [  # id, qrrho, qrrho_enthalpy, freq0, bav (0: 'molecule')
    ("rrho", 0, 0, 100.0, 1e-44), ("s", 1, 0, 100.0, 1e-44), ("h", 0, 1, 100.0, 1e-44),
    ("sh", 1, 1, 100.0, 1e-44), ("sh_mol", 1, 1, 100.0, 0.0), ("sh_f50", 1, 1, 50.0, 2e-44)]
STATES = [(298.15, 101325.0), (150.0, 2.0e5)]

# CODATA 2018 (for the independent formula check)
H_SI, KB_SI, C_SI, NA, EH_J = 6.62607015e-34, 1.380649e-23, 299792458.0, 6.02214076e23, 4.3597447222071e-18
AMU_SI, BOHR_SI = 1.66053906660e-27, 0.529177210903e-10


def hand_vib(freqs, T, qrrho, enth, freq0, bav):
    """Grimme 2012 / Li 2015 from the papers, SI units, per molecule; returns S_vib (Eh/K), E_vib (Eh)"""
    S = E = 0.0
    R = KB_SI / EH_J
    for nu_cm in freqs:
        if nu_cm <= 0:
            continue
        nu = nu_cm * 100 * C_SI  # Hz
        x = H_SI * nu / (KB_SI * T)
        s_v = R * (x / math.expm1(x) - math.log(-math.expm1(-x)))  # harmonic oscillator
        e_v = H_SI * nu * (0.5 + 1 / math.expm1(x)) / EH_J
        w = 1 / (1 + (freq0 / nu_cm) ** 4)  # Grimme eq. 6, alpha = 4
        mu = H_SI / (8 * math.pi ** 2 * nu)  # eq. 4
        mup = mu * bav / (mu + bav)  # eq. 5
        s_r = R * (0.5 + math.log(math.sqrt(8 * math.pi ** 3 * mup * KB_SI * T / H_SI ** 2)))  # eq. 3
        S += w * s_v + (1 - w) * s_r if qrrho else s_v
        E += w * e_v + (1 - w) * 0.5 * R * T if enth else e_v
    return S, E


def fmt(v):
    return "{" + ", ".join("%.15g" % x for x in v) + "}"


def mol_of(atoms, unit="Angstrom"):
    from pyscf import gto
    return gto.M(atom=atoms, unit=unit, basis="sto-3g", verbose=0, spin=None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pyscf
    from pyscf.data import nist
    from pyscf.hessian import thermo
    rng = np.random.default_rng(20261219)
    out = open(a.out, "w")
    out.write("// tools/gen_thermo_refs.py: pyscf %s; bohr, cm^-1, K, Pa, hartree\n#ifdef DUSK_THERMO_SYM\n"
              % pyscf.__version__)
    eth = None
    for mid, (atoms, sigma) in GEOM.items():
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        shift = rng.normal(size=3)
        x = np.array([p for _, p in atoms], float) * BOHR_PER_ANGSTROM @ q.T + shift
        syms = [s for s, _ in atoms]
        s0 = thermo.rotational_symmetry_number(mol_of(list(zip(syms, map(tuple, x))), "Bohr"))
        if s0 != sigma:
            raise RuntimeError("%s: pyscf sigma %s, textbook %d" % (mid, s0, sigma))
        xp = x + rng.uniform(-1e-5, 1e-5, size=x.shape)
        try:
            s1 = thermo.rotational_symmetry_number(mol_of(list(zip(syms, map(tuple, xp))), "Bohr"))
        except Exception as e:  # noqa: BLE001
            s1 = repr(e)
        print("%-11s natom %2d sigma %2d  pyscf on the displaced geometry: %s" % (mid, len(atoms), sigma, s1))
        out.write('    {"%s", %d, {%s}, %s},\n' % (mid, sigma, ", ".join(str(Z[s]) for s in syms), fmt(xp.ravel())))
        if mid == "ethanol":
            eth = (syms, xp)
    out.write("#endif\n#ifdef DUSK_THERMO_QRRHO\n")
    au2cm = (nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI ** 2)) ** .5 / (2 * np.pi) / (nist.LIGHT_SPEED_SI * 100)
    freq_au = np.array(FREQS) / au2cm
    model = types.SimpleNamespace(mol=mol_of(list(zip(eth[0], map(tuple, eth[1]))), "Bohr"), e_tot=-154.0)
    for qid, qr, qh, f0, bav in QCASES:
        for T, p in STATES:
            t = thermo.thermo(model, freq_au, T, p, qrrho=bool(qr), qrrho_enthalpy=bool(qh), qrrho_freq0=f0,
                              qrrho_bav="molecule" if bav == 0 else bav)
            bav_si = bav
            if bav == 0:  # 'molecule': (2/3) sum m r^2 about the centre of mass, CODATA 2018 amu and bohr
                mol, w = model.mol, model.mol.atom_mass_list(isotope_avg=True)
                r = mol.atom_coords() - w @ mol.atom_coords() / w.sum()
                bav_si = 2.0 / 3 * float(w @ (r * r).sum(1)) * AMU_SI * BOHR_SI ** 2
            sv, ev = hand_vib(FREQS, T, qr, qh, f0, bav_si)
            ds, de = abs(sv - t["S_vib"][0]) / t["S_vib"][0], abs(ev - t["E_vib"][0]) / t["E_vib"][0]
            print("%-7s T %6.2f  S_vib %.10e  E_vib %.10e  rel. diff to the hand formulas %.1e %.1e"
                  % (qid, T, t["S_vib"][0], t["E_vib"][0], ds, de))
            if ds > 1e-6 or de > 1e-6:
                raise RuntimeError(qid + ": pyscf and the published formulas differ")
            out.write('    {"%s", %d, %d, %.15g, %.15g, %.15g, %.15g, %s},\n' % (
                qid, qr, qh, f0, bav, T, p, fmt([t[k][0] for k in ("S_vib", "E_vib", "S_tot", "H_tot", "G_tot")] + [sv, ev])))
    out.write("#endif\n")
