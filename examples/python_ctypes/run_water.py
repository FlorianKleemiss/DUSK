#!/usr/bin/env python3
"""Water HF and PBE (def2-SVP) through the shared library: energies, HF gradient, a callback perturbation, HF in
implicit water (C-PCM).

    python3 run_water.py [--lib /path/to/libdusk.so] [--reference tests/ref/python_water.txt]

--reference compares to a file of lines `name value...` (hf, pbe, hf_pcm: energy; hf_gradient: 9 numbers) and exits 1 on a
miss (energies 1e-10, gradient 1e-8). Exit 77 (ctest SKIP) when no library is given or found.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dusk_ctypes as dusk  # noqa: E402

# the tight() settings of tests/common.hpp, so the energy is converged far beyond the 1e-10 comparison
TIGHT = dict(conv_energy=1e-9, conv_commutator=1e-7, conv_gradient=7e-6, conv_density_rms=1e-8,
             conv_density_max=1e-7, integral_threshold=1e-14, verbosity=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib")
    ap.add_argument("--reference")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()
    print("python: struct layout of %d fields equals dusk.h" % dusk.check_layout())
    # negative check: a mirror with a wrong field type (changed size) must be rejected
    saved = dusk.FreqResult._fields_
    try:
        class Bad(dusk.C.Structure):
            _fields_ = [(n, dusk.C.c_float if n == "energy" else t) for n, t in saved[:3]] + list(saved[3:])
        orig = dusk.FreqResult
        dusk.FreqResult = Bad
        try:
            dusk.check_layout()
        except dusk.DuskError:
            print("python: check_layout rejects a wrong struct size")
        else:
            print("python: FAIL check_layout accepted a wrong struct size")
            return 1
    finally:
        dusk.FreqResult = orig
    if args.lib == "":  # ctest in a static build: no shared library configured
        print("python: SKIP, no shared library (build with -DDUSK_SHARED=ON or set DUSK_PYTHON_LIB)")
        return 77
    try:
        lib = dusk.load(args.lib)
    except dusk.DuskError as e:
        print("python: SKIP,", e)
        return 77
    print("library:", lib.path)
    out = {}
    with dusk.Scf(lib, dusk.WATER_Z, dusk.WATER_XYZ, basis="def2-svp") as s:
        r = s.run("hf", threads=args.threads, **TIGHT)
        out["hf"] = [r.energy]
        print("RHF/def2-SVP   E = %.12f  (%d iterations, converged %d)" % (r.energy, r.iterations, r.converged))
        g = s.gradient()
        out["hf_gradient"] = [x for row in g for x in row]
        print("               dE/dz(O) = %.8f hartree/bohr" % g[0][2])
        r2 = s.run("pbe", threads=args.threads, **TIGHT)
        out["pbe"] = [r2.energy]
        print("PBE/def2-SVP   E = %.12f  (%d iterations, converged %d)" % (r2.energy, r2.iterations, r2.converged))
        print("               dE/dz(O) = %.8f hartree/bohr" % s.gradient()[0][2])
        nbf, nmo, na, nb = s.dims()
        eps = s.matrix(dusk.Q_EPS)
        print("               nbf %d, nmo %d, HOMO %.6f" % (nbf, nmo, eps[na - 1]))
    # a callback term E_p = 0.5 D00^2 (as examples/c_api_demo.c); strength 0 gives back the unperturbed energy
    with dusk.Scf(lib, dusk.WATER_Z, dusk.WATER_XYZ, basis="def2-svp") as s:
        def quadratic(D, F):
            F[0, 0] = D[0, 0]
            return 0.5 * D[0, 0] * D[0, 0]
        if dusk.np is None:
            def quadratic(D, F):  # raw pointers
                F[0] = D[0]
                return 0.5 * D[0] * D[0]
        idx = s.add_callback(quadratic, 0.01)
        r3 = s.run("hf", threads=args.threads, **TIGHT)
        print("HF + callback  E = %.12f  (perturbation term %.10f)" % (r3.energy, r3.e_perturbation))
        s.set_strength(idx, 0.0)
        r4 = s.run("hf", threads=args.threads, **TIGHT)
        out["hf_strength0"] = [r4.energy]
        if abs(r4.energy - out["hf"][0]) > 1e-9 or r3.e_perturbation == 0.0:
            print("FAIL: callback term"); return 1
    # implicit solvent: the dusk_options fields appended in 2026-12 (solvent_name is copied by the library)
    with dusk.Scf(lib, dusk.WATER_Z, dusk.WATER_XYZ, basis="def2-svp") as s:
        r5 = s.run("hf", threads=args.threads, solvent_name="water", **TIGHT)
        out["hf_pcm"] = [r5.energy]
        print("HF + C-PCM     E = %.12f  (solvent %.10f)" % (r5.energy, r5.e_solvent))
        if r5.e_solvent >= 0.0:
            print("FAIL: no solvent energy"); return 1
    if args.reference:
        bad = 0
        ref = {}
        for line in open(args.reference):
            p = line.split()
            if p and not p[0].startswith("#"):
                ref[p[0]] = [float(x) for x in p[1:]]
        for k, tol in (("hf", 1e-10), ("pbe", 1e-10), ("hf_pcm", 1e-10), ("hf_gradient", 1e-8)):
            d = max(abs(a - b) for a, b in zip(out[k], ref[k]))
            print("compare %-12s max |diff| = %.2e (tol %.0e) %s" % (k, d, tol, "ok" if d < tol else "FAIL"))
            bad += d >= tol
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
