"""ctypes binding of the DUSK C API (include/dusk/dusk.h) over the shared library (cmake -DDUSK_SHARED=ON).

Standard library only; numpy is used for matrices when it is installed. The structs mirror dusk.h field for field.
They carry `struct_size` as the C API asks: only the fields this file knows are declared, the library fills the
rest with defaults, and a library newer than this file keeps working. When dusk.h appends fields, append them here
too (never reorder).

    import dusk_ctypes as dusk
    lib = dusk.load()                       # DUSK_LIB, or libdusk.so found near the source tree
    with dusk.Scf(lib, dusk.WATER_Z, dusk.WATER_XYZ, basis="def2-svp") as s:
        res = s.run(method="pbe", solvent_name="water")   # any dusk_options field as a keyword
        print(res.energy, res.e_solvent, s.gradient())
        opt, xyz = s.optimize()                           # geometry optimisation (the handle stays as it is)
"""
import ctypes as C
import os
import sys

try:  # optional
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

__all__ = ["load", "Lib", "Scf", "Options", "Result", "OptOptions", "OptResult", "FreqOptions", "FreqResult",
           "DuskError", "check_layout", "WATER_Z", "WATER_XYZ"]

ANGSTROM = 1.8897261246  # as examples/c_api_demo.c
WATER_Z = [8, 1, 1]
WATER_XYZ = [x * ANGSTROM for x in (0, 0, 0.117790, 0, 0.755453, -0.471161, 0, -0.755453, -0.471161)]

# enums of dusk.h
RESTRICTED, UNRESTRICTED = 0, 1
JK_DIRECT, JK_STORED, JK_RI, JK_AUTO, JK_COSX = 0, 1, 2, 3, 4
RELATIVITY_NONE, RELATIVITY_X2C = 0, 1
SOLVENT_CPCM, SOLVENT_IEFPCM, SOLVENT_COSMO = 0, 1, 2
GRID_PRUNING_ON, GRID_PRUNING_OFF, GRID_PRUNING_CORE = 0, 1, 2
OPT_REDUNDANT, OPT_CARTESIAN = 0, 1
FREQ_FD, FREQ_ANALYTIC = 0, 1
Q_OVERLAP, Q_CORE_H, Q_C, Q_EPS, Q_D, Q_F, Q_D_TOTAL = range(7)
OK, NOT_CONVERGED = 0, 1


class DuskError(RuntimeError):
    pass


class Options(C.Structure):
    """dusk_options. Create with Lib.default_options(), assign fields (strings are kept alive by this object)."""
    _fields_ = [
        ("struct_size", C.c_size_t), ("method", C.c_char_p),
        ("reference", C.c_int), ("jk", C.c_int), ("guess", C.c_int), ("verbosity", C.c_int),
        ("guess_basis", C.c_char_p),
        ("conv_energy", C.c_double), ("conv_commutator", C.c_double), ("conv_gradient", C.c_double),
        ("conv_density_rms", C.c_double), ("conv_density_max", C.c_double),
        ("max_iterations", C.c_int), ("diis_size", C.c_int), ("adiis", C.c_int), ("adiis_threshold", C.c_double),
        ("damping", C.c_double), ("level_shift", C.c_double), ("second_order", C.c_int),
        ("incremental_fock", C.c_int), ("full_rebuild_every", C.c_int),
        ("integral_threshold", C.c_double), ("linear_dependence", C.c_double),
        ("grid_level", C.c_int), ("memory_mb", C.c_double), ("threads", C.c_int),
        ("eri_file", C.c_char_p), ("warm_start_second_order", C.c_int), ("reserved0", C.c_int),
        ("stability_check", C.c_int), ("confirm_convergence", C.c_int), ("soscf", C.c_int),
        ("soscf_start", C.c_double), ("second_order_start", C.c_double), ("rescues", C.c_int),
        ("level_shift_off", C.c_double), ("damping_off", C.c_double), ("broken_symmetry", C.c_double),
        ("check_hessian", C.c_int), ("full_rebuild_drop", C.c_double),
        ("conv_gradient_norm", C.c_int), ("conv_commutator_ao", C.c_int), ("damping_eases", C.c_int),
        ("reserved1", C.c_int), ("ri_single_precision", C.c_int), ("reserved2", C.c_int),
        ("scratch_dir", C.c_char_p), ("spill", C.c_int), ("reserved3", C.c_int),
        ("nl_grid_level", C.c_int), ("grid_radial_points", C.c_int), ("hessian_df", C.c_int), ("reserved4", C.c_int),
        ("relativity", C.c_int), ("solvent_model", C.c_int), ("light_speed", C.c_double), ("solvent_name", C.c_char_p),
        ("solvent_eps", C.c_double), ("solvent_lebedev_points", C.c_int), ("cosx_grid_level", C.c_int),
        ("solvent_radii_scale", C.c_double), ("solvent_probe_radius", C.c_double), ("cosx_overlap_fit", C.c_int),
        ("ri_mixed_precision", C.c_int), ("grid_pruning", C.c_int), ("reserved5", C.c_int),
    ]


class Result(C.Structure):
    """dusk_result"""
    _fields_ = [
        ("struct_size", C.c_size_t), ("energy", C.c_double), ("iterations", C.c_int), ("converged", C.c_int),
        ("e_nuclear", C.c_double), ("e_one_electron", C.c_double), ("e_coulomb", C.c_double),
        ("e_exchange", C.c_double), ("e_xc", C.c_double), ("e_perturbation", C.c_double),
        ("lowest_hessian_eigenvalue", C.c_double), ("fock_builds", C.c_int), ("response_builds", C.c_int),
        ("s_squared", C.c_double), ("stability_follows", C.c_int), ("rescues", C.c_int), ("hessian_check", C.c_double),
        ("crit_energy", C.c_double), ("crit_commutator", C.c_double), ("crit_gradient", C.c_double),
        ("crit_density_rms", C.c_double), ("crit_density_max", C.c_double),
        ("double_hybrid", C.c_int), ("frozen_core", C.c_int),
        ("e_scf", C.c_double), ("e_mp2_os", C.c_double), ("e_mp2_ss", C.c_double), ("e_pt2", C.c_double),
        ("e_dispersion", C.c_double), ("e_solvent", C.c_double),
        ("hessian_eigenvalue_converged", C.c_int), ("reserved0", C.c_int),
        ("symmetry_order", C.c_int), ("symmetry_broken", C.c_int),
    ]


class OptOptions(C.Structure):
    """dusk_opt_options (Lib.default_opt_options())"""
    _fields_ = [
        ("struct_size", C.c_size_t), ("conv_energy", C.c_double), ("conv_grms", C.c_double), ("conv_gmax", C.c_double),
        ("conv_drms", C.c_double), ("conv_dmax", C.c_double), ("coordinates", C.c_int), ("max_steps", C.c_int),
        ("trust", C.c_double), ("trust_max", C.c_double), ("trust_min", C.c_double), ("grid_response", C.c_int),
        ("verbosity", C.c_int),
    ]


class OptResult(C.Structure):
    """dusk_opt_result"""
    _fields_ = [
        ("struct_size", C.c_size_t), ("energy", C.c_double), ("converged", C.c_int), ("steps", C.c_int),
        ("cartesian", C.c_int), ("scf_iterations", C.c_int), ("grms", C.c_double), ("gmax", C.c_double),
    ]


class FreqOptions(C.Structure):
    """dusk_freq_options (Lib.default_freq_options())"""
    _fields_ = [
        ("struct_size", C.c_size_t), ("step", C.c_double), ("temperature", C.c_double), ("pressure", C.c_double),
        ("symmetry_number", C.c_int), ("grid_response", C.c_int), ("verbosity", C.c_int), ("reserved0", C.c_int),
        ("qrrho_freq0", C.c_double), ("qrrho_bav", C.c_double), ("symmetry_tolerance", C.c_double),
        ("qrrho", C.c_int), ("reserved1", C.c_int),
        ("method", C.c_int), ("cphf_max_iterations", C.c_int), ("cphf_tolerance", C.c_double),
        ("cphf_batch", C.c_int), ("reserved2", C.c_int),
    ]


class FreqResult(C.Structure):
    """dusk_freq_result"""
    _fields_ = [
        ("struct_size", C.c_size_t), ("energy", C.c_double), ("nvib", C.c_int), ("imaginary", C.c_int),
        ("linear", C.c_int), ("evaluations", C.c_int), ("asymmetry", C.c_double), ("zpe", C.c_double),
        ("e_trans", C.c_double), ("e_rot", C.c_double), ("e_vib", C.c_double), ("s_elec", C.c_double),
        ("s_trans", C.c_double), ("s_rot", C.c_double), ("s_vib", C.c_double), ("cv", C.c_double),
        ("u", C.c_double), ("h", C.c_double), ("s", C.c_double), ("g", C.c_double),
        ("rotational_constants", C.c_double * 3), ("symmetry_number", C.c_int), ("symmetry_detected", C.c_int),
        ("cphf_iterations", C.c_int), ("reserved0", C.c_int),
    ]


_C_TYPES = {"size_t": (C.c_size_t, "size_t"), "int": (C.c_int, "int"), "double": (C.c_double, "double"),
            "const char*": (C.c_char_p, "ptr")}


def check_layout(header=None):
    """Compares every struct mirror above with its typedef in dusk.h: field names, order, offsets and total size (natural
    alignment of the C compiler on this platform). Raises DuskError on the first difference; returns the number of fields
    checked. Run by ctest python, so a header change that is not mirrored here fails the test."""
    import re
    header = header or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "include", "dusk", "dusk.h")
    text = re.sub(r"/\*.*?\*/", "", open(header).read(), flags=re.S)
    mirrors = {"dusk_options": Options, "dusk_result": Result, "dusk_opt_options": OptOptions,
               "dusk_opt_result": OptResult, "dusk_freq_options": FreqOptions, "dusk_freq_result": FreqResult}
    n = 0
    for cname, cls in mirrors.items():
        m = re.search(r"typedef struct %s \{(.*?)\} %s;" % (cname, cname), text, flags=re.S)
        if not m:
            raise DuskError("check_layout: %s not found in %s" % (cname, header))
        fields = []  # (name, ctype, count)
        for decl in m.group(1).split(";"):
            decl = " ".join(decl.split())
            if not decl:
                continue
            tm = re.match(r"(const char ?\*|size_t|int|double) ?(.*)$", decl)
            if not tm:
                raise DuskError("check_layout: cannot parse '%s' in %s" % (decl, cname))
            tname = "const char*" if tm.group(1).startswith("const char") else tm.group(1)
            for item in tm.group(2).split(","):
                item = item.strip().lstrip("*").strip()
                am = re.match(r"(\w+)\[(\d+)\]$", item)
                fields.append((am.group(1), tname, int(am.group(2))) if am else (item, tname, 1))
        off, maxal, expect = 0, 1, []
        for name, tname, cnt in fields:
            size = C.sizeof(_C_TYPES[tname][0])
            off = (off + size - 1) // size * size
            expect.append((name, off, size * cnt))
            off += size * cnt
            maxal = max(maxal, size)
        total = (off + maxal - 1) // maxal * maxal
        got = [(f[0], getattr(cls, f[0]).offset, getattr(cls, f[0]).size) for f in cls._fields_]
        if got != expect or C.sizeof(cls) != total:
            bad = next((g for g, e in zip(got + [None], expect + [None]) if g != e), None)
            raise DuskError("check_layout: %s mirror differs from dusk.h (first difference at %s; sizeof %d vs %d)"
                            % (cname, bad, C.sizeof(cls), total))
        n += len(fields)
    return n


_dp = C.POINTER(C.c_double)
CALLBACK = C.CFUNCTYPE(C.c_double, C.c_void_p, C.c_size_t, _dp, _dp)  # dusk_callback_fn


def _find_library(path=None):
    names = {"win32": ["dusk.dll", "libdusk.dll"], "darwin": ["libdusk.dylib"]}.get(sys.platform, ["libdusk.so"])
    path = path or os.environ.get("DUSK_LIB")
    if path:
        if os.path.isdir(path):
            for n in names:
                if os.path.exists(os.path.join(path, n)):
                    return os.path.join(path, n)
            raise DuskError("no %s in %s" % (names[0], path))
        return path
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for d in (os.path.join(root, "build"), os.path.join(root, "build", "shared"), root):
        for dirpath, _, files in os.walk(d):
            for n in names:
                if n in files:
                    return os.path.join(dirpath, n)
    raise DuskError("libdusk not found: build with -DDUSK_SHARED=ON and set DUSK_LIB to the library")


class Lib:
    """The loaded library with typed function prototypes."""

    def __init__(self, path=None):
        self.path = _find_library(path)
        self.c = c = C.CDLL(self.path)
        vp, sz, ci, cd, cs = C.c_void_p, C.c_size_t, C.c_int, C.c_double, C.c_char_p
        sig = {
            "dusk_last_error": (cs, []),
            "dusk_create": (vp, [sz, C.POINTER(ci), _dp, ci, ci, cs, cs]),
            "dusk_destroy": (ci, [vp]),
            "dusk_find_symmetry": (ci, [sz, C.POINTER(ci), _dp, cd, _dp, sz, C.POINTER(sz), _dp]),
            "dusk_set_symmetry": (ci, [vp, sz, _dp]),
            "dusk_symmetrise": (ci, [sz, C.POINTER(ci), _dp, sz, _dp, _dp]),
            "dusk_set_ecp": (ci, [vp, cs]),
            "dusk_set_hessian_aux_basis": (ci, [vp, cs]),
            "dusk_options_init": (ci, [C.c_void_p, sz]),
            "dusk_set_options": (ci, [vp, C.POINTER(Options)]),
            "dusk_run": (ci, [vp, C.POINTER(Result)]),
            "dusk_get_dims": (ci, [vp, C.POINTER(sz), C.POINTER(sz), C.POINTER(ci), C.POINTER(ci)]),
            "dusk_get_matrix": (ci, [vp, ci, ci, _dp, sz]),
            "dusk_nuclear_gradient": (ci, [vp, ci, _dp, sz]),
            "dusk_source_gradient": (ci, [vp, sz, _dp, sz]),
            "dusk_add_callback": (C.c_ssize_t, [vp, CALLBACK, vp, cd]),
            "dusk_add_one_electron": (C.c_ssize_t, [vp, _dp, sz, cd]),
            "dusk_add_electric_field": (C.c_ssize_t, [vp, _dp, _dp, cd]),
            "dusk_add_point_charges": (C.c_ssize_t, [vp, sz, _dp, _dp, cd]),
            "dusk_set_strength": (ci, [vp, sz, cd]),
            "dusk_write_molden": (ci, [vp, cs]),
            "dusk_opt_options_init": (ci, [C.c_void_p, sz]),
            "dusk_optimize": (ci, [vp, C.POINTER(OptOptions), C.POINTER(OptResult), _dp, sz]),
            "dusk_freq_options_init": (ci, [C.c_void_p, sz]),
            "dusk_frequencies": (ci, [vp, C.POINTER(FreqOptions), C.POINTER(FreqResult), _dp, sz, _dp, sz]),
        }
        for name, (res, args) in sig.items():
            f = getattr(c, name)
            f.restype, f.argtypes = res, args

    def last_error(self):
        return self.c.dusk_last_error().decode()

    def check(self, status, what):
        if status < 0:
            raise DuskError("%s failed (%d): %s" % (what, status, self.last_error()))
        return status

    def _default(self, cls, fn):
        # the sized call: the library writes the defaults of the fields this file knows (struct_size = sizeof(cls))
        # and nothing beyond, whichever of the two is newer
        o = cls()
        self.check(getattr(self.c, fn)(C.byref(o), C.sizeof(cls)), fn)
        return o

    def find_symmetry(self, Z, xyz, tolerance=1e-3):
        """dusk_find_symmetry: returns (operations as 12-number lists W[9] + t[3], symmetrised xyz (bohr), largest
        shift). Build the Scf from the returned xyz."""
        n = len(Z)
        if len(xyz) != 3 * n:
            raise ValueError("xyz needs 3 values per atom (bohr)")
        pos, ops, nop, shift = _doubles(xyz), (C.c_double * (12 * 120))(), C.c_size_t(), C.c_double()
        self.check(self.c.dusk_find_symmetry(n, (C.c_int * n)(*Z), pos, tolerance, ops, len(ops), C.byref(nop),
                                             C.byref(shift)), "dusk_find_symmetry")
        return [ops[12 * k:12 * k + 12] for k in range(nop.value)], list(pos), shift.value

    def symmetrise(self, Z, xyz, ops):
        """dusk_symmetrise with the caller's operations (12 numbers each): returns (exact operations, symmetrised
        xyz (bohr), largest shift)."""
        n, flat = len(Z), [x for op in ops for x in op]
        if len(xyz) != 3 * n or len(flat) != 12 * len(ops):
            raise ValueError("xyz needs 3 values per atom (bohr), an operation 12 numbers")
        pos, g, shift = _doubles(xyz), _doubles(flat), C.c_double()
        self.check(self.c.dusk_symmetrise(n, (C.c_int * n)(*Z), pos, len(ops), g, C.byref(shift)), "dusk_symmetrise")
        return [g[12 * k:12 * k + 12] for k in range(len(ops))], list(pos), shift.value

    def default_options(self):
        return self._default(Options, "dusk_options_init")

    def default_opt_options(self):
        return self._default(OptOptions, "dusk_opt_options_init")

    def default_freq_options(self):
        return self._default(FreqOptions, "dusk_freq_options_init")


def load(path=None):
    return Lib(path)


def _doubles(values):
    return (C.c_double * len(values))(*[float(v) for v in values])


class Scf:
    """A dusk_scf handle. Use as a context manager."""

    def __init__(self, lib, Z, xyz, charge=0, multiplicity=1, basis="def2-svp", aux=None):
        self.lib, self.natom = lib, len(Z)
        if len(xyz) != 3 * self.natom:
            raise ValueError("xyz needs 3 values per atom (bohr)")
        z = (C.c_int * self.natom)(*Z)
        self.h = lib.c.dusk_create(self.natom, z, _doubles(xyz), charge, multiplicity, basis.encode(),
                                   aux.encode() if aux else None)
        if not self.h:
            raise DuskError("dusk_create failed: " + lib.last_error())
        self._keep = []  # callbacks and strings the library may still call or read

    def close(self):
        if self.h:
            self.lib.c.dusk_destroy(self.h)
            self.h = None

    __enter__ = lambda self: self
    __exit__ = lambda self, *a: self.close()
    __del__ = close

    def run(self, method="hf", options=None, **fields):
        """Set options (Options object, or defaults) with `method` and keyword fields, run the SCF; returns Result."""
        o = options or self.lib.default_options()
        o.method = method.encode()
        for k, v in fields.items():
            if not hasattr(o, k):
                raise AttributeError("no dusk_options field " + k)
            setattr(o, k, v.encode() if isinstance(v, str) else v)
        self._keep.append(o)
        self.lib.check(self.lib.c.dusk_set_options(self.h, C.byref(o)), "dusk_set_options")
        r = Result()
        r.struct_size = C.sizeof(Result)
        rc = self.lib.check(self.lib.c.dusk_run(self.h, C.byref(r)), "dusk_run")
        self.not_converged = rc == NOT_CONVERGED
        return r

    def set_symmetry(self, ops):
        """dusk_set_symmetry: ops as from Lib.find_symmetry; an empty list removes the symmetry."""
        flat = [x for op in ops for x in op]
        if len(flat) != 12 * len(ops):
            raise ValueError("an operation is 12 numbers: W row-major and t (bohr)")
        self.lib.check(self.lib.c.dusk_set_symmetry(self.h, len(ops), _doubles(flat)), "dusk_set_symmetry")

    def dims(self):
        nbf, nmo, na, nb = C.c_size_t(), C.c_size_t(), C.c_int(), C.c_int()
        self.lib.check(self.lib.c.dusk_get_dims(self.h, C.byref(nbf), C.byref(nmo), C.byref(na), C.byref(nb)), "dims")
        return nbf.value, nmo.value, na.value, nb.value

    def matrix(self, what, spin=0):
        """A quantity of dusk_quantity (row-major): 2-d for matrices, 1-d for Q_EPS. numpy array, else lists."""
        nbf, nmo, _, _ = self.dims()
        shape = {Q_C: (nbf, nmo), Q_EPS: (nmo,)}.get(what, (nbf, nbf))
        n = 1
        for s in shape:
            n *= s
        buf = (C.c_double * n)()
        self.lib.check(self.lib.c.dusk_get_matrix(self.h, what, spin, buf, n), "dusk_get_matrix")
        return self._shape(buf, shape)

    @staticmethod
    def _shape(buf, shape):
        if np is not None:
            return np.ctypeslib.as_array(buf).reshape(shape).copy()
        flat = list(buf)
        return flat if len(shape) == 1 else [flat[i * shape[1]:(i + 1) * shape[1]] for i in range(shape[0])]

    def gradient(self, grid_response=True):
        """dE/dR [atom][x y z] of the last run, hartree/bohr."""
        n = 3 * self.natom
        buf = (C.c_double * n)()
        self.lib.check(self.lib.c.dusk_nuclear_gradient(self.h, int(grid_response), buf, n), "dusk_nuclear_gradient")
        return self._shape(buf, (self.natom, 3))

    def add_callback(self, fn, strength=1.0):
        """Perturbation E_p[D] with F = dE_p/dD. fn(D, F) gets the total density D (nbf x nbf, flat double buffer
        viewed as numpy if available, else the raw ctypes pointer) and fills F in place; returns E_p."""
        def thunk(_user, nbf, d, f):
            n = nbf * nbf
            if np is not None:
                dd = np.ctypeslib.as_array(d, shape=(nbf, nbf))
                ff = np.ctypeslib.as_array(f, shape=(nbf, nbf))
                return float(fn(dd, ff))
            return float(fn(d, f))  # no numpy: index the pointers as d[i * nbf + j]
        cb = CALLBACK(thunk)
        self._keep.append(cb)
        return self.lib.check(self.lib.c.dusk_add_callback(self.h, cb, None, strength), "dusk_add_callback")

    def set_strength(self, index, strength):
        self.lib.check(self.lib.c.dusk_set_strength(self.h, index, strength), "dusk_set_strength")

    def optimize(self, options=None, **fields):
        """Geometry optimisation from the handle's geometry with its last options (dusk_optimize). Returns
        (OptResult, final xyz as a flat list, bohr); OptResult.converged says whether it converged."""
        o = options or self.lib.default_opt_options()
        for k, v in fields.items():
            if not hasattr(o, k):
                raise AttributeError("no dusk_opt_options field " + k)
            setattr(o, k, v)
        r = OptResult()
        r.struct_size = C.sizeof(OptResult)
        n = 3 * self.natom
        xyz = (C.c_double * n)()
        self.lib.check(self.lib.c.dusk_optimize(self.h, C.byref(o), C.byref(r), xyz, n), "dusk_optimize")
        return r, list(xyz)

    def frequencies(self, options=None, **fields):
        """Hessian by finite differences (method=FREQ_ANALYTIC: analytic, after run()), frequencies and thermochemistry at the handle's geometry (dusk_frequencies).
        Returns (FreqResult, frequencies in cm^-1 (nvib, imaginary negative), Hessian 3N x 3N hartree/bohr^2)."""
        o = options or self.lib.default_freq_options()
        for k, v in fields.items():
            if not hasattr(o, k):
                raise AttributeError("no dusk_freq_options field " + k)
            setattr(o, k, v)
        r = FreqResult()
        r.struct_size = C.sizeof(FreqResult)
        n = 3 * self.natom
        freq, hess = (C.c_double * n)(), (C.c_double * (n * n))()
        self.lib.check(self.lib.c.dusk_frequencies(self.h, C.byref(o), C.byref(r), freq, n, hess, n * n),
                       "dusk_frequencies")
        return r, list(freq)[:r.nvib], self._shape(hess, (n, n))

    def write_molden(self, path):
        self.lib.check(self.lib.c.dusk_write_molden(self.h, path.encode()), "dusk_write_molden")
