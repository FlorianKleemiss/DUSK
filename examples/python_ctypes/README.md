# DUSK from Python (ctypes)

`dusk_ctypes.py` binds the C API (`include/dusk/dusk.h`) of the shared library with the standard library only (numpy is
used for matrices when installed). `run_water.py` runs water def2-SVP HF and PBE, the HF gradient, the orbital energies, a
callback perturbation and HF in C-PCM water, and prints the energies.

## Use

```sh
cmake -S . -B build/shared -DDUSK_SHARED=ON      # libdusk.so exports the C interface only; BITE and libxc are inside
cmake --build build/shared -j
DUSK_LIB=build/shared/libdusk.so python3 examples/python_ctypes/run_water.py
```

If the library needs a runtime that is not on the default path (Intel OpenMP of an MKL build, OpenBLAS), put it on
`LD_LIBRARY_PATH` (`PATH` on Windows). `DUSK_LIB` may also be the directory holding the library.

```python
import dusk_ctypes as dusk
lib = dusk.load()                                   # DUSK_LIB, else libdusk.* below the source tree
with dusk.Scf(lib, [8, 1, 1], xyz_bohr, basis="def2-svp") as s:
    r = s.run("pbe", grid_level=3)                  # method and any dusk_options field by name
    print(r.energy, s.gradient(), s.matrix(dusk.Q_D_TOTAL).shape)
    s.add_callback(lambda D, F: ..., strength=0.01) # E_p[D] and F = dE_p/dD, numpy views of the C buffers
with dusk.Scf(lib, [8, 1, 1], xyz_bohr, basis="def2-svp") as s:
    r = s.run("hf", solvent_name="water", relativity=dusk.RELATIVITY_NONE)   # r.e_solvent
    opt, xyz_min = s.optimize(max_steps=50)         # dusk_optimize: OptResult (energy, steps, converged), xyz
with dusk.Scf(lib, [8, 1, 1], xyz_min, basis="def2-svp") as m:
    m.run("hf", conv_energy=1e-9, conv_commutator=1e-9)               # the options the displaced SCFs take
    fr, freq, hess = m.frequencies(symmetry_number=2)   # dusk_frequencies: FreqResult (zpe, h, s, g, ...), cm^-1;
                                                       # method=dusk_ctypes.FREQ_ANALYTIC (after m.run()): analytic Hessian, cphf_tolerance, cphf_max_iterations, cphf_batch
```

## Versioning

`Options`, `Result`, `OptOptions`, `OptResult`, `FreqOptions` and `FreqResult` mirror the structs of `dusk.h` field for field and send `struct_size` of what this file
declares; the defaults come from `dusk_*_options_init(struct, sizeof)`, which writes no more than that size. A newer
library fills the rest with defaults and writes no more of a result than `struct_size`; when `dusk.h`
appends fields, append them in `dusk_ctypes.py` (never reorder). A library older than this file writes and reads only
its own part of each struct; a library without `dusk_options_init` (before 2026-12-19) is not supported.

## Test

ctest `python` (label fast, about 10 s) runs `run_water.py` against `tests/ref/python_water.txt` (energies 1e-10, gradient
1e-8). That file is checked against the C++ API by the static suite `pyref`, so the python value equals the C++ one to
1e-10. The test needs a shared library: configure the test build itself as shared
(`-DDUSK_SHARED=ON -DDUSK_BUILD_TESTS=ON -DDUSK_BUILD_PROGRAMS=OFF`; only the python test is built then, the C++ tests
need the static library) or point a static build at one with `-DDUSK_PYTHON_LIB=<libdusk.so>`. Otherwise it skips
(exit code 77). Fortran bindings are not part of this example.
