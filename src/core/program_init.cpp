// Linked into DUSK's own programs and tests only (CMake target dusk_program_init), never into the library: their
// pthreads OpenBLAS runs its parallel jobs on OpenMP threads (blas::openblas_on_openmp, src/core/blas.hpp). A host
// program linking DUSK keeps its OpenBLAS as it set it up unless it opts in.
#include "core/blas.hpp"

namespace {
[[maybe_unused]] const bool openblas_on_openmp = dusk::blas::openblas_on_openmp();
}  // namespace
