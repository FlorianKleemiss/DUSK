# DUSK_SHARED: the shared library exports only the C interface, so the C++ tests cannot link; only the python test is built
# (configure with -DDUSK_SHARED=ON -DDUSK_BUILD_TESTS=ON -DDUSK_BUILD_PROGRAMS=OFF)
include(${CMAKE_CURRENT_SOURCE_DIR}/python_test.cmake)
if(DUSK_SHARED)
  return()
endif()

add_executable(dusk_smoke smoke.cpp)
target_include_directories(dusk_smoke PRIVATE ${PROJECT_SOURCE_DIR}/third_party/doctest ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(dusk_smoke PRIVATE dusk::dusk dusk_program_init)
target_compile_definitions(dusk_smoke PRIVATE DUSK_BASIS_DIR="${PROJECT_SOURCE_DIR}/data/basis")

# libiomp5md.dll next to the exe (not via PATH)
if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")
  add_custom_command(TARGET dusk_smoke POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:dusk_smoke>")
endif()

add_test(NAME smoke COMMAND dusk_smoke)
set_tests_properties(smoke PROPERTIES LABELS fast PROCESSORS 2 ENVIRONMENT OMP_NUM_THREADS=2)

file(GLOB DUSK_TEST_SOURCES CONFIGURE_DEPENDS test_*.cpp)
add_executable(dusk_tests main.cpp ${DUSK_TEST_SOURCES})
target_include_directories(dusk_tests PRIVATE ${PROJECT_SOURCE_DIR}/third_party/doctest ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(dusk_tests PRIVATE dusk::dusk dusk_program_init)  # OpenBLAS jobs on OpenMP threads, as in the programs
target_compile_definitions(dusk_tests PRIVATE DUSK_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(TARGET dusk_cli)  # DUSK_BUILD_PROGRAMS=OFF: the "cli" cases compile to nothing
  target_compile_definitions(dusk_tests PRIVATE DUSK_CLI_EXE="$<TARGET_FILE:dusk_cli>")
  add_dependencies(dusk_tests dusk_cli)
endif()
if(bite_OPENMP_RUNTIME AND EXISTS "${bite_OPENMP_RUNTIME}")
  add_custom_command(TARGET dusk_tests POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${bite_OPENMP_RUNTIME}" "$<TARGET_FILE_DIR:dusk_tests>")
endif()
# one ctest entry per doctest name prefix ("cli" only where dusk_cli is built, see below): a test case named "jk: ..." runs in entry "jk"
# Thread budget per ctest entry: PROCESSORS reserves that many slots of `ctest -j<cpus>` and OMP_NUM_THREADS gives the entry as many threads,
# so the fast label runs several suites side by side on one node (verify.sh: -j16 on 16 cpus; the sum of running entries never exceeds -j).
# The long suites get more threads; the cases that test threading set their own thread counts. Plain `ctest -L fast` (no -j) is unchanged
# apart from the thread count per entry. Override with -DDUSK_TEST_THREADS=<n> (all entries) when profiling.
set(DUSK_TEST_THREADS_8 tddft lindep)
set(DUSK_TEST_THREADS_4 local hessian gradient dft cc ecp reference jk)
function(dusk_test_threads suite)
  set(n 2)
  if(suite IN_LIST DUSK_TEST_THREADS_8)
    set(n 8)
  elseif(suite IN_LIST DUSK_TEST_THREADS_4)
    set(n 4)
  endif()
  if(DUSK_TEST_THREADS)
    set(n ${DUSK_TEST_THREADS})
  endif()
  set_tests_properties(${suite} PROPERTIES PROCESSORS ${n} ENVIRONMENT OMP_NUM_THREADS=${n})
endfunction()
# Each entry runs in its own working directory (wd/<entry>): cases that write scratch files to the default scratch_dir
# (the working directory) cannot meet another entry's files under ctest -j ("mp2: scratch files only in scratch_dir ..."
# counts dusk-* files in its working directory).
function(dusk_test_wd entry)
  file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/wd/${entry})
  set_tests_properties(${entry} PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/wd/${entry})
endfunction()
foreach(suite unit physics reference jk dft perturbation convergence capi ecp hard solver input mp2 cc mpn eeq d4 gradient ce local response ci tddft d3 dh lindep x2c pyref cosx pcm opt hessian)
  add_test(NAME ${suite} COMMAND dusk_tests -tc=${suite}*)
  dusk_test_wd(${suite})
  set_tests_properties(${suite} PROPERTIES LABELS fast)
  dusk_test_threads(${suite})
endforeach()
if(TARGET dusk_cli)  # the cli cases run the dusk_cli executable; without programs they are not registered
  add_test(NAME cli COMMAND dusk_tests -tc=cli*)
  dusk_test_wd(cli)
  set_tests_properties(cli PROPERTIES LABELS fast)
  dusk_test_threads(cli)
endif()
# install: install to a temporary prefix and build/run tests/install_check against it, static and DUSK_SHARED=ON
# (slow: a second build of the library). The configure arguments of this build that the second one needs are forwarded.
if(DUSK_INSTALL)
  set(_fwd "")
  foreach(v CMAKE_GENERATOR CMAKE_BUILD_TYPE CMAKE_C_COMPILER CMAKE_CXX_COMPILER CMAKE_EXE_LINKER_FLAGS
            CMAKE_SHARED_LINKER_FLAGS CMAKE_BUILD_RPATH CMAKE_MAKE_PROGRAM DUSK_ENV_PREFIX DUSK_BITE_PREFIX bite_DIR
            MKL_DIR OpenBLAS_DIR BITE_OPENMP BITE_BLAS BITE_ENV_PREFIX FETCHCONTENT_SOURCE_DIR_LIBXC DUSK_WITH_LIBXC)
    if(DEFINED ${v})
      if(v STREQUAL "CMAKE_GENERATOR")
        list(APPEND _fwd "-G${CMAKE_GENERATOR}")
      else()
        list(APPEND _fwd "-D${v}=${${v}}")
      endif()
    endif()
  endforeach()
  if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_LIBXC AND DUSK_WITH_LIBXC AND DEFINED libxc_SOURCE_DIR)
    list(APPEND _fwd "-DFETCHCONTENT_SOURCE_DIR_LIBXC=${libxc_SOURCE_DIR}")
  endif()
  if(DUSK_ENV_PREFIX AND NOT DEFINED MKL_DIR)  # BITE's package config (the consumer) finds MKL through MKL_DIR
    list(APPEND _fwd "-DMKL_DIR=${DUSK_ENV_PREFIX}/lib/cmake/mkl")
  endif()
  string(REPLACE ";" "|" _fwd "${_fwd}")
  add_test(NAME install COMMAND ${CMAKE_COMMAND} -DSRC=${PROJECT_SOURCE_DIR} -DBUILD=${PROJECT_BINARY_DIR}
           -DWORK=${CMAKE_CURRENT_BINARY_DIR}/install_check_work "-DFWD=${_fwd}" "-DBITE_PREFIX=${DUSK_BITE_PREFIX}"
           "-DCC=${CMAKE_C_COMPILER}" "-DCXX=${CMAKE_CXX_COMPILER}" -P ${CMAKE_CURRENT_SOURCE_DIR}/install_check/run.cmake)
  # the compilers of this build are forwarded; where they are not there (Slurm nodes lack /usr/bin/gcc) the test skips
set_tests_properties(install PROPERTIES LABELS slow TIMEOUT 3000 SKIP_REGULAR_EXPRESSION "install_check: SKIP")
endif()
# long cases are named "slow-<area>: ..." and only run with ctest -L slow. One ctest entry per area (labels slow and slow-<area>,
# so `ctest -L slow-cc` or verify.sh -L slow-cc runs one area), so that `ctest -L slow -j16` packs them (PROCESSORS) and each entry has its own
# timeout; a single entry for all of them exceeded 3600 s. Wall time of the entries: see CHANGES.md (AB1). A new area is added to this list;
# the entry slow-guard (label fast) fails when a slow-* case belongs to none of them.
set(DUSK_SLOW_AREAS cc ci convergence cosx dft dh ecp gradient hard hessian jk lindep local mp2 opt perturbation reference response solver tddft x2c)
set(DUSK_SLOW_THREADS_8 "")
foreach(area ${DUSK_SLOW_AREAS})
  add_test(NAME slow-${area} COMMAND dusk_tests "-tc=slow-${area}:*")
  dusk_test_wd(slow-${area})
  set(n 4)
  if(area IN_LIST DUSK_SLOW_THREADS_8)
    set(n 8)
  endif()
  if(DUSK_TEST_THREADS)
    set(n ${DUSK_TEST_THREADS})
  endif()
  set_tests_properties(slow-${area} PROPERTIES LABELS "slow;slow-${area}" TIMEOUT 3600 PROCESSORS ${n} ENVIRONMENT OMP_NUM_THREADS=${n})
endforeach()
# every slow-* case is in one of the entries above: the case count of -tc=slow* equals the sum over the areas and every name is slow-<area>:
add_test(NAME slow-guard COMMAND ${CMAKE_COMMAND} -DDUSK_TESTS=$<TARGET_FILE:dusk_tests> "-DAREAS=${DUSK_SLOW_AREAS}"
         -P ${CMAKE_CURRENT_SOURCE_DIR}/slow_guard.cmake)
set_tests_properties(slow-guard PROPERTIES LABELS fast PROCESSORS 1 ENVIRONMENT OMP_NUM_THREADS=1)
