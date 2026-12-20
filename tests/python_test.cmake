# ctest `python`: examples/python_ctypes/run_water.py over a shared libdusk, energies against tests/ref/python_water.txt
# (itself checked against the C++ API by the static suite `pyref`). Needs Python 3 and a shared library: this build's with
# DUSK_SHARED=ON, otherwise -DDUSK_PYTHON_LIB=<libdusk.so> or it SKIPs (exit 77). ~10 s: label fast when the shared build
# is the one that runs it. A static test build on Linux (DUSK_PYTHON_TEST_SHARED, default ON) links libdusk_py.so from the
# PIC static archive (whole-archive, only a link step), so the test runs in every verify; -DDUSK_PYTHON_LIB overrides.
find_package(Python3 QUIET COMPONENTS Interpreter)
set(DUSK_PYTHON_LIB "" CACHE FILEPATH "libdusk.so of a DUSK_SHARED=ON build, for ctest python in a static build")
if(Python3_Interpreter_FOUND)
  if(DUSK_SHARED)
    set(_pylib "$<TARGET_FILE:dusk>")
  elseif(DUSK_PYTHON_LIB)
    set(_pylib "${DUSK_PYTHON_LIB}")
  elseif(_dusk_py_shared)
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/dusk_py_empty.cpp "")
    add_library(dusk_py SHARED ${CMAKE_CURRENT_BINARY_DIR}/dusk_py_empty.cpp)
    target_link_libraries(dusk_py PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,dusk>")
    set_target_properties(dusk_py PROPERTIES OUTPUT_NAME dusk_py)
    set(_pylib "$<TARGET_FILE:dusk_py>")
  else()
    set(_pylib "")
  endif()
  set(_pyexample ${PROJECT_SOURCE_DIR}/examples/python_ctypes)
  add_test(NAME python COMMAND ${Python3_EXECUTABLE} ${_pyexample}/run_water.py "--lib=${_pylib}"
           --reference ${CMAKE_CURRENT_SOURCE_DIR}/ref/python_water.txt)
  set_tests_properties(python PROPERTIES LABELS fast SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()
