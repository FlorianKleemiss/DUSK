# Consumer of an installed DUSK, built outside the DUSK tree:
#   cmake -S tests/install_check -B <dir> -DCMAKE_PREFIX_PATH="<dusk prefix>;<bite prefix>" [-DMKL_DIR=<mkl cmake dir>]
cmake_minimum_required(VERSION 3.25)
project(dusk_install_check LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(dusk CONFIG REQUIRED)
if(dusk_SHARED)
  # a shared DUSK exports the C interface only
  add_executable(install_check capi_main.c)
  set_target_properties(install_check PROPERTIES LINKER_LANGUAGE CXX)  # dusk is C++ (STL runtime)
else()
  add_executable(install_check main.cpp)
endif()
target_link_libraries(install_check PRIVATE dusk::dusk)
target_compile_definitions(install_check PRIVATE INSTALL_CHECK_BASIS_DIR="${dusk_BASIS_DIR}")
