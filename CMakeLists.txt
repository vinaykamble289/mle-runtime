# Top-level build used by scikit-build-core to produce the Python wheel.
# The native library itself is defined in cpp_core/CMakeLists.txt and can be
# built standalone (C/C++ SDK, tests, sanitizers) without Python.
cmake_minimum_required(VERSION 3.18)
project(mle_runtime LANGUAGES C CXX)

set(MLE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
add_subdirectory(cpp_core)

if(SKBUILD)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_core MODULE cpp_core/bindings/python_module.cpp)
  target_link_libraries(_core PRIVATE mle_core)
  if(MSVC)
    target_compile_options(_core PRIVATE /utf-8 /EHsc)
  endif()
  install(TARGETS _core LIBRARY DESTINATION mle_runtime RUNTIME DESTINATION mle_runtime)
endif()
