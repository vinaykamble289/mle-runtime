cmake_minimum_required(VERSION 3.18)
project(mle_core VERSION 3.0.0 LANGUAGES C CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(MLE_TOP_LEVEL ON)
else()
  set(MLE_TOP_LEVEL OFF)
endif()

option(MLE_BUILD_TESTS "Build native unit tests" ${MLE_TOP_LEVEL})
option(MLE_BUILD_C_API "Build the shared C ABI library (mle_c)" ON)
set(MLE_SANITIZE "" CACHE STRING "Sanitizers for GCC/Clang builds, e.g. address,undefined or thread")
option(MLE_BUILD_FUZZER "Build the libFuzzer target mle_fuzz_loader (Clang only)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

if(MLE_TOP_LEVEL)
  # Keep executables and the C ABI DLL side by side so tests run without PATH changes.
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
endif()

add_library(mle_core STATIC
  src/core.cpp
  src/model.cpp
  src/session.cpp
  src/kernels.cpp
  src/kernels_avx2.cpp
  src/thread_pool.cpp
)
set_target_properties(mle_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(mle_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mle_core PUBLIC Threads::Threads)

# Baseline code generation is portable: no -march=native, no global AVX flags.
if(MSVC)
  target_compile_options(mle_core PRIVATE /W4 /permissive- /utf-8 /EHsc /wd4127)
  target_compile_definitions(mle_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  target_compile_options(mle_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
  # Only the AVX2 translation unit gets AVX2/FMA code generation; it is called
  # exclusively after runtime CPUID + XGETBV checks.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
    set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()

if(MLE_SANITIZE AND NOT MSVC)
  target_compile_options(mle_core PUBLIC -fsanitize=${MLE_SANITIZE} -fno-omit-frame-pointer -g)
  target_link_options(mle_core PUBLIC -fsanitize=${MLE_SANITIZE})
endif()

if(MLE_BUILD_C_API)
  add_library(mle_c SHARED src/c_api.cpp)
  target_link_libraries(mle_c PRIVATE mle_core)
  target_include_directories(mle_c PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  set_target_properties(mle_c PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
                                         VERSION ${PROJECT_VERSION} SOVERSION 1)
  if(MSVC)
    target_compile_options(mle_c PRIVATE /W4 /utf-8 /EHsc)
  endif()
  if(MLE_SANITIZE AND NOT MSVC)
    # Programs that link only the C ABI (e.g. the C test) need the sanitizer runtime too.
    target_link_options(mle_c PUBLIC -fsanitize=${MLE_SANITIZE})
  endif()
endif()

if(MLE_BUILD_TESTS)
  enable_testing()
  add_executable(mle_native_tests tests/test_native.cpp)
  target_link_libraries(mle_native_tests PRIVATE mle_core)
  target_include_directories(mle_native_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  add_test(NAME native_tests COMMAND mle_native_tests)
  add_test(NAME native_tests_scalar COMMAND mle_native_tests --force-scalar)
  add_executable(mle_fuzz_smoke tests/fuzz_model_loader.cpp)
  target_link_libraries(mle_fuzz_smoke PRIVATE mle_core)
  target_compile_definitions(mle_fuzz_smoke PRIVATE MLE_FUZZ_STANDALONE)
  add_test(NAME fuzz_smoke COMMAND mle_fuzz_smoke 20000)
  if(MLE_BUILD_C_API)
    add_executable(mle_c_api_test tests/test_c_api.c)
    target_link_libraries(mle_c_api_test PRIVATE mle_c)
    add_test(NAME c_api_test COMMAND mle_c_api_test)
  endif()
endif()

if(MLE_BUILD_FUZZER)
  if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "MLE_BUILD_FUZZER requires Clang (libFuzzer)")
  endif()
  add_executable(mle_fuzz_loader tests/fuzz_model_loader.cpp)
  target_link_libraries(mle_fuzz_loader PRIVATE mle_core)
  target_compile_options(mle_fuzz_loader PRIVATE -fsanitize=fuzzer)
  target_link_options(mle_fuzz_loader PRIVATE -fsanitize=fuzzer)
endif()

include(GNUInstallDirs)
if(MLE_TOP_LEVEL AND MLE_BUILD_C_API)
  install(TARGETS mle_c RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(FILES include/mle/c_api.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/mle)
endif()
