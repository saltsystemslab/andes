cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(andes VERSION 1.0.0 LANGUAGES CXX CUDA)

# PROJECT_IS_TOP_LEVEL is provided automatically by CMake >= 3.21. Define a
# compatibility fallback so we can keep cmake_minimum_required at 3.18 while
# still distinguishing "andes is the build" from "andes is add_subdirectory'd /
# FetchContent'd into someone else's build".
if(NOT DEFINED PROJECT_IS_TOP_LEVEL)
  if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(PROJECT_IS_TOP_LEVEL ON)
  else()
    set(PROJECT_IS_TOP_LEVEL OFF)
  endif()
endif()



###################################################################################################
# - build type ------------------------------------------------------------------------------------

# Set a default build type if none was specified
set(DEFAULT_BUILD_TYPE "Release")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  message(STATUS "Setting build type to '${DEFAULT_BUILD_TYPE}' since none specified.")
  set(CMAKE_BUILD_TYPE "${DEFAULT_BUILD_TYPE}" CACHE STRING "Choose the type of build." FORCE)
  # Set the possible values of build type for cmake-gui
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Debug")

  message("CMAKE in debug mode. Appending CUDA Debug flags.")
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -g")

endif()

# Honor a user-supplied -DGPU_ARCHS=... (e.g. when configuring on a node that
# cannot see the target GPU). Otherwise probe the local device.
# Read cache entry explicitly for cmake 4.x compatibility (cache variables are
# not automatically promoted to normal scope in newer cmake policy modes).
if(DEFINED CACHE{GPU_ARCHS} AND NOT "$CACHE{GPU_ARCHS}" STREQUAL "")
  set(GPU_ARCHS "$CACHE{GPU_ARCHS}")
elseif(NOT DEFINED GPU_ARCHS OR GPU_ARCHS STREQUAL "")
  set(GPU_ARCHS "")
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EvalGpuArchs.cmake)
  evaluate_gpu_archs(GPU_ARCHS)
endif()

# Autodetect can return empty when nvcc fails to compile the probe (e.g. login
# node with no CUDA driver, missing toolkit, broken cudart). Fail loudly with a
# pointer at the explicit override instead of silently producing a binary that
# targets no architecture.
if("${GPU_ARCHS}" STREQUAL "")
  message(FATAL_ERROR
    "GPU_ARCHS is empty after autodetect. The probe in cmake/EvalGpuArchs.cmake "
    "likely failed to compile or run (no CUDA driver, missing toolkit, etc.). "
    "Pass -DGPU_ARCHS=<sm> explicitly — e.g. -DGPU_ARCHS=90 for H100/H200, "
    "80 for A100, 70 for V100. See ${PROJECT_BINARY_DIR}/eval_gpu_archs.stderr.log "
    "for the probe's stderr.")
endif()

message(STATUS "Building for CUDA architectures: ${GPU_ARCHS}")

#set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda-12.1)

find_package(CUDAToolkit 12.8 REQUIRED)
set(CMAKE_CUDA_RUNTIME_LIBRARY SHARED)

set(CPM_SOURCE_CACHE ${CMAKE_CURRENT_SOURCE_DIR}/cache)

#package manager
include(cmake/CPM.cmake)

## Package Target

add_library(andes INTERFACE)


target_include_directories(andes INTERFACE
                           "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
                           $<INSTALL_INTERFACE:include>)

CPMAddPackage(
  NAME gallatin
  GITHUB_REPOSITORY saltsystemslab/gallatin
  GIT_TAG f65a085414527c95c7197b724c90cb9740f105dc  # gallatin main used for the paper runs
)

CPMAddPackage (
  NAME argparse
  GITHUB_REPOSITORY p-ranav/argparse
  GIT_TAG d924b84eba1f0f0adf38b20b7b4829f6f65b6570  # argparse master (v3.2+2)
)

# gpustr (github.com/saltsystemslab/gpu_strings): GPU strings for gpu_error's
# logging, andes_assert messages and andes/utils/device_string.cuh. Uses
# GPUSTR_SOURCE_DIR, else a sibling ../gpu_strings checkout, else fetches it.
set(GPUSTR_SOURCE_DIR "" CACHE PATH "Local gpu_strings checkout (empty: sibling ../gpu_strings, else fetch)")
if(NOT TARGET gpustr)
  if(NOT GPUSTR_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../gpu_strings/include/gpustr/gpustr.hpp")
    set(GPUSTR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../gpu_strings")
  endif()
  if(GPUSTR_SOURCE_DIR)
    message(STATUS "gpustr: local checkout ${GPUSTR_SOURCE_DIR}")
    add_subdirectory("${GPUSTR_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/_deps/gpustr-build")
  else()
    CPMAddPackage(NAME gpustr GIT_REPOSITORY git@github.com:saltsystemslab/gpu_strings.git GIT_TAG main)
  endif()
endif()

add_subdirectory(gpu_error)

#macro for configuring executable
# depends on GPU_ERROR
include(cmake/ConfigureExecutable.cmake)

set(ANN_TESTS_BINARY_DIR "${CMAKE_BINARY_DIR}/tests")

target_link_libraries(andes INTERFACE gpu_error)
target_link_libraries(andes INTERFACE gpustr)
target_link_libraries(andes INTERFACE gallatin)
target_link_libraries(andes INTERFACE argparse)
target_link_libraries(andes INTERFACE cudadevrt)


# Namespaced alias so downstream FetchContent/add_subdirectory consumers can
# link `andes::andes` — the `::` form also makes a typo'd target name fail
# loudly at configure time instead of silently linking nothing.
add_library(andes::andes ALIAS andes)

# Propagate the language/flags any consumer compiling .cu against andes'
# headers requires, so external (FetchContent) builds match the in-tree build.
# These are additive; the in-tree build also sets the same flags globally
# below (a duplicated nvcc flag is harmless).
target_compile_features(andes INTERFACE cxx_std_20)
target_compile_options(andes INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda --expt-relaxed-constexpr -rdc=true>)


option(LINFO "Add lineInfo for NSight Compute profiling" OFF)

if (LINFO)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif(LINFO)

option(PTXAS_VERBOSE "Enable verbose PTX assembly output" OFF)

if (PTXAS_VERBOSE)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xptxas=-v")
endif(PTXAS_VERBOSE)

option(ANDES_DEBUG "Enable andes assertions" OFF)
if(ANDES_DEBUG)
    target_compile_definitions(andes INTERFACE ANDES_DEBUG)
endif()

option(ANDES_STATS "Enable executor launch statistics" OFF)
if(ANDES_STATS)
    target_compile_definitions(andes INTERFACE ANDES_STATS)
endif()

option(ANDES_AUTOTUNE "Enable .submit_autotune() JIT autotune sweeps" ON)
if(ANDES_AUTOTUNE)
    # Gate the .submit_autotune() body. When OFF, the method falls through
    # to a plain submit().get() at the call site (zero overhead).
    target_compile_definitions(andes INTERFACE ANDES_AUTOTUNE)

    # JIT driver needs to know:
    #   1. The consuming target's include paths (so nvcc -I... matches the AOT).
    #      `$<TARGET_PROPERTY:INCLUDE_DIRECTORIES>` evaluates against the
    #      CONSUMING target at use time, not against andes itself — this is
    #      what makes the driver see e.g. -I/path/to/gallatin even if andes
    #      didn't declare that dir.
    #   2. The CUDA arch to compile variants for. Use GPU_ARCHS — the arch the
    #      project actually builds for (targets get CUDA_ARCHITECTURES from it).
    #      CMAKE_CUDA_ARCHITECTURES is NOT set globally here, so keying off it
    #      left ANDES_AUTOTUNE_ARCH undefined and the JIT fell back to the wrong
    #      hardcoded default (sm_120) — every variant then failed to compile.
    #      Format the first entry as `sm_NNN`.
    # `|` separator avoids CMake's `;`-as-list-separator interpretation and
    # also stays out of trouble with shell parsing. The cuh splits on `|`.
    target_compile_definitions(andes INTERFACE
        "ANDES_AUTOTUNE_INCLUDES=\"$<JOIN:$<TARGET_PROPERTY:INCLUDE_DIRECTORIES>,|>\""
    )
    set(_andes_at_archs "${GPU_ARCHS}")
    if(NOT _andes_at_archs AND CMAKE_CUDA_ARCHITECTURES)
        set(_andes_at_archs "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    if(_andes_at_archs)
        list(GET _andes_at_archs 0 _andes_first_arch)
        target_compile_definitions(andes INTERFACE
            "ANDES_AUTOTUNE_ARCH=\"sm_${_andes_first_arch}\""
        )
        message(STATUS "Autotune JIT arch: sm_${_andes_first_arch}")
    endif()
endif()

# Per-target hook: inject ANDES_AUTOTUNE_USER_SOURCE = abs path of the target's
# first .cu source. When ANDES_AUTOTUNE=OFF this is a no-op and .submit_autotune()
# falls through to plain submit().get() at the call site.
function(andes_register_autotune target)
    if(NOT ANDES_AUTOTUNE)
        return()
    endif()
    get_target_property(_srcs ${target} SOURCES)
    if(NOT _srcs)
        message(WARNING "andes_register_autotune(${target}): target has no SOURCES")
        return()
    endif()
    foreach(_s ${_srcs})
        if(_s MATCHES "\\.cu$")
            get_filename_component(_abs "${_s}" ABSOLUTE)
            target_compile_definitions(${target} PRIVATE
                "ANDES_AUTOTUNE_USER_SOURCE=\"${_abs}\"")
            return()
        endif()
    endforeach()
    message(WARNING "andes_register_autotune(${target}): no .cu source found")
endfunction()

option(ANDES_USE_BUDDY_ALLOCATOR "Use toy buddy allocator instead of Gallatin (for benchmarking)" OFF)
if(ANDES_USE_BUDDY_ALLOCATOR)
    target_compile_definitions(andes INTERFACE ANDES_USE_BUDDY_ALLOCATOR)
endif()

# Memory-safety debug modes. Both are opt-in, independent, and intended for
# debugging only. Do not enable for performance runs.
option(ANDES_POISON "Wrap every allocation with red zones and trap on OOB/use-after-free" OFF)
if(ANDES_POISON)
    target_compile_definitions(andes INTERFACE ANDES_POISON)
endif()

option(ANDES_TRACK_ALLOCS "Track every allocation in a managed-memory hash table; report leaks at shutdown" OFF)
if(ANDES_TRACK_ALLOCS)
    target_compile_definitions(andes INTERFACE ANDES_TRACK_ALLOCS)
endif()

# Tracker capacity controls (only meaningful when ANDES_TRACK_ALLOCS=ON).
# Tracker slots = (pool_bytes / ANDES_TRACK_MIN_ALLOC) * ANDES_TRACK_LOAD_FACTOR.
# At 16 B per slot, an 8 GiB pool with min=32, load=2 needs ~8 GiB managed RAM.
if(NOT DEFINED ANDES_TRACK_MIN_ALLOC)
    set(ANDES_TRACK_MIN_ALLOC 32)
endif()
if(NOT DEFINED ANDES_TRACK_LOAD_FACTOR)
    set(ANDES_TRACK_LOAD_FACTOR 2)
endif()
target_compile_definitions(andes INTERFACE
    ANDES_TRACK_MIN_ALLOC=${ANDES_TRACK_MIN_ALLOC}
    ANDES_TRACK_LOAD_FACTOR=${ANDES_TRACK_LOAD_FACTOR})

# Global toolchain/flag mutation. Only apply when andes is the top-level
# project — otherwise these would silently clobber a parent build's compiler
# selection and CUDA flags. External consumers instead receive what they need
# via the andes INTERFACE target (cxx_std_20 + the nvcc flags set above).
if(PROJECT_IS_TOP_LEVEL)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
  set(CMAKE_C_COMPILER $ENV{CC})
  set(CMAKE_CXX_COMPILER $ENV{CXX})
  #disable for dcpt
  #set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --time timing.txt -res-usage")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  # `--expt-relaxed-constexpr` is on the default nvcc invocation so downstream
  # users (notably the andes_fuzz harnesses) building single-TU against andes'
  # headers exercise the same template paths the cmake suite does. Without it,
  # template-heavy paths that route a `<type_traits>` constexpr through device
  # code only fail in downstream builds — see andes_fuzz bug #10 for the
  # motivating regression.
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -rdc=true -lcudadevrt -lcudart --extended-lambda --expt-relaxed-constexpr")
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

set_target_properties(andes PROPERTIES CMAKE_CUDA_RUNTIME_LIBRARY Static)
set_target_properties(andes PROPERTIES CUDA_SEPARABLE_COMPILATION ON )

option(ANDES_CORRECTNESS "Configure CMake to build correctness tests for components" ${PROJECT_IS_TOP_LEVEL})


if (ANDES_CORRECTNESS)

  add_subdirectory(correctness_tests)

endif(ANDES_CORRECTNESS)

# Benchmarks reuse correctness_tests' culib targets, so must come after.
# OFF by default — benchmarks are not part of the test suite, and pulling
# them into a casual `cmake --build .` only slows down normal dev cycles.
option(ANDES_BENCHMARKS "Build standalone performance benchmarks" OFF)

if (ANDES_BENCHMARKS)
  if (NOT ANDES_CORRECTNESS)
    message(FATAL_ERROR "ANDES_BENCHMARKS=ON requires ANDES_CORRECTNESS=ON (benchmarks link against test culibs)")
  endif()
  add_subdirectory(benchmarks)
endif()

# Add debug tests
option(ANDES_DEBUG_TESTS "Build andes debug tests" ${PROJECT_IS_TOP_LEVEL})

if (ANDES_DEBUG_TESTS)
  add_subdirectory(debug)
endif(ANDES_DEBUG_TESTS)

# Add demos
option(ANDES_DEMOS "Build andes parallel demos" ${PROJECT_IS_TOP_LEVEL})

if (ANDES_DEMOS)
  add_subdirectory(demos)
endif(ANDES_DEMOS)

# Add examples
option(ANDES_EXAMPLES "Build andes examples" ${PROJECT_IS_TOP_LEVEL})

if (ANDES_EXAMPLES)
  add_subdirectory(examples)
endif(ANDES_EXAMPLES)

# Add Doxygen documentation
option(BUILD_DOCS "Build documentation using Doxygen" OFF)

if (BUILD_DOCS)
  find_package(Doxygen)
  if (DOXYGEN_FOUND)
    set(DOXYGEN_IN ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile)
    set(DOXYGEN_OUT ${CMAKE_CURRENT_BINARY_DIR}/Doxyfile)
    
    configure_file(${DOXYGEN_IN} ${DOXYGEN_OUT} @ONLY)
    message("Doxygen build started")
    
    add_custom_target(docs
      COMMAND ${DOXYGEN_EXECUTABLE} ${DOXYGEN_OUT}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      COMMENT "Generating API documentation with Doxygen"
      VERBATIM)
  else (DOXYGEN_FOUND)
    message("Doxygen not found. Documentation will not be built.")
  endif (DOXYGEN_FOUND)
endif(BUILD_DOCS)


# ------------------------------------------------------------------------------
# Optional install + find_package(andes) support.
#
# OFF for non-top-level builds so FetchContent/add_subdirectory consumers are
# unaffected. andes and ALL its dependencies (gpu_error, gallatin, argparse) are
# header-only, so instead of install(EXPORT) — which would require exporting the
# CPM-fetched dependency targets that have no coordinated export set — we install
# the combined header tree and ship a small hand-written config that defines the
# andes::andes imported target. A consumer then does:
#
#     find_package(andes REQUIRED)
#     target_link_libraries(my_target PRIVATE andes::andes)
#
option(ANDES_INSTALL "Generate install rules and a find_package(andes) config" ${PROJECT_IS_TOP_LEVEL})
if(ANDES_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)

  # andes' own headers + its header-only dependencies, merged into one include
  # tree (roots: andes/, gpu_error/, gallatin/, argparse/).
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/gpu_error/include/
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  # gpustr headers (local checkout, or CPM's gpustr_SOURCE_DIR when fetched)
  set(_gpustr_dir "${GPUSTR_SOURCE_DIR}")
  if(NOT _gpustr_dir)
    set(_gpustr_dir "${gpustr_SOURCE_DIR}")
  endif()
  if(_gpustr_dir AND EXISTS "${_gpustr_dir}/include/gpustr")
    install(DIRECTORY ${_gpustr_dir}/include/gpustr DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  endif()
  if(gallatin_SOURCE_DIR AND EXISTS "${gallatin_SOURCE_DIR}/include")
    install(DIRECTORY ${gallatin_SOURCE_DIR}/include/
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  endif()
  if(argparse_SOURCE_DIR AND EXISTS "${argparse_SOURCE_DIR}/include")
    install(DIRECTORY ${argparse_SOURCE_DIR}/include/
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  endif()

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/andes-config-version.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)
  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/andes-config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/andes-config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/andes)
  install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/andes-config.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/andes-config-version.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/andes)
endif()


