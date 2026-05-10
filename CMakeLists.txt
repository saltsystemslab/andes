cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(andes VERSION 1.0 LANGUAGES CXX CUDA)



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
if(NOT DEFINED GPU_ARCHS OR GPU_ARCHS STREQUAL "")
  set(GPU_ARCHS "")
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EvalGpuArchs.cmake)
  evaluate_gpu_archs(GPU_ARCHS)
endif()

#set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda-12.1)

find_package(CUDAToolkit 11.8 REQUIRED)
set(CMAKE_CUDA_RUNTIME_LIBRARY SHARED)

set(CPM_SOURCE_CACHE ${CMAKE_CURRENT_SOURCE_DIR}/cache)

#package manager
include(cmake/CPM.cmake)

## Package Target

add_library(andes INTERFACE)


target_include_directories(andes INTERFACE
                           "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
                           $<INSTALL_INTERFACE:include>)

# Also create gpu_ann as an alias for backward compatibility
add_library(gpu_ann INTERFACE)
target_include_directories(gpu_ann INTERFACE
                           "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
                           $<INSTALL_INTERFACE:include>)



CPMAddPackage(
  NAME gallatin
  GITHUB_REPOSITORY saltsystemslab/gallatin
  GIT_TAG origin/inlined_commands
)

# Patch boot_shared_block_container and boot_shared_block_container_one_thread
# into an anonymous namespace so compute-sanitizer doesn't flag them as
# "Duplicate entry kernels" when multiple TUs include gallatin.cuh.
# The marker comment lets us skip the patch on re-configure.
if(gallatin_SOURCE_DIR)
  set(_gallatin_cuh "${gallatin_SOURCE_DIR}/include/gallatin/allocators/gallatin.cuh")
  if(EXISTS "${_gallatin_cuh}")
    file(READ "${_gallatin_cuh}" _gallatin_content)
    if(NOT _gallatin_content MATCHES "andes-anon-patch")
      execute_process(
        COMMAND python3 -c
          "import sys
path = sys.argv[1]
with open(path) as f:
    t = f.read()
# Open anon namespace before first boot kernel, close it before print_overhead_kernel
t = t.replace(
    'template <typename allocator>\\n__global__ void boot_shared_block_container(',
    'namespace { // andes-anon-patch\\ntemplate <typename allocator>\\n__global__ void boot_shared_block_container(')
t = t.replace(
    'template <typename allocator>\\n__global__ void print_overhead_kernel(',
    '} // end andes-anon-patch\\ntemplate <typename allocator>\\n__global__ void print_overhead_kernel(')
with open(path, 'w') as f:
    f.write(t)
print('Patched ' + path)"
        "${_gallatin_cuh}"
        RESULT_VARIABLE _patch_result
      )
      if(NOT _patch_result EQUAL 0)
        message(WARNING "Failed to patch Gallatin boot_shared_block_container")
      endif()
    endif()
  endif()
endif()

CPMAddPackage (
  NAME argparse
  GITHUB_REPOSITORY p-ranav/argparse
  GIT_TAG origin/master
)

add_subdirectory(gpu_error)

#macro for configuring executable
# depends on GPU_ERROR
include(cmake/ConfigureExecutable.cmake)

set(ANN_TESTS_BINARY_DIR "${CMAKE_BINARY_DIR}/tests")

target_link_libraries(andes INTERFACE ssl crypto)
target_link_libraries(andes INTERFACE gpu_error)
target_link_libraries(andes INTERFACE gallatin)
target_link_libraries(andes INTERFACE argparse)
target_link_libraries(andes INTERFACE cudadevrt)

# Backward compatibility
target_link_libraries(gpu_ann INTERFACE ssl crypto)
target_link_libraries(gpu_ann INTERFACE gpu_error)
target_link_libraries(gpu_ann INTERFACE gallatin)
target_link_libraries(gpu_ann INTERFACE argparse)
target_link_libraries(gpu_ann INTERFACE cudadevrt)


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

option(ANDES_AUTOTUNE "Enable autotune metadata emission" OFF)
if(ANDES_AUTOTUNE)
    target_compile_definitions(andes INTERFACE ANDES_AUTOTUNE)
endif()

# Autotune step block size overrides (set by scripts/autotune.py)
foreach(i RANGE 0 15)
    if(DEFINED ANDES_TUNE_STEP_${i}_BLOCK)
        target_compile_definitions(andes INTERFACE ANDES_TUNE_STEP_${i}_BLOCK=${ANDES_TUNE_STEP_${i}_BLOCK})
    endif()
endforeach()

if(DEFINED ANDES_TUNE_STOP_AFTER_STEP)
    target_compile_definitions(andes INTERFACE ANDES_TUNE_STOP_AFTER_STEP=${ANDES_TUNE_STOP_AFTER_STEP})
endif()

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

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_COMPILER $ENV{CC})
set(CMAKE_CXX_COMPILER $ENV{CXX})
#disable for dcpt
#set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --time timing.txt -res-usage --expt-relaxed-constexpr")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}") 
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -rdc=true -lcudadevrt -lcudart --extended-lambda")
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set_target_properties(andes PROPERTIES CMAKE_CUDA_RUNTIME_LIBRARY Static)
set_target_properties(andes PROPERTIES CUDA_SEPARABLE_COMPILATION ON )

option(ANDES_CORRECTNESS "Configure CMake to build correctness tests for components" ON)


if (ANDES_CORRECTNESS)
  
  add_subdirectory(correctness_tests)

endif(ANDES_CORRECTNESS)

# Add debug tests
option(ANDES_DEBUG_TESTS "Build andes debug tests" ON)

if (ANDES_DEBUG_TESTS)
  add_subdirectory(debug)
endif(ANDES_DEBUG_TESTS)

# Add demos
option(ANDES_DEMOS "Build andes parallel demos" ON)

if (ANDES_DEMOS)
  add_subdirectory(demos)
endif(ANDES_DEMOS)

# Add examples
option(ANDES_EXAMPLES "Build andes examples" ON)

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


