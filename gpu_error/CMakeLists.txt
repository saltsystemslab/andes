cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

project(gallatin VERSION 1.0 LANGUAGES CXX CUDA)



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

  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -G -g")

endif()

if(DEFINED CACHE{GPU_ARCHS} AND NOT "$CACHE{GPU_ARCHS}" STREQUAL "")
  set(GPU_ARCHS "$CACHE{GPU_ARCHS}")
  message("GPU_ARCHS is defined as ${GPU_ARCHS}")
elseif(DEFINED GPU_ARCHS AND NOT GPU_ARCHS STREQUAL "")
  message("GPU_ARCHS is defined as ${GPU_ARCHS}")
else()
  message("GPU_ARCHS not specified, auto-detecting GPU...")
  set(GPU_ARCHS "")
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/EvalGpuArchs.cmake)
  evaluate_gpu_archs(GPU_ARCHS)
endif()

#set(CUDA_TOOLKIT_ROOT_DIR /usr/local/cuda-12.1)

find_package(CUDAToolkit 11.8 REQUIRED)
set(CMAKE_CUDA_RUNTIME_LIBRARY SHARED)

#package manager
include(cmake/CPM.cmake)

#macro for configuring executable
include(cmake/ConfigureExecutable.cmake)

CPMAddPackage(
  NAME gallatin
  GITHUB_REPOSITORY saltsystemslab/gallatin
  # Keep in sync with the top-level andes pin (CPM dedups by package name, so
  # whichever configures first wins — they must agree).
  GIT_TAG f65a085414527c95c7197b724c90cb9740f105dc
)

# gpustr: the GPU string library custring/make_string are built on. A parent
# project (e.g. Andes) may already provide the target; otherwise use
# GPUSTR_SOURCE_DIR, a sibling ../gpu_strings checkout, or fetch it.
if(NOT TARGET gpustr)
  set(GPUSTR_SOURCE_DIR "" CACHE PATH "Local gpu_strings checkout (empty: sibling ../gpu_strings, else fetch)")
  if(NOT GPUSTR_SOURCE_DIR AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../gpu_strings/include/gpustr/gpustr.hpp")
    set(GPUSTR_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../gpu_strings")
  endif()
  if(GPUSTR_SOURCE_DIR)
    add_subdirectory("${GPUSTR_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/_deps/gpustr-build")
  else()
    CPMAddPackage(NAME gpustr GIT_REPOSITORY git@github.com:saltsystemslab/gpu_strings.git GIT_TAG main)
  endif()
endif()

## Package Target
add_library(gpu_error INTERFACE)

target_include_directories(gpu_error INTERFACE
                           "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
                           $<INSTALL_INTERFACE:include>)

target_link_libraries(gpu_error INTERFACE gallatin gpustr)


option(LINFO "Add lineInfo for NSight Compute profiling" OFF)

if (LINFO)
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif(LINFO)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_COMPILER $ENV{CC})
set(CMAKE_CXX_COMPILER $ENV{CXX})


set(GPU_ERR_TESTS_BINARY_DIR "${CMAKE_BINARY_DIR}/tests")

option(GPU_ERR_TESTS "Configure CMake to build tests for the allocator" OFF)

option(USE_ASSERTIONS "If enabled, assertions are present. Disabling this removes device-side asserts and errors." OFF)

# if (NOT USE_ASSERTIONS)

#   message("GPU-side Assertions are Disabled")
#   add_compile_definitions(GPU_NDEBUG)
#   add_definitions(-DGPU_NDEBUG) 
# endif()


if(GPU_ERR_TESTS)
    add_subdirectory(tests)
endif(GPU_ERR_TESTS)




