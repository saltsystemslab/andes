
cmake_minimum_required(VERSION 3.18 FATAL_ERROR)


message("Adding correctness checks")


#setup static library to do CUDA stuff.

file(GLOB_RECURSE static_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/static_test_lib/*.cu)

add_library(static_test_lib STATIC "${static_sources}")

# Optimize compilation speed (Release only - keep debug info in Debug)
target_compile_options(static_test_lib PRIVATE 
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-Xcompiler=-fno-var-tracking-assignments>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-fno-var-tracking-assignments>
)

# Precompiled headers for common includes
target_precompile_headers(static_test_lib PRIVATE
    <cuda_runtime.h>
    <stdio.h>
    <vector>
    <andes/utils/andes_assert.cuh>
    <andes/core/flow.cuh>
    <andes/utils/global_allocator.cuh>
)

target_include_directories(static_test_lib PUBLIC
                           "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/static_test_lib>"
                           $<INSTALL_INTERFACE:include>)

target_link_libraries(static_test_lib PRIVATE andes)
target_link_libraries(static_test_lib PRIVATE cudadevrt cudart)



include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

#add in block test

set(GTEST_GPU_ARCHS "")
evaluate_gpu_archs(GTEST_GPU_ARCHS)

set_target_properties(static_test_lib PROPERTIES 
    CUDA_ARCHITECTURES ${GTEST_GPU_ARCHS}
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    UNITY_BUILD OFF  # Keep OFF - CUDA doesn't handle unity builds well with templates
)

enable_testing()

include(../cmake/ConfigureTestExecutable.cmake)

# Add flow chain tests
ConfigureTestExecutable(flow_chain_tests "${CMAKE_CURRENT_SOURCE_DIR}/flow_chain_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add multi queue tests
ConfigureTestExecutable(multi_queue_tests "${CMAKE_CURRENT_SOURCE_DIR}/multi_queue_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(task_executor_tests "${CMAKE_CURRENT_SOURCE_DIR}/task_executor_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_options(task_executor_tests PRIVATE "-fno-lto")

ConfigureTestExecutable(smem_allocator_tests "${CMAKE_CURRENT_SOURCE_DIR}/smem_allocator_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(task_queue_tests "${CMAKE_CURRENT_SOURCE_DIR}/task_queue_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(holder_queue_tests "${CMAKE_CURRENT_SOURCE_DIR}/holder_queue_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(for_each_tests "${CMAKE_CURRENT_SOURCE_DIR}/for_each_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(metadata_injection_tests "${CMAKE_CURRENT_SOURCE_DIR}/metadata_injection_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(block_tile_tests "${CMAKE_CURRENT_SOURCE_DIR}/block_tile_test.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(concurrent_vector_tests "${CMAKE_CURRENT_SOURCE_DIR}/concurrent_vector_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

ConfigureTestExecutable(aggregate_tests "${CMAKE_CURRENT_SOURCE_DIR}/aggregate_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add subflow tests
ConfigureTestExecutable(subflow_tests "${CMAKE_CURRENT_SOURCE_DIR}/subflow_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add while_loop tests
ConfigureTestExecutable(while_loop_tests "${CMAKE_CURRENT_SOURCE_DIR}/while_loop_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add reducer tests
ConfigureTestExecutable(reducer_tests "${CMAKE_CURRENT_SOURCE_DIR}/reducer_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add close tests
ConfigureTestExecutable(close_tests "${CMAKE_CURRENT_SOURCE_DIR}/close_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add local_vector tests
ConfigureTestExecutable(local_vector_tests "${CMAKE_CURRENT_SOURCE_DIR}/local_vector_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add recurse tests
ConfigureTestExecutable(recurse_tests "${CMAKE_CURRENT_SOURCE_DIR}/recurse_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add carry/readd tests
ConfigureTestExecutable(carry_readd_tests "${CMAKE_CURRENT_SOURCE_DIR}/carry_readd_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

# Add aggregate_by_key tests
ConfigureTestExecutable(aggregate_by_key_tests "${CMAKE_CURRENT_SOURCE_DIR}/aggregate_by_key_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")

#include final superTest that links everyone

file(GLOB_RECURSE sources
    ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc)

add_executable(allTests "${sources}")

set_target_properties(allTests PROPERTIES
	CUDA_ARCHITECTURES ${GPU_ARCHS}
    RUNTIME_OUTPUT_DIRECTORY "${GALLATIN_TESTS_BINARY_DIR}"
)

target_link_libraries(allTests PRIVATE static_test_lib)
target_link_libraries(allTests PRIVATE gtest_main)


include(GoogleTest)
gtest_discover_tests(flow_chain_tests)
gtest_discover_tests(multi_queue_tests)
gtest_discover_tests(task_executor_tests)
gtest_discover_tests(smem_allocator_tests)
gtest_discover_tests(task_queue_tests)
gtest_discover_tests(holder_queue_tests)
gtest_discover_tests(for_each_tests)
gtest_discover_tests(metadata_injection_tests)
gtest_discover_tests(block_tile_tests)
gtest_discover_tests(aggregate_tests)
gtest_discover_tests(subflow_tests)
gtest_discover_tests(while_loop_tests)
gtest_discover_tests(reducer_tests)
gtest_discover_tests(close_tests)
gtest_discover_tests(local_vector_tests)
gtest_discover_tests(recurse_tests)
gtest_discover_tests(carry_readd_tests)
gtest_discover_tests(aggregate_by_key_tests)

# Add ctx_allocate tests
ConfigureTestExecutable(ctx_allocate_tests "${CMAKE_CURRENT_SOURCE_DIR}/ctx_allocate_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")
gtest_discover_tests(ctx_allocate_tests)

# Add device flow construction tests
ConfigureTestExecutable(device_flow_tests "${CMAKE_CURRENT_SOURCE_DIR}/device_flow_tests.cpp" "${CMAKE_CURRENT_BINARY_DIR}")
gtest_discover_tests(device_flow_tests)