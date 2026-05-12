cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Adding andes benchmarks")

# Benchmarks reuse test wrapper libraries from correctness_tests/, so this
# directory must be added AFTER add_subdirectory(correctness_tests).

# ── dynamic_hash_table_benchmark ─────────────────────────────────────
# Standalone insert benchmark (no GTest). Reuses the dynamic_hash_table_tests
# culib so it tracks the same code path that the test suite validates.
add_executable(dynamic_hash_table_benchmark
    "${CMAKE_CURRENT_SOURCE_DIR}/dynamic_hash_table_benchmark.cpp")

set_target_properties(dynamic_hash_table_benchmark PROPERTIES
    CUDA_ARCHITECTURES ${GTEST_GPU_ARCHS}
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    LINKER_LANGUAGE CUDA
)

target_include_directories(dynamic_hash_table_benchmark PRIVATE
    "${CMAKE_SOURCE_DIR}/correctness_tests")

target_link_libraries(dynamic_hash_table_benchmark PRIVATE
    dynamic_hash_table_tests_culib
    cudadevrt)
