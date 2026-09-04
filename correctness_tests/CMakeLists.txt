cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Adding correctness checks")

set(WRAPPER_DIR ${CMAKE_CURRENT_SOURCE_DIR}/static_test_lib)
set(GALLATIN_SRC ${WRAPPER_DIR}/gallatin_allocator_inst.cu)

# ── Monolithic static_test_lib (kept for allTests only) ──────────────
file(GLOB_RECURSE static_sources ${WRAPPER_DIR}/*.cu)

add_library(static_test_lib STATIC "${static_sources}")

target_compile_options(static_test_lib PRIVATE 
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Release>>:-Xcompiler=-fno-var-tracking-assignments>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:Release>>:-fno-var-tracking-assignments>
)

target_precompile_headers(static_test_lib PRIVATE
    <cuda_runtime.h>
    <stdio.h>
    <vector>
    <andes/utils/andes_assert.cuh>
    <andes/core/flow.cuh>
)

target_include_directories(static_test_lib PUBLIC
    "$<BUILD_INTERFACE:${WRAPPER_DIR}>"
    $<INSTALL_INTERFACE:include>)

target_link_libraries(static_test_lib PRIVATE andes)
target_link_libraries(static_test_lib PRIVATE cudadevrt cudart)

# ── Google Test ──────────────────────────────────────────────────────
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# ── GPU architecture detection ───────────────────────────────────────
if(DEFINED CACHE{GTEST_GPU_ARCHS} AND NOT "$CACHE{GTEST_GPU_ARCHS}" STREQUAL "")
  set(GTEST_GPU_ARCHS "$CACHE{GTEST_GPU_ARCHS}")
elseif(NOT DEFINED GTEST_GPU_ARCHS OR GTEST_GPU_ARCHS STREQUAL "")
  set(GTEST_GPU_ARCHS "")
  evaluate_gpu_archs(GTEST_GPU_ARCHS)
endif()

set_target_properties(static_test_lib PROPERTIES 
    CUDA_ARCHITECTURES ${GTEST_GPU_ARCHS}
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS OFF
    UNITY_BUILD OFF
)

enable_testing()

include(../cmake/ConfigureTestExecutable.cmake)
# SplitCompileWrapper is included transitively by ConfigureTestExecutable —
# auto-splitting is driven by the `// ANDES_SPLIT_OK` marker in each .cu.

# ── Per-test executables ─────────────────────────────────────────────
# Each test gets only the .cu wrappers it needs + gallatin where required.

ConfigureTestExecutable(flow_chain_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/flow_chain_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/andes_flow_wrapper_1.cu
    ${WRAPPER_DIR}/andes_flow_wrapper_2.cu
    ${GALLATIN_SRC})

# multi_queue_tests re-enabled — MultiQueue is the executor's per-step queue and
# its API has stabilized (the wrapper's #if 0 is removed).
ConfigureTestExecutable(multi_queue_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/multi_queue_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/multi_queue_wrapper.cu)

ConfigureTestExecutable(task_executor_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/task_executor_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/task_executor_wrapper_1.cu
    ${WRAPPER_DIR}/task_executor_wrapper_2.cu
    ${WRAPPER_DIR}/task_executor_wrapper_3.cu
    ${WRAPPER_DIR}/task_executor_wrapper_4.cu
    ${GALLATIN_SRC})
target_compile_options(task_executor_tests PRIVATE "-fno-lto")

ConfigureTestExecutable(smem_allocator_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/smem_allocator_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/smem_allocator_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(task_queue_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/task_queue_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/task_queue_wrapper.cu)

ConfigureTestExecutable(holder_queue_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/holder_queue_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/holder_queue_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(for_each_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/for_each_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/for_each_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(metadata_injection_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/metadata_injection_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/metadata_builder_wrapper.cu)

ConfigureTestExecutable(block_tile_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/block_tile_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/block_tile_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(concurrent_vector_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/concurrent_vector_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/concurrent_vector_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(aggregate_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/aggregate_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/aggregate_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(monad_flow_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/monad_flow_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/monad_flow_wrapper.cu
    ${WRAPPER_DIR}/monad_flow_wave_frontier_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(subflow_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/subflow_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/subflow_wrapper.cu
    ${GALLATIN_SRC})

# JIT autotune regression suite. Unit tests always run; the AutotuneE2E.*
# case gates on the ANDES_AUTOTUNE_E2E=1 env var at runtime (spawns nvcc).
# andes_register_autotune() is required so .submit_autotune() can find the
# user source path for the JIT'd variant.
ConfigureTestExecutable(autotune_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/autotune_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/autotune_wrapper.cu
    ${GALLATIN_SRC})
# Register the wrapper culib (not the exe) as the autotune user source: the
# flow definition + functors live there, the .cpp is just gtest dispatch.
# andes_register_autotune picks the target's first .cu source — putting it
# on the exe (which has no .cu) would no-op.
andes_register_autotune(autotune_tests_culib)
# ANDES_AUTOTUNE reaches the wrapper culib via the andes INTERFACE target,
# but the host-side .cpp links the wrapper culib PRIVATEly and doesn't
# inherit it. Re-apply the define on the exe so the gtest's #ifdef gate
# sees it.
if(ANDES_AUTOTUNE)
    target_compile_definitions(autotune_tests PRIVATE ANDES_AUTOTUNE)
endif()

ConfigureTestExecutable(while_loop_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/while_loop_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/while_loop_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(wave_in_while_loop_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/wave_in_while_loop_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/wave_in_while_loop_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(reducer_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/reducer_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/reducer_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(lambda_reducer_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/lambda_reducer_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/lambda_reducer_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(deterministic_reduce_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_reduce_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/deterministic_reduce_wrapper.cu
    ${GALLATIN_SRC})

# Recurse->reduce coarsening lever (.saturate<W>(), "Lever B"): result must be
# invariant to the coarsening width.
ConfigureTestExecutable(saturate_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/saturate_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/saturate_wrapper.cu
    ${GALLATIN_SRC})

# Runtime equivalence of automatic fusion (long fused chain vs. a fusion-broken
# variant, both against a closed form).
ConfigureTestExecutable(fusion_runtime_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/fusion_runtime_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/fusion_runtime_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(deterministic_aggregate_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_aggregate_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/deterministic_aggregate_wrapper.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/leak_guard.cu
    ${GALLATIN_SRC})
# Host-side (gtest listener) half of the leak guard. Lives on the exe, not
# the _culib, so it picks up gtest include paths via gtest_main's INTERFACE.
target_sources(deterministic_aggregate_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/leak_guard_host.cpp)

# Stability + perf live in their own binaries because Andes typed kernels
# resolve via per-TU anonymous-namespace symbols; linking multiple test TUs
# against the same Executor<...> instantiation produces wrong runtime
# dispatch for integer reducer pipelines (verified 2026-05-16).
ConfigureTestExecutable(deterministic_reduce_stability_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_reduce_stability_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/det_reduce_stability_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(deterministic_reduce_perf_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_reduce_perf_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/det_reduce_perf_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(deterministic_aggregate_perf_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_aggregate_perf_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/det_agg_perf_wrapper.cu
    ${CMAKE_CURRENT_SOURCE_DIR}/leak_guard.cu
    ${GALLATIN_SRC})
target_sources(deterministic_aggregate_perf_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/leak_guard_host.cpp)

# Standalone unit tests for the new Phase 3 data structures (AggOp,
# AggNode, AggSlot, AggChain). Tests them in isolation without the full
# deterministic_aggregate executor pipeline.
ConfigureTestExecutable(agg_phase3_unit_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/agg_phase3_unit_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/agg_phase3_unit_wrapper.cu
    ${GALLATIN_SRC})

# Standalone unit tests for AggTreeNode<E, D> — the depth-D lock-free tree
# primitive for deterministic_aggregate (static-fanout, no recurse). Each
# test exercises offset math / allocation / concurrent writes in isolation.
ConfigureTestExecutable(agg_tree_node_unit_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/agg_tree_node_unit_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/agg_tree_node_unit_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(close_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/close_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/close_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(typed_kernel_chain_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/typed_kernel_chain_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/typed_kernel_chain_wrapper.cu
    ${GALLATIN_SRC})

# Native .load() operator + load_object / load_buffer helpers, plus the
# block>1 inline first-group fast path the close fusion relies on.
ConfigureTestExecutable(load_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/load_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/load_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(local_vector_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/local_vector_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/local_vector_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(recurse_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/recurse_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/recurse_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(carry_readd_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/carry_readd_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/carry_readd_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(aggregate_by_key_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/aggregate_by_key_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/aggregate_by_key_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(composition_matrix_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/composition_matrix_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/composition_matrix_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(ctx_allocate_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/ctx_allocate_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/ctx_allocate_wrapper.cu
    ${GALLATIN_SRC})

# Data plane: device_buffer<T> host<->device transfer + flow(...).run().
ConfigureTestExecutable(device_buffer_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/device_buffer_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/device_buffer_wrapper.cu
    ${GALLATIN_SRC})

# CUB-backed prefix-scan primitives (andes::inclusive_scan / exclusive_scan).
ConfigureTestExecutable(scan_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/scan_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/scan_wrapper.cu
    ${GALLATIN_SRC})

# CUB-backed sort + histogram primitives.
ConfigureTestExecutable(sort_histogram_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/sort_histogram_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/sort_histogram_wrapper.cu
    ${GALLATIN_SRC})

# CUB-backed per-segment reduction primitives.
ConfigureTestExecutable(segmented_reduce_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/segmented_reduce_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/segmented_reduce_wrapper.cu
    ${GALLATIN_SRC})

# Whole-array top-K / bottom-K primitives.
ConfigureTestExecutable(top_k_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/top_k_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/top_k_wrapper.cu
    ${GALLATIN_SRC})

# Edge-parallel CSR neighbor iteration (for_each_csr_neighbor).
ConfigureTestExecutable(csr_neighbor_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/csr_neighbor_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/csr_neighbor_wrapper.cu
    ${GALLATIN_SRC})

# Anti-diagonal wavefront traversal (for_each_antidiagonal).
ConfigureTestExecutable(stencil_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/stencil_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/stencil_wrapper.cu
    ${GALLATIN_SRC})

# Device-resident staged pipeline (while_loop-of-subflows sugar).
ConfigureTestExecutable(pipeline_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/pipeline_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/pipeline_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(with_timer_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/with_timer_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/with_timer_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(device_flow_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/device_flow_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/device_flow_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(frontier_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/frontier_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/frontier_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(dynamic_hash_table_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/dynamic_hash_table_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/dynamic_hash_table_wrapper.cu
    ${GALLATIN_SRC})

# Standalone benchmark binary lives in benchmarks/ (separate add_subdirectory
# in the top-level CMakeLists.txt). It reuses dynamic_hash_table_tests_culib.

# Regression test for "Duplicate entry kernels named ..." compute-sanitizer
# warnings. Two .cu wrappers each instantiate the same gpu_singleton<T> kernel,
# forcing the multi-TU registration path that exposed the bug.
ConfigureTestExecutable(singleton_multi_tu_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/singleton_multi_tu_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/singleton_multi_tu_wrapper_a.cu
    ${WRAPPER_DIR}/singleton_multi_tu_wrapper_b.cu)

# Memory-safety smoke tests. Most assertions are gated on ANDES_POISON /
# ANDES_TRACK_ALLOCS at runtime via GTEST_SKIP, so this binary is safe to
# build and run in every configuration.
ConfigureTestExecutable(memory_safety_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/memory_safety_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/memory_safety_wrapper.cu
    ${GALLATIN_SRC})

# Expect-abort tests: verify the poison / leak-tracker device traps actually fire
# on corruption. The binary re-execs itself as a subprocess per trap (real work
# only under -DANDES_POISON / -DANDES_TRACK_ALLOCS, e.g. the dev-sanitizer preset).
ConfigureTestExecutable(memory_safety_trap_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/memory_safety_trap_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/memory_safety_trap_wrapper.cu
    ${GALLATIN_SRC})

# Expect-abort tests for the ANDES_DEBUG safety checks (config validation, pool
# ring-overflow, terminal-frontier future, etc.). Same re-exec pattern as
# memory_safety_trap_tests; real work only under -DANDES_DEBUG (checks skip
# otherwise via GTEST_SKIP).
ConfigureTestExecutable(andes_debug_trap_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/andes_debug_trap_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/andes_debug_trap_wrapper.cu
    ${GALLATIN_SRC})

ConfigureTestExecutable(inline_optimization_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/inline_optimization_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/inline_optimization_wrapper.cu
    ${GALLATIN_SRC})

# Compile-time regression for the TraceFlowTypes::NextContext private-
# access bug (commit 0d79d21). The wrapper TU's namespace-scope
# references to CudaTuple specialisations AFTER flow instantiations are
# the actual test — if the access quirk recurs this stops compiling.
# The runtime stub just lets it slot into the standard suite.
ConfigureTestExecutable(traceflow_access_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/traceflow_access_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/traceflow_access_wrapper.cu
    ${GALLATIN_SRC})

# Compile-time + runtime coverage for the lambda-diagnostics traits
# (lambda_diagnostics.cuh) that back the call-site host-lambda error
# and the deferred signature error wired into each Flow op. The wrapper
# fires file-scope static_asserts on the SFINAE / NVCC-builtin probes;
# the runtime portion just executes a full lambda-driven flow to guard
# against the diagnostics regressing the happy path.
ConfigureTestExecutable(lambda_diagnostics_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/lambda_diagnostics_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/lambda_diagnostics_wrapper.cu
    ${GALLATIN_SRC})

# Broad lambda-coverage suite — 33 tests mirroring per-operator cases
# but driven by lambdas instead of struct functors. Catches regressions
# in lambda capture / call paths and false-positive diagnostics.
ConfigureTestExecutable(lambda_coverage_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/lambda_coverage_tests.cpp"
    "${CMAKE_CURRENT_BINARY_DIR}"
    ${WRAPPER_DIR}/lambda_coverage_wrapper.cu
    ${GALLATIN_SRC})

# ── allTests (monolithic, links full static_test_lib) ────────────────
# EXCLUDE_FROM_ALL: each per-suite wrapper TU defines its own test_* helpers
# at file scope (some shared names like test_min_reducer_int are defined in
# multiple wrappers — fine for per-binary linking, ODR-violating only here),
# and linking everything into one binary trips host-side multiple-definition
# and device-side nvlink prototype-mismatch errors. The umbrella `all_tests`
# custom target below (which depends on every per-suite binary) is the
# normal entry point. allTests is kept for ad-hoc monolithic profiling but
# off the default build.
file(GLOB_RECURSE sources ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc)

add_executable(allTests EXCLUDE_FROM_ALL "${sources}")

set_target_properties(allTests PROPERTIES
    CUDA_ARCHITECTURES ${GPU_ARCHS}
    RUNTIME_OUTPUT_DIRECTORY "${GALLATIN_TESTS_BINARY_DIR}"
)

target_link_libraries(allTests PRIVATE static_test_lib)
target_link_libraries(allTests PRIVATE gtest_main)

# ── Test discovery ───────────────────────────────────────────────────
include(GoogleTest)

# Discover tests at ctest time (PRE_TEST), not as a POST_BUILD step. The
# default POST_BUILD mode runs each freshly-built binary with
# --gtest_list_tests and parses the output as JSON; on cmake 4.4.0 that parse
# fails ("Syntax error: value, object or array expected") and returns nonzero,
# which aborts the `all_tests` build for the affected suites (and, without
# --keep-going, drops later suites entirely). We drive the binaries directly
# from run_tests.sh (not ctest), so deferring discovery to test time costs us
# nothing and lets `all_tests` build with a clean exit — which the nightly
# cluster compile gate depends on.
set(CMAKE_GTEST_DISCOVER_TESTS_DISCOVERY_MODE PRE_TEST)

# Umbrella target so `make -j all_tests` builds everything in parallel
add_custom_target(all_tests)

gtest_discover_tests(flow_chain_tests)
gtest_discover_tests(multi_queue_tests)
gtest_discover_tests(task_executor_tests)
gtest_discover_tests(smem_allocator_tests)
gtest_discover_tests(task_queue_tests)
gtest_discover_tests(holder_queue_tests)
gtest_discover_tests(for_each_tests)
gtest_discover_tests(metadata_injection_tests)
gtest_discover_tests(block_tile_tests)
gtest_discover_tests(concurrent_vector_tests)
gtest_discover_tests(aggregate_tests)
gtest_discover_tests(monad_flow_tests)
gtest_discover_tests(subflow_tests)
gtest_discover_tests(autotune_tests)
gtest_discover_tests(while_loop_tests)
gtest_discover_tests(wave_in_while_loop_tests)
gtest_discover_tests(reducer_tests)
gtest_discover_tests(lambda_reducer_tests)
gtest_discover_tests(deterministic_reduce_tests)
gtest_discover_tests(saturate_tests)
gtest_discover_tests(fusion_runtime_tests)
gtest_discover_tests(deterministic_reduce_stability_tests)
gtest_discover_tests(deterministic_reduce_perf_tests)
gtest_discover_tests(deterministic_aggregate_tests)
gtest_discover_tests(deterministic_aggregate_perf_tests)
gtest_discover_tests(agg_phase3_unit_tests)
gtest_discover_tests(agg_tree_node_unit_tests)
gtest_discover_tests(close_tests)
gtest_discover_tests(load_tests)
gtest_discover_tests(local_vector_tests)
gtest_discover_tests(recurse_tests)
gtest_discover_tests(carry_readd_tests)
gtest_discover_tests(aggregate_by_key_tests)
gtest_discover_tests(composition_matrix_tests)
gtest_discover_tests(ctx_allocate_tests)
gtest_discover_tests(device_buffer_tests)
gtest_discover_tests(scan_tests)
gtest_discover_tests(sort_histogram_tests)
gtest_discover_tests(segmented_reduce_tests)
gtest_discover_tests(top_k_tests)
gtest_discover_tests(csr_neighbor_tests)
gtest_discover_tests(stencil_tests)
gtest_discover_tests(pipeline_tests)
gtest_discover_tests(with_timer_tests)
gtest_discover_tests(device_flow_tests)
gtest_discover_tests(frontier_tests)
gtest_discover_tests(dynamic_hash_table_tests)
gtest_discover_tests(singleton_multi_tu_tests)
gtest_discover_tests(memory_safety_tests)
gtest_discover_tests(memory_safety_trap_tests)
gtest_discover_tests(andes_debug_trap_tests)
gtest_discover_tests(typed_kernel_chain_tests)
gtest_discover_tests(inline_optimization_tests)
gtest_discover_tests(traceflow_access_tests)
gtest_discover_tests(lambda_diagnostics_tests)
gtest_discover_tests(lambda_coverage_tests)

add_dependencies(all_tests
    flow_chain_tests
    multi_queue_tests
    task_executor_tests
    smem_allocator_tests
    task_queue_tests
    holder_queue_tests
    for_each_tests
    metadata_injection_tests
    block_tile_tests
    concurrent_vector_tests
    aggregate_tests
    monad_flow_tests
    subflow_tests
    autotune_tests
    while_loop_tests
    wave_in_while_loop_tests
    reducer_tests
    lambda_reducer_tests
    deterministic_reduce_tests
    saturate_tests
    fusion_runtime_tests
    deterministic_reduce_stability_tests
    deterministic_reduce_perf_tests
    deterministic_aggregate_tests
    deterministic_aggregate_perf_tests
    agg_phase3_unit_tests
    agg_tree_node_unit_tests
    typed_kernel_chain_tests
    close_tests
    load_tests
    local_vector_tests
    recurse_tests
    carry_readd_tests
    aggregate_by_key_tests
    composition_matrix_tests
    ctx_allocate_tests
    device_buffer_tests
    scan_tests
    sort_histogram_tests
    segmented_reduce_tests
    top_k_tests
    csr_neighbor_tests
    stencil_tests
    pipeline_tests
    with_timer_tests
    device_flow_tests
    frontier_tests
    dynamic_hash_table_tests
    singleton_multi_tu_tests
    memory_safety_tests
    memory_safety_trap_tests
    andes_debug_trap_tests
    inline_optimization_tests
    traceflow_access_tests
    lambda_diagnostics_tests
    lambda_coverage_tests
)

# Negative-compile tests: each MUST FAIL to compile (a static_assert fires on an
# invalid flow, e.g. close()/readd() on an empty flow). Gated so normal builds
# succeed; the validation job builds each target and asserts the build fails with
# the expected message. Mirrors examples/ ANDES_BUILD_TUNE_FUSION_NEGATIVE.
option(ANDES_BUILD_NEGATIVE_COMPILE
       "Build the negative static_assert tests (each MUST FAIL to compile)" OFF)
if(ANDES_BUILD_NEGATIVE_COMPILE)
    ConfigureExecutableAndes(close_empty_fail
        "${CMAKE_CURRENT_SOURCE_DIR}/negative_compile/close_empty_fail.cu"
        "${CMAKE_CURRENT_BINARY_DIR}")
    ConfigureExecutableAndes(readd_empty_fail
        "${CMAKE_CURRENT_SOURCE_DIR}/negative_compile/readd_empty_fail.cu"
        "${CMAKE_CURRENT_BINARY_DIR}")
endif()