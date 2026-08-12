cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Adding andes benchmarks")

# Benchmarks reuse test wrapper libraries from correctness_tests/, so this
# directory must be added AFTER add_subdirectory(correctness_tests).

# GTEST_GPU_ARCHS is set as a plain (non-cache) variable inside
# correctness_tests/, so it does NOT propagate into this sibling scope. Fall
# back to the global autodetected GPU_ARCHS so benchmark targets that key off
# it still get a valid CUDA_ARCHITECTURES value.
if(NOT DEFINED GTEST_GPU_ARCHS OR GTEST_GPU_ARCHS STREQUAL "")
    set(GTEST_GPU_ARCHS ${GPU_ARCHS})
endif()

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

# ── h2d_transfer_benchmark ───────────────────────────────────────────
# Standalone testbed: device-thread-driven (zero-copy mapped) host->device
# transfer vs cudaMemcpyAsync. Self-contained — links only `andes`, no test
# culibs — so it builds fast even though this dir is gated behind
# ANDES_BENCHMARKS. Uses the autodetected GPU_ARCHS via ConfigureExecutableAndes.
ConfigureExecutableAndes(h2d_transfer_benchmark
    "${CMAKE_CURRENT_SOURCE_DIR}/h2d_transfer_benchmark.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── repeated_submit_repro ────────────────────────────────────────────
# Minimal repro for repeated submit()+launch_tasks() re-execution behavior
# (finalize-once-reuse vs re-finalize-each-iteration). Self-contained.
ConfigureExecutableAndes(repeated_submit_repro
    "${CMAKE_CURRENT_SOURCE_DIR}/repeated_submit_repro.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── cross_flow_future_repro ──────────────────────────────────────────
# Proves cross-flow future dependency (the basis for load_object/load_buffer):
# a load flow's result future gates a separate downstream flow, one launch.
ConfigureExecutableAndes(cross_flow_future_repro
    "${CMAKE_CURRENT_SOURCE_DIR}/cross_flow_future_repro.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── load_object_demo ─────────────────────────────────────────────────
# Exercises andes::load_object / load_buffer (include/andes/operations/load.cuh).
ConfigureExecutableAndes(load_object_demo
    "${CMAKE_CURRENT_SOURCE_DIR}/load_object_demo.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── load_op_proto ────────────────────────────────────────────────────
# Prototype of the mid-flow .load(fn) desugaring (device_subflow -> future).
ConfigureExecutableAndes(load_op_proto
    "${CMAKE_CURRENT_SOURCE_DIR}/load_op_proto.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── load_op_demo ─────────────────────────────────────────────────────
# Exercises the mid-flow .load(fn) operator (flow.cuh + operations/load.cuh).
ConfigureExecutableAndes(load_op_demo
    "${CMAKE_CURRENT_SOURCE_DIR}/load_op_demo.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── load_tuning ──────────────────────────────────────────────────────
# Sweep work-per-thread to pick .load()'s auto-scale chunk (drops BLK).
ConfigureExecutableAndes(load_tuning
    "${CMAKE_CURRENT_SOURCE_DIR}/load_tuning.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── load_scaling ─────────────────────────────────────────────────────
# Strong/weak scaling of the device-thread load vs cudaMemcpyAsync.
ConfigureExecutableAndes(load_scaling
    "${CMAKE_CURRENT_SOURCE_DIR}/load_scaling.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── load_latency_lab ─────────────────────────────────────────────────
# Isolate per-call latency contributors for the device-thread load at small sizes.
ConfigureExecutableAndes(load_latency_lab
    "${CMAKE_CURRENT_SOURCE_DIR}/load_latency_lab.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── spawn_throughput_bench ───────────────────────────────────────────
# Enqueue-bound microbenchmark: single-thread tasks that just forward + spawn,
# so wall time is dominated by the createNextTask -> submit -> add_task path.
# Used to measure register-outlining wins on the executor hot path.
ConfigureExecutableAndes(spawn_throughput_bench
    "${CMAKE_CURRENT_SOURCE_DIR}/spawn_throughput_bench.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── smem_zero_boot ───────────────────────────────────────────────────
# Regression: executor boots + runs a non-allocating flow with smem_bytes(0).
ConfigureExecutableAndes(smem_zero_boot
    "${CMAKE_CURRENT_SOURCE_DIR}/smem_zero_boot.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── ci_bench ─────────────────────────────────────────────────────────
# Nightly CI benchmark driver: emits per_op / scaling / spawn CSVs for the
# README result figures (see scripts/ci/run_benchmarks.sh + neu-ci.yml).
ConfigureExecutableAndes(ci_bench
    "${CMAKE_CURRENT_SOURCE_DIR}/ci_bench.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── reduce_verify ────────────────────────────────────────────────────
# Verify typed_reduce_kernel fast path engages (large-N reduce) + is correct.
ConfigureExecutableAndes(reduce_verify
    "${CMAKE_CURRENT_SOURCE_DIR}/reduce_verify.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── inline_filter_test ───────────────────────────────────────────────
# Verify the generalized inline Group-0 path cancels filters / defers correctly.
ConfigureExecutableAndes(inline_filter_test
    "${CMAKE_CURRENT_SOURCE_DIR}/inline_filter_test.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── block_inline_test ────────────────────────────────────────────────
# Verify the inline Group-0 optimization for block_size > 1 (metadata inherits
# the group block; for_each spawn + metadata run once at block_id 0).
ConfigureExecutableAndes(block_inline_test
    "${CMAKE_CURRENT_SOURCE_DIR}/block_inline_test.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── ws_pipeline_baseline ─────────────────────────────────────────────
# Phase-0 baseline for the WS-fused-pipeline (branch feat/ws-fused-pipeline):
# times the stock bulk-sync executor on for_each(F)->for_each(F)->for_each(F)
# ->transform(1)->reduce(sum) over a runtime fan-out sweep. Build with
# -DPTXAS_VERBOSE=ON to capture FlowTask/reduce register usage (the number the
# monomorphised WS kernel must drop below 128).
ConfigureExecutableAndes(ws_pipeline_baseline
    "${CMAKE_CURRENT_SOURCE_DIR}/ws_pipeline_baseline.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── ws_classify_test ─────────────────────────────────────────────────
# G1 compile-only verification of the WS-fusion annotation + classifier.
ConfigureExecutableAndes(ws_classify_test
    "${CMAKE_CURRENT_SOURCE_DIR}/ws_classify_test.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── ws_pipeline_gen_test ─────────────────────────────────────────────
# G2 (Stage B) standalone verification of the generic WS pipeline kernel codegen.
ConfigureExecutableAndes(ws_pipeline_gen_test
    "${CMAKE_CURRENT_SOURCE_DIR}/ws_pipeline_gen_test.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")

# ── ws_g4_taskspan ───────────────────────────────────────────────────
# G4: A/B (ANDES_NO_WS kill-switch) of the task_span_scalability shape.
ConfigureExecutableAndes(ws_g4_taskspan
    "${CMAKE_CURRENT_SOURCE_DIR}/ws_g4_taskspan.cu"
    "${CMAKE_CURRENT_BINARY_DIR}")
