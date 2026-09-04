cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Building Andes examples")

# Basic examples
ConfigureExecutableAndes(simple_transform_chain "${CMAKE_CURRENT_SOURCE_DIR}/simple_transform_chain.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(filter_example "${CMAKE_CURRENT_SOURCE_DIR}/filter_example.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(multi_value_operations "${CMAKE_CURRENT_SOURCE_DIR}/multi_value_operations.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(for_each_parallel "${CMAKE_CURRENT_SOURCE_DIR}/for_each_parallel.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(reduce_sum "${CMAKE_CURRENT_SOURCE_DIR}/reduce_sum.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(lambda_pipeline "${CMAKE_CURRENT_SOURCE_DIR}/lambda_pipeline.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(lambda_custom_reducer "${CMAKE_CURRENT_SOURCE_DIR}/lambda_custom_reducer.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(aggregate_collect "${CMAKE_CURRENT_SOURCE_DIR}/aggregate_collect.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(print_flow_structure "${CMAKE_CURRENT_SOURCE_DIR}/print_flow_structure.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Advanced examples
ConfigureExecutableAndes(subflow_basic "${CMAKE_CURRENT_SOURCE_DIR}/subflow_basic.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(while_loop_basic "${CMAKE_CURRENT_SOURCE_DIR}/while_loop_basic.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(assertions_example "${CMAKE_CURRENT_SOURCE_DIR}/assertions_example.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(print_flow_with_subflow "${CMAKE_CURRENT_SOURCE_DIR}/print_flow_with_subflow.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Autotuning examples
ConfigureExecutableAndes(autotune_example "${CMAKE_CURRENT_SOURCE_DIR}/autotune_example.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_demo "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_demo.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_multiarg "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_multiarg.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_multitune "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_multitune.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_noresult "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_noresult.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_subflow "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_subflow.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_while "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_while.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_subflow_rich "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_subflow_rich.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_tune_fusion "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_tune_fusion.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_tune_fusion_chain "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_tune_fusion_chain.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_tune_fusion_no_lead "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_tune_fusion_no_lead.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_linear "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_linear.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_linear_nested "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_linear_nested.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(submit_autotune_fanout_reduce "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_fanout_reduce.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Compile-time-failure test for .block_range<>() + .tune_fusion() on the same
# op. Gated so normal builds succeed; build this target manually to verify the
# static_assert fires with the expected message.
option(ANDES_BUILD_TUNE_FUSION_NEGATIVE
       "Build the .block_range+.tune_fusion conflict test (must FAIL to compile)" OFF)
if(ANDES_BUILD_TUNE_FUSION_NEGATIVE)
    ConfigureExecutableAndes(submit_autotune_tune_fusion_both "${CMAKE_CURRENT_SOURCE_DIR}/submit_autotune_tune_fusion_both.cu" "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# Showcase examples — non-trivial workloads that demonstrate Andes' power.
ConfigureExecutableAndes(adaptive_mandelbrot "${CMAKE_CURRENT_SOURCE_DIR}/adaptive_mandelbrot.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(sdf_ray_marcher "${CMAKE_CURRENT_SOURCE_DIR}/sdf_ray_marcher.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(deterministic_billion_histogram "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_billion_histogram.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(adaptive_mesh_refinement "${CMAKE_CURRENT_SOURCE_DIR}/adaptive_mesh_refinement.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(mandelbrot_zoom_wave "${CMAKE_CURRENT_SOURCE_DIR}/mandelbrot_zoom_wave.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(game_of_life "${CMAKE_CURRENT_SOURCE_DIR}/game_of_life.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(marching_cubes "${CMAKE_CURRENT_SOURCE_DIR}/marching_cubes.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Operator-coverage examples — one focused runnable use case per operator that
# previously had no example (see docs/api/operators.md).
ConfigureExecutableAndes(saturate_recurse "${CMAKE_CURRENT_SOURCE_DIR}/saturate_recurse.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(carry_readd "${CMAKE_CURRENT_SOURCE_DIR}/carry_readd.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(deterministic_aggregate "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_aggregate.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(frontier_expand "${CMAKE_CURRENT_SOURCE_DIR}/frontier_expand.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(smem_zero_close "${CMAKE_CURRENT_SOURCE_DIR}/smem_zero_close.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(monadic_maybe "${CMAKE_CURRENT_SOURCE_DIR}/monadic_maybe.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(load_object "${CMAKE_CURRENT_SOURCE_DIR}/load_object.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(aggregate_by_key "${CMAKE_CURRENT_SOURCE_DIR}/aggregate_by_key.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(device_subflow "${CMAKE_CURRENT_SOURCE_DIR}/device_subflow.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Data plane — device_buffer<T> (host<->device transfer) + flow(...).run().
ConfigureExecutableAndes(data_plane_run "${CMAKE_CURRENT_SOURCE_DIR}/data_plane_run.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# CUB-backed prefix-scan primitives over device_buffer<T>.
ConfigureExecutableAndes(scan_prefix "${CMAKE_CURRENT_SOURCE_DIR}/scan_prefix.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# CUB-backed sort + histogram primitives over device_buffer<T>.
ConfigureExecutableAndes(sort_histogram "${CMAKE_CURRENT_SOURCE_DIR}/sort_histogram.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# CUB-backed per-segment reduction over device_buffer<T>.
ConfigureExecutableAndes(segmented_reduce_demo "${CMAKE_CURRENT_SOURCE_DIR}/segmented_reduce_demo.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Whole-array top-K / bottom-K over device_buffer<T>.
ConfigureExecutableAndes(top_k_demo "${CMAKE_CURRENT_SOURCE_DIR}/top_k_demo.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Edge-parallel CSR neighbor iteration (for_each_csr_neighbor).
ConfigureExecutableAndes(csr_neighbor_demo "${CMAKE_CURRENT_SOURCE_DIR}/csr_neighbor_demo.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Anti-diagonal wavefront DP (for_each_antidiagonal): longest-common-subsequence.
ConfigureExecutableAndes(stencil_antidiagonal_demo "${CMAKE_CURRENT_SOURCE_DIR}/stencil_antidiagonal_demo.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Device-resident staged pipeline (pipeline().stage().until().run()).
ConfigureExecutableAndes(pipeline_iterate "${CMAKE_CURRENT_SOURCE_DIR}/pipeline_iterate.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# ANDES_PHASE_PROFILE demo (named on-device clock64 phase timers).
ConfigureExecutableAndes(phase_profile_demo "${CMAKE_CURRENT_SOURCE_DIR}/phase_profile_demo.cu" "${CMAKE_CURRENT_BINARY_DIR}")
