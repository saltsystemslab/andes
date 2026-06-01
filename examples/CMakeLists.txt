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

# Autotuning example
ConfigureExecutableAndes(autotune_example "${CMAKE_CURRENT_SOURCE_DIR}/autotune_example.cu" "${CMAKE_CURRENT_BINARY_DIR}")

# Showcase examples — non-trivial workloads that demonstrate Andes' power.
ConfigureExecutableAndes(adaptive_mandelbrot "${CMAKE_CURRENT_SOURCE_DIR}/adaptive_mandelbrot.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(sdf_ray_marcher "${CMAKE_CURRENT_SOURCE_DIR}/sdf_ray_marcher.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(deterministic_billion_histogram "${CMAKE_CURRENT_SOURCE_DIR}/deterministic_billion_histogram.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(adaptive_mesh_refinement "${CMAKE_CURRENT_SOURCE_DIR}/adaptive_mesh_refinement.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(mandelbrot_zoom_wave "${CMAKE_CURRENT_SOURCE_DIR}/mandelbrot_zoom_wave.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(game_of_life "${CMAKE_CURRENT_SOURCE_DIR}/game_of_life.cu" "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(marching_cubes "${CMAKE_CURRENT_SOURCE_DIR}/marching_cubes.cu" "${CMAKE_CURRENT_BINARY_DIR}")
