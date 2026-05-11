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
