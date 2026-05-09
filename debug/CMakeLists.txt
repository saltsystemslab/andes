cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Adding andes debug tests")

include(../cmake/ConfigureExecutable.cmake)

ConfigureExecutableAndes(nested_subflow_debug nested_subflow_debug.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(while_loop_fusion_test while_loop_fusion_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(once_reducer_test once_reducer_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(minmax_reducer_test minmax_reducer_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(close_test close_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(local_vector_test local_vector_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(memory_safety_demo memory_safety_demo.cu "${CMAKE_CURRENT_BINARY_DIR}")

