cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Adding andes debug tests")

include(../cmake/ConfigureExecutable.cmake)

ConfigureExecutableAndes(nested_subflow_debug nested_subflow_debug.cu "${CMAKE_CURRENT_BINARY_DIR}")
