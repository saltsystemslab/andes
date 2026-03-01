cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Adding andes demos")

include(../cmake/ConfigureExecutable.cmake)

# Find all demo source files
file(GLOB demo_sources ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu)

# Create executable for each demo
foreach(demo_file ${demo_sources})
    get_filename_component(demo_name ${demo_file} NAME_WE)
    
    ConfigureExecutableAndes(${demo_name} ${demo_file} "${CMAKE_CURRENT_BINARY_DIR}")
    
    message(STATUS "Added demo: ${demo_name}")
endforeach()
