cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

message("Adding andes debug tests")

include(../cmake/ConfigureExecutable.cmake)

ConfigureExecutableAndes(nested_subflow_debug nested_subflow_debug.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(while_loop_fusion_test while_loop_fusion_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(once_reducer_test once_reducer_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(minmax_reducer_test minmax_reducer_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(close_test close_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(local_vector_test local_vector_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
ConfigureExecutableAndes(gallatin_2104_repro gallatin_2104_repro.cu "${CMAKE_CURRENT_BINARY_DIR}")
# memory_safety_demo uses the ANDES_TRACK_ALLOCS take_snapshot / diff_against
# API to bracket allocations. Those symbols only exist when that mode is on,
# so only configure the target when -DANDES_TRACK_ALLOCS=ON is set. The demo
# is meaningless without the tracker anyway — its scenarios exercise its
# detection paths.
if(ANDES_TRACK_ALLOCS)
  ConfigureExecutableAndes(memory_safety_demo memory_safety_demo.cu "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# occupancy_report_demo shows the per-group occupancy / flow-structure report,
# which the executor only prints when ANDES_STATS is on. Only configure it then
# (the demo is a no-op report without the stats build).
if(ANDES_STATS)
  ConfigureExecutableAndes(occupancy_report_demo occupancy_report_demo.cu "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# smem_lever_occupancy_demo measures achieved blocks/SM (via an on-device %smid
# probe) for a smem-free block<256> transform->close flow with vs without
# .smem<0>(), validating the CDP2 occupancy recovery. Needs no special build
# flag (self-contained probe); most meaningful on sm_90 (expect 6 -> 8).
ConfigureExecutableAndes(smem_lever_occupancy_demo smem_lever_occupancy_demo.cu "${CMAKE_CURRENT_BINARY_DIR}")

