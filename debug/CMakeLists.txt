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
# Compile-only check for the work-stealing Phase 0 seam + skeleton (not functional).
ConfigureExecutableAndes(ws_compile_check ws_compile_check.cu "${CMAKE_CURRENT_BINARY_DIR}")
# Increment 1 functional bring-up: drive WorkStealingExecutor directly (no Flow)
# with a synthetic raw-task spawn tree; verifies the global ring + termination.
ConfigureExecutableAndes(ws_spawn_tree_test ws_spawn_tree_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
# Increment 2a: block_size>1 tasks on single-warp cooperative tiles (no CDP2, no
# __syncthreads). Verifies the per-tile sync domain + concurrent mixed-width teams.
ConfigureExecutableAndes(ws_team_test ws_team_test.cu "${CMAKE_CURRENT_BINARY_DIR}")
# Phase 4 staged demo: a real Flow front-end pipeline (transform/filter/reduce +
# result handle) running on WorkStealingExecutor — the first front-end exercise.
ConfigureExecutableAndes(ws_flow_demo ws_flow_demo.cu "${CMAKE_CURRENT_BINARY_DIR}")
# Perf: break down WS launch_tasks() per-launch overhead vs bulk-sync, and its
# scaling with resident_blocks (informs the elastic-grid idea for small flows).
ConfigureExecutableAndes(ws_launch_overhead_bench ws_launch_overhead_bench.cu "${CMAKE_CURRENT_BINARY_DIR}")
# clock64 localization of the megakernel per-launch spin (build -DANDES_WS_PROFILE=ON).
ConfigureExecutableAndes(ws_profile_probe ws_profile_probe.cu "${CMAKE_CURRENT_BINARY_DIR}")
# memory_safety_demo uses the ANDES_TRACK_ALLOCS take_snapshot / diff_against
# API to bracket allocations. Those symbols only exist when that mode is on,
# so only configure the target when -DANDES_TRACK_ALLOCS=ON is set. The demo
# is meaningless without the tracker anyway — its scenarios exercise its
# detection paths.
if(ANDES_TRACK_ALLOCS)
  ConfigureExecutableAndes(memory_safety_demo memory_safety_demo.cu "${CMAKE_CURRENT_BINARY_DIR}")
endif()

