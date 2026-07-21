#ifndef MANAGED_SCALEOUT_WRAPPER_H
#define MANAGED_SCALEOUT_WRAPPER_H

// Host-scale-out (managed/UVM memory) end-to-end tests. See the plan:
// the task-object heap (Gallatin managed pool) and the executor's queue
// buffers (managed via .scale_out()) both oversubscribe VRAM and spill to
// host RAM. These run on a GPU host; the oversubscribe case reserves a VRAM
// ballast to force spill and is adaptive to the device's free memory.

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;
// Returned when the device is too small to set up the oversubscription
// scenario; the GTest driver maps this to GTEST_SKIP rather than a failure.
constexpr int TEST_SKIP    = 2;

// Small managed run: proves the managed allocator + managed executor buffers +
// 64-bit pool widening drive a for_each -> transform -> reduce correctly.
// Always valid (no ballast, small frontier).
int test_managed_smoke();

// Forces the live task working set to exceed free VRAM (VRAM ballast) and
// verifies the reduce result is still exact — i.e. the frontier spilled to
// host RAM via UVM and the run completed correctly. Adaptive; may TEST_SKIP.
int test_managed_oversubscribe();

#endif // MANAGED_SCALEOUT_WRAPPER_H
