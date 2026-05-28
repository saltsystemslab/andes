/**
 * @file leak_guard.cu
 * @brief CUDA-side snapshot/diff wrappers for the leak guard.
 *
 * The gtest listener (declared in leak_guard.h, defined inline alongside
 * the test main) needs to call take_snapshot/diff_against from alloc_tracker.cuh,
 * which contains __global__ kernels. nvcc compiles them; host compilers don't.
 * So we expose a small C-ABI bridge here and let the listener be a plain
 * .cpp/.h pair on the host side.
 */

#include "leak_guard.h"

#include <cstdint>
#include <cstdio>

#ifdef ANDES_TRACK_ALLOCS
#include <andes/utils/alloc_tracker.cuh>
#include <andes/utils/global_allocator.cuh>  // drain_framework_registry()
#endif

namespace andes {

bool leak_guard_tracker_initialized() {
#ifdef ANDES_TRACK_ALLOCS
    AllocTracker t = alloc_tracker_singleton::read_instance();
    return t.slots != nullptr;
#else
    return false;
#endif
}

uint64_t leak_guard_take_snapshot_seq() {
#ifdef ANDES_TRACK_ALLOCS
    AllocSnapshot s = take_snapshot();
    return s.seq;
#else
    return 0;
#endif
}

uint64_t leak_guard_diff_count(uint64_t snap_seq, unsigned max_print) {
#ifdef ANDES_TRACK_ALLOCS
    // Drain the framework registry first: TaskPath / SubTaskPath /
    // DeviceFuture allocations registered during the test are by-design
    // outliving the launch_tasks() call that made them and would only get
    // reclaimed by the *next* launch (or atexit). Draining here removes
    // them from the live set so the diff only reports true leaks — the
    // ones nothing on the framework's hot path will ever clean up.
    drain_framework_registry();
    AllocSnapshot s{snap_seq};
    return diff_against(s, max_print);
#else
    (void)snap_seq; (void)max_print;
    return 0;
#endif
}

bool leak_guard_enabled() {
#ifdef ANDES_TRACK_ALLOCS
    return true;
#else
    return false;
#endif
}

}  // namespace andes
