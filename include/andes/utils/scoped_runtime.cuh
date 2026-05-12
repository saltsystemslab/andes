/**
 * @file scoped_runtime.cuh
 * @brief RAII guard for the Andes global allocator.
 *
 * Replaces the manual init/free pattern:
 *
 *   andes::init_global_allocator(8ULL << 30, 42);
 *   // ... work ...
 *   andes::free_global_allocator();
 *
 * with a scoped guard that can't be forgotten:
 *
 *   andes::scoped_runtime rt(8ULL << 30);
 *   // ... work ...
 *   // destructor frees the allocator
 *
 * One scoped_runtime per process. The class is non-copyable and non-movable;
 * two instances would conflict over the global Gallatin singleton. Executor
 * lifetime is still managed by the caller (Executor::free_on_device).
 */

#ifndef ANDES_SCOPED_RUNTIME_CUH
#define ANDES_SCOPED_RUNTIME_CUH

#include <andes/utils/global_allocator.cuh>
#include <cstdint>

namespace andes {

class scoped_runtime {
public:
    /// Initialize the global Gallatin allocator with a `pool_bytes` device pool.
    /// @param pool_bytes  Bytes to reserve in the device pool. Common values:
    ///                    8ULL << 30 (8 GiB) for typical workloads;
    ///                    32ULL << 30 (32 GiB) for very large reductions.
    /// @param seed        Allocator seed. Defaults to 42 for reproducibility.
    /// @param print_info  Print init info to stdout. Off by default (matches
    ///                    test harness; demos that want startup banners can pass true).
    __host__ explicit scoped_runtime(uint64_t pool_bytes,
                                     uint64_t seed = 42,
                                     bool print_info = false) {
        init_global_allocator(pool_bytes, seed, print_info);
    }

    /// Free the global allocator. Mirrors the existing free_global_allocator()
    /// behavior (drains framework registry, reports leaks if ANDES_TRACK_ALLOCS,
    /// clears the singleton). Safe at program exit.
    __host__ ~scoped_runtime() {
        free_global_allocator();
    }

    // Non-copyable, non-movable: only one runtime can hold the singleton.
    scoped_runtime(const scoped_runtime&)            = delete;
    scoped_runtime& operator=(const scoped_runtime&) = delete;
    scoped_runtime(scoped_runtime&&)                 = delete;
    scoped_runtime& operator=(scoped_runtime&&)      = delete;
};

} // namespace andes

#endif // ANDES_SCOPED_RUNTIME_CUH
