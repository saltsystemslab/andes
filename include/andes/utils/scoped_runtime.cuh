// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file scoped_runtime.cuh
 * @brief RAII guard for the Andes runtime — Gallatin allocator + executors.
 *
 *   andes::scoped_runtime rt;                             // pool auto-sized to the GPU's free memory
 *   auto* exec = andes::Executor<>::builder().build();   // auto-registered
 *   // ... work ...
 *   // destructor frees executors in reverse order, then the Gallatin pool
 *
 * Replaces the previous AndesSystem wrapper. Any executor built inside the
 * scope via Executor::builder().build() or Executor::generate_on_device(...)
 * is automatically registered and freed when the scope exits. Build as many
 * executors as you like; teardown order is LIFO.
 *
 * Outside an active scope, `register_executor` is a no-op and the caller
 * keeps the manual `Executor::free_on_device(...)` responsibility.
 *
 * One scoped_runtime per process. The class is non-copyable and non-movable;
 * two instances would conflict over the global Gallatin singleton.
 */

#ifndef ANDES_SCOPED_RUNTIME_CUH
#define ANDES_SCOPED_RUNTIME_CUH

#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace andes {

/// Minimum device pool the Gallatin allocator needs to function. Below a
/// multi-GiB pool it fails to satisfy allocations, so we never auto-size under
/// this floor.
inline constexpr uint64_t ANDES_MIN_POOL_BYTES = 8ULL << 30;   // 8 GiB

/// Choose a device-pool size scaled to the GPU actually present, rather than a
/// fixed constant that OOMs small cards and under-uses large ones. Reads the
/// GPU's *free* memory via cudaMemGetInfo and reserves ~75% of it (after a
/// small headroom for the CUDA context and the executor's own buffers), clamped
/// to [ANDES_MIN_POOL_BYTES, cap]. The cap keeps a bare `scoped_runtime rt;`
/// from reserving a whole large/shared GPU (e.g. an 80–140 GiB datacenter card)
/// and bounds the up-front pool zeroing cost. Pass an explicit `pool_bytes` to
/// override in either direction. Because it reads *free* memory, it naturally
/// accounts for other processes already resident on a shared GPU.
__host__ inline uint64_t autosize_pool_bytes() {
    constexpr uint64_t kCap     = 64ULL << 30;   // don't auto-grab more than 64 GiB
    constexpr uint64_t kReserve = 2ULL  << 30;   // headroom: CUDA ctx + executor buffers

    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes == 0) {
        // Can't query the device (no GPU / driver issue) — fall back to the
        // floor; init_global_allocator will report clearly if even that can't fit.
        return ANDES_MIN_POOL_BYTES;
    }
    uint64_t usable = (free_bytes > kReserve) ? (uint64_t)free_bytes - kReserve : 0;
    uint64_t target = usable - usable / 4;       // ~75% of (free - reserve)
    if (target < ANDES_MIN_POOL_BYTES) target = ANDES_MIN_POOL_BYTES;
    if (target > kCap)                 target = kCap;
    return target;
}

class scoped_runtime {
public:
    /// Initialize the global Gallatin allocator with a `pool_bytes` device pool.
    /// @param pool_bytes  Bytes to reserve in the device pool. Defaults to a
    ///                    value auto-sized to the GPU's free memory via
    ///                    autosize_pool_bytes() (~75% of free, floored at the
    ///                    ~8 GiB Gallatin minimum, capped at 64 GiB). Pass an
    ///                    explicit value for very large reductions or to cap
    ///                    footprint on a shared GPU.
    /// @param seed        Allocator seed. Defaults to 42 for reproducibility.
    /// @param print_info  Print init info to stdout. Off by default (matches
    ///                    test harness; demos that want startup banners can pass true).
    __host__ explicit scoped_runtime(uint64_t pool_bytes = autosize_pool_bytes(),
                                     uint64_t seed = 42,
                                     bool print_info = false) {
#ifdef ANDES_DEBUG
        // Single-instance invariant. Two overlapping scoped_runtimes both drive
        // the one global-allocator singleton: the inner one's dtor frees the
        // pool and nulls `active_`, then the outer dtor frees executors built
        // against freed memory and calls free_global_allocator() a second time.
        // Catch the nested construction rather than let teardown corrupt.
        ANDES_HOST_CHECK(active_ == nullptr,
            "A second andes::scoped_runtime was constructed while one is still "
            "alive. Only one runtime may own the global allocator — nested "
            "scopes double-free the pool on teardown. Use a single top-level "
            "scoped_runtime.");
#endif
        init_global_allocator(pool_bytes, seed, print_info);
#ifdef ANDES_DEBUG
        // Surface a failed boot (e.g. the up-front OOM check tripped) here,
        // instead of later as an opaque null executor from builder().build().
        ANDES_HOST_CHECK(global_gallatin_singleton::read_instance() != nullptr,
            "scoped_runtime: the device allocator failed to initialize (pool_bytes "
            "= %llu). It likely exceeds free VRAM — lower pool_bytes.",
            (unsigned long long)pool_bytes);
#endif
        active_ = this;
    }

    /// Free all registered executors in reverse order, then the Gallatin pool.
    __host__ ~scoped_runtime() {
        while (!executors_.empty()) {
            auto& reg = executors_.back();
            reg.free_fn(reg.exec_ptr);
            executors_.pop_back();
        }
        if (active_ == this) active_ = nullptr;
        free_global_allocator();
    }

    // Non-copyable, non-movable: only one runtime can hold the singleton.
    scoped_runtime(const scoped_runtime&)            = delete;
    scoped_runtime& operator=(const scoped_runtime&) = delete;
    scoped_runtime(scoped_runtime&&)                 = delete;
    scoped_runtime& operator=(scoped_runtime&&)      = delete;

    /// Internal hook: register an executor for automatic cleanup. Called from
    /// Executor::generate_on_device when a scoped_runtime is active. No-op if
    /// no scope is active (caller frees manually).
    template <typename E>
    static void register_executor(E* exec) {
        if (active_ != nullptr && exec != nullptr) {
            active_->executors_.push_back({
                static_cast<void*>(exec),
                +[](void* p) { E::free_on_device(static_cast<E*>(p)); }
            });
        }
    }

private:
    struct registration {
        void* exec_ptr;
        void (*free_fn)(void*);
    };
    std::vector<registration> executors_;

    static inline scoped_runtime* active_ = nullptr;
};

} // namespace andes

#endif // ANDES_SCOPED_RUNTIME_CUH
