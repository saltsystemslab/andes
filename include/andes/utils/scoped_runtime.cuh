/**
 * @file scoped_runtime.cuh
 * @brief RAII guard for the Andes runtime — Gallatin allocator + executors.
 *
 *   andes::scoped_runtime rt(8ULL << 30);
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
#include <cstdint>
#include <vector>

namespace andes {

/// Selects the backing memory for the global Gallatin pool.
///   device  — cudaMalloc device DRAM (default; bounded by VRAM).
///   managed — cudaMallocManaged (UVM): the pool oversubscribes VRAM and
///             spills to host RAM (host-scale-out). Pair with
///             Executor::builder().scale_out(...) to also place the executor's
///             queue buffers in managed memory.
enum class AllocBacking { device, managed };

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
                                     bool print_info = false)
        : scoped_runtime(AllocBacking::device, pool_bytes, seed, print_info) {}

    /// Backing-selecting constructor. AllocBacking::managed boots the pool on
    /// managed (UVM) memory so `pool_bytes` may exceed VRAM and spill to host.
    ///   scoped_runtime rt(AllocBacking::managed, 1ULL << 40);  // 1 TiB heap
    __host__ scoped_runtime(AllocBacking backing,
                            uint64_t pool_bytes,
                            uint64_t seed = 42,
                            bool print_info = false) {
        if (backing == AllocBacking::managed) {
            init_global_allocator_managed(pool_bytes, seed, print_info);
        } else {
            init_global_allocator(pool_bytes, seed, print_info);
        }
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
