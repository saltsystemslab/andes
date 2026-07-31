/**
 * @file scoped_runtime.cuh
 * @brief RAII guard for the Andes runtime — Gallatin allocator + executors.
 *
 *   andes::scoped_runtime rt;                             // 16 GiB device pool by default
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

class scoped_runtime {
public:
    /// Initialize the global Gallatin allocator with a `pool_bytes` device pool.
    /// @param pool_bytes  Bytes to reserve in the device pool. Defaults to 16 GiB,
    ///                    sized so a bare `scoped_runtime rt;` covers most workloads
    ///                    out of the box (above the ~8 GiB Gallatin floor, with
    ///                    headroom for large reductions / spawn-heavy graphs).
    ///                    Bump to 32ULL << 30+ for very large reductions.
    /// @param seed        Allocator seed. Defaults to 42 for reproducibility.
    /// @param print_info  Print init info to stdout. Off by default (matches
    ///                    test harness; demos that want startup banners can pass true).
    __host__ explicit scoped_runtime(uint64_t pool_bytes = (16ULL << 30),
                                     uint64_t seed = 42,
                                     bool print_info = false) {
        init_global_allocator(pool_bytes, seed, print_info);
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
