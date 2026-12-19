// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file submission_handle.cuh
 * @brief Handle for submitted flow executions with result retrieval
 * 
 * Provides handles for managing submitted flows and retrieving their results.
 * Supports both host-side and device-side futures for asynchronous coordination.
 */

#ifndef ANDES_SUBMISSION_HANDLE_CUH
#define ANDES_SUBMISSION_HANDLE_CUH

#include <memory>
#include <andes/utils/pack_element.cuh>
#include <optional>
#include <tuple>
#include <cuda_runtime.h>
#include <andes/utils/tuple.cuh>
#include <vector>

namespace andes {
// Forward declaration for DeviceFuture parent reducer tracking
struct ReducerMetadataBase;

// Forward declarations
class SubmissionHandleBase;

/**
 * @brief Base class for submission handles to allow polymorphic storage
 */
class SubmissionHandleBase {
public:
    virtual ~SubmissionHandleBase() = default;

    // Called by ActiveHandleManager::finalize_all() at the end of
    // Executor::launch_tasks. If the kernel left the future unset (neither
    // ready nor skipped), flip was_skipped=true so host get() / try_get can
    // distinguish "kernel ran with no terminal reached" from "kernel
    // hasn't run yet". `ready` stays false — a skipped future has no real
    // result. No-op if the kernel already wrote (set or set_skipped).
    virtual void finalize_if_unready() = 0;

    // Device addresses of the future's `ready` / `was_skipped` flags, so
    // finalize_all() can resolve every handle in one kernel instead of two
    // blocking copies per handle.
    virtual void future_flags(bool*& ready, bool*& skipped) = 0;
};

namespace detail {
// Flips was_skipped for every future the run left unset (neither ready nor
// skipped). One launch per batch, stream-ordered after the executor's grid tree.
struct FutureFlagBatch {
    static constexpr int kMax = 64;
    bool* ready[kMax];
    bool* skipped[kMax];
    int n;
};
template<int = 0>
__global__ void finalize_futures_kernel(FutureFlagBatch b) {
    const int i = threadIdx.x;
    if (i < b.n && !*b.ready[i] && !*b.skipped[i]) *b.skipped[i] = true;
}
}  // namespace detail

/**
 * @brief Singleton manager for active submission handles
 *
 * Manages the lifetime of submission handles to prevent premature cleanup.
 * Handles are automatically cleared when no longer needed.
 */
class ActiveHandleManager {
    std::vector<std::shared_ptr<SubmissionHandleBase>> handles;

    ActiveHandleManager() = default;

public:
    /**
     * @brief Get the singleton instance
     *
     * @return Reference to the manager instance
     */
    static ActiveHandleManager& instance() {
        static ActiveHandleManager mgr;
        return mgr;
    }

    /**
     * @brief Add a handle to be managed
     *
     * @param handle Shared pointer to submission handle
     */
    void add(std::shared_ptr<SubmissionHandleBase> handle) {
        handles.push_back(handle);
    }

    /**
     * @brief Finalize every tracked handle whose device future is still unset
     *
     * Walks all tracked handles after the executor kernel has drained and,
     * for each future the kernel left untouched (neither ready nor skipped),
     * flips was_skipped=true. `ready` stays false. This makes the "no
     * terminal task reached" case observable to host get() / try_get
     * without requiring per-flow plumbing.
     */
    void finalize_all() {
        // Asynchronous: queued on the default stream after the run's whole
        // grid tree (see Executor::launch_tasks_async), so the caller's
        // following cudaDeviceSynchronize() covers it.
        detail::FutureFlagBatch b{};
        for (auto& h : handles) {
            if (!h) continue;
            h->future_flags(b.ready[b.n], b.skipped[b.n]);
            if (++b.n == detail::FutureFlagBatch::kMax) {
                detail::finalize_futures_kernel<<<1, detail::FutureFlagBatch::kMax>>>(b);
                b.n = 0;
            }
        }
        if (b.n > 0) detail::finalize_futures_kernel<<<1, detail::FutureFlagBatch::kMax>>>(b);
    }

    /**
     * @brief Clear all managed handles
     */
    void clear() {
        handles.clear();
    }
};

// Forward declaration
template<typename... ResultTypes>
class SubmissionHandle;

/**
 * @brief Type trait to detect SubmissionHandle types
 * 
 * @tparam T Type to check
 */
template<typename T>
struct is_submission_handle : std::false_type {};

template<typename... ResultTypes>
struct is_submission_handle<SubmissionHandle<ResultTypes...>> : std::true_type {};

/**
 * @brief Convert argument to device-compatible form
 * 
 * Converts SubmissionHandles to DeviceFuture pointers, passes other types through.
 * 
 * @tparam T Argument type
 * @param arg Argument to convert
 * @return Device-compatible value
 */
template<typename T>
__host__ auto convert_arg_to_device(T&& arg) {
    if constexpr (is_submission_handle<std::decay_t<T>>::value) {
        return arg.get_device_future();
    } else {
        // Return by value to avoid reference types in ArgPack
        return std::decay_t<T>(std::forward<T>(arg));
    }
}

/**
 * @brief Device-side future for storing asynchronous results
 * 
 * Stores results on the GPU with readiness tracking. Can be automatically
 * managed by the flow system or manually controlled.
 * 
 * @tparam ResultTypes Types of result values
 */
template<typename... ResultTypes>
struct DeviceFuture {
    CudaTuple<ResultTypes...> result;  ///< Stored result values
    bool ready = false;                ///< Whether result is available
    bool flow_managed = false;         ///< True if flow system manages lifetime
    // True when the chain that owed this future was skipped (filter dropped
    // every task that would have written to it, or the host finalize ran
    // after launch_tasks with no terminal task reached). `ready` stays false
    // in this state — a skipped future never carries a real result, so
    // consumers that read `result` must check was_skipped first to know
    // whether they're looking at a real value or the zero-init default.
    bool was_skipped = false;
    ReducerMetadataBase* parent_reducer = nullptr;  ///< If set, decremented when result is written
    void* chained_future = nullptr;    ///< If set, propagate result to this DeviceFuture on set()
    // Index in the framework allocation registry. cleanup_single_arg uses
    // it to claim the slot before freeing so the registry drain doesn't
    // double-free. ~0 means "not registered".
    unsigned long long fw_slot = ~0ULL;
    // Atomic claim guaranteeing parent_reducer->pending_defers is decremented
    // EXACTLY ONCE across a racing set()/set_skipped() pair. 0 = not yet
    // decremented; whichever caller wins the atomicCAS does the single
    // atomicSub. Without this, a set()/set_skipped() race could double-decrement
    // and underflow pending_defers (early finalize / lost wakeup).
    unsigned int defer_decremented = 0;

    /// Decrement the parent reducer's pending-defer count at most once,
    /// regardless of how many of set()/set_skipped() fire (or race).
    __device__ void claim_parent_decrement() {
        if (parent_reducer != nullptr &&
            atomicCAS(&defer_decremented, 0u, 1u) == 0u) {
            atomicSub(&parent_reducer->pending_defers, 1);
        }
    }

    /**
     * @brief Set the result value
     */
    __device__ void set(const CudaTuple<ResultTypes...>& res) {
        result = res;
        was_skipped = false;  // real write clears any prior pre-seed/skip marker
        ready = true;
        // A real result always wins the data (set() writes unconditionally;
        // set_skipped() bails when ready). The decrement is claimed so it
        // happens once even if a skip raced this write.
        claim_parent_decrement();
        if (chained_future != nullptr) {
            auto* chained = reinterpret_cast<DeviceFuture<ResultTypes...>*>(chained_future);
            chained->set(res);
        }
    }

    /**
     * @brief Mark this future as skipped (its chain produced no result).
     *
     * Called from end-of-chain when filter_passed is false, or by the holder
     * queue drain when a continuation is cancelled because its input was
     * already skipped. `ready` stays false — a skipped future never carries
     * a real result, so we don't claim "ready" for downstream consumers.
     * Instead, was_skipped signals "resolved with no value": downstream
     * task->ready() accepts it as resolved (so dependents stop blocking) but
     * the holder-queue drain cancels rather than executes those dependents.
     *
     * Decrements parent_reducer (mirroring set()'s decrement so the
     * increment/decrement balance is preserved) and propagates skip through
     * chained_future.
     */
    __device__ void set_skipped() {
        // If a real set() already landed (e.g. some sibling path succeeded
        // while another got filtered), don't touch the future — keep the real
        // result. This biases the DATA toward real values; the decrement is
        // made exactly-once by claim_parent_decrement() regardless of races,
        // so a set()/set_skipped() overlap can no longer double-decrement.
        if (ready) return;
        was_skipped = true;
        claim_parent_decrement();
        if (chained_future != nullptr) {
            auto* chained = reinterpret_cast<DeviceFuture<ResultTypes...>*>(chained_future);
            chained->set_skipped();
        }
    }

    /**
     * @brief Check if result is ready
     *
     * @return true if result is available, false otherwise
     */
    __device__ bool is_ready() const {
        return ready;
    }
};

namespace detail {
template<typename Tuple, std::size_t... Is>
auto cuda_tuple_to_std_tuple_impl(const Tuple& t, std::index_sequence<Is...>) {
    return std::make_tuple(t.template get<Is>()...);
}
template<typename... Ts>
auto cuda_tuple_to_std_tuple(const CudaTuple<Ts...>& t) {
    return cuda_tuple_to_std_tuple_impl(t, std::index_sequence_for<Ts...>{});
}
} // namespace detail

// Host-side handle for accessing results
template<typename... ResultTypes>
class SubmissionHandle : public SubmissionHandleBase {
    std::shared_ptr<DeviceFuture<ResultTypes...>> device_future;
    mutable std::optional<CudaTuple<ResultTypes...>> cached_result;

    // True once the future has either a real result (ready) or has been
    // marked skipped — both are "resolved" states for try_get / get. Caches
    // device_future->result on first resolved read.
    // One D2H copy of the whole (small, trivially copyable) future: result,
    // ready and was_skipped are adjacent, so three copies are never needed.
    struct FutureSnapshot {
        alignas(DeviceFuture<ResultTypes...>) unsigned char bytes[sizeof(DeviceFuture<ResultTypes...>)];
        const DeviceFuture<ResultTypes...>& f() const {
            return *reinterpret_cast<const DeviceFuture<ResultTypes...>*>(bytes);
        }
    };
    FutureSnapshot snapshot() const {
        FutureSnapshot s;
        cudaMemcpy(s.bytes, device_future.get(), sizeof(s.bytes), cudaMemcpyDeviceToHost);
        return s;
    }

    bool fetch_if_resolved() const {
        if (cached_result) return true;
        const FutureSnapshot s = snapshot();
        if (!s.f().ready && !s.f().was_skipped) return false;
        cached_result = s.f().result;
        return true;
    }

public:
    SubmissionHandle() {
        //printf("Allocating DeviceFuture, sizeof = %lu\n", (unsigned long)sizeof(DeviceFuture<ResultTypes...>));
        DeviceFuture<ResultTypes...>* d_ptr;
        cudaMalloc(&d_ptr, sizeof(DeviceFuture<ResultTypes...>));
        cudaMemset(d_ptr, 0, sizeof(DeviceFuture<ResultTypes...>));
        
        device_future = std::shared_ptr<DeviceFuture<ResultTypes...>>(
            d_ptr,
            [](DeviceFuture<ResultTypes...>* ptr) { cudaFree(ptr); }
        );
    }
    
    DeviceFuture<ResultTypes...>* get_device_future() const {
        return device_future.get();
    }
    
    // Get the shared_ptr to keep device future alive
    std::shared_ptr<DeviceFuture<ResultTypes...>> get_device_future_shared() const {
        return device_future;
    }
    
    // Non-blocking get.
    //
    // A "resolved" future is one where the kernel has either written a real
    // result (ready=true) or marked the chain as skipped (was_skipped=true,
    // ready=false). The result buffer is well-defined in both cases — real
    // value or zero-init default. Callers can disambiguate via was_skipped().
    //
    // 0 results → bool (true if resolved).
    // 1 result  → std::optional<T> (engaged if resolved; default when skipped).
    // N results → std::optional<std::tuple<T1, T2, ...>>.
    auto try_get() const {
        if constexpr (sizeof...(ResultTypes) == 0) {
            return fetch_if_resolved();
        } else if constexpr (sizeof...(ResultTypes) == 1) {
            using T = andes::pack_element_t<0, ResultTypes...>;
            if (!fetch_if_resolved()) return std::optional<T>{};
            return std::optional<T>{cached_result->template get<0>()};
        } else {
            using Tup = std::tuple<ResultTypes...>;
            if (!fetch_if_resolved()) return std::optional<Tup>{};
            return std::optional<Tup>{detail::cuda_tuple_to_std_tuple(*cached_result)};
        }
    }

    // Blocking get (call after launch_tasks returns).
    //
    // After launch_tasks has finalized the handle, the device future is in
    // one of two terminal states: (ready, !was_skipped) — a real result was
    // written by set(); or (!ready, was_skipped) — the chain owing this
    // future was skipped (no terminal task reached, or set_skipped() was
    // explicitly called). If neither flag is set, the user called get()
    // before launch_tasks ran — that's a usage error and we throw.
    //
    // 0 results → void.
    // 1 result  → T directly (zero-init default if skipped).
    // N results → std::tuple<T1, T2, ...> (supports structured bindings).
    auto get() const {
        if constexpr (sizeof...(ResultTypes) == 0) {
            return;
        } else {
            if (!cached_result) {
                const FutureSnapshot s = snapshot();
                if (!s.f().ready && !s.f().was_skipped) {
                    fprintf(stderr, "ERROR: Future %p not ready and not skipped — "
                            "did you forget to call launch_tasks() before get()?\n",
                            device_future.get());
                    throw std::runtime_error("Future not finalized — call launch_tasks() before get()");
                }
                // Either real result (ready=true) or skipped/default
                // (was_skipped=true). Both leave device_future->result in a
                // well-defined state — set() wrote it, or it stayed at the
                // zero-init from ctor.
                cached_result = s.f().result;
            }
            if constexpr (sizeof...(ResultTypes) == 1) {
                return cached_result->template get<0>();
            } else {
                return detail::cuda_tuple_to_std_tuple(*cached_result);
            }
        }
    }

    // True iff a real result was written to the future. Skipped futures
    // report false — use was_skipped() to distinguish skipped from pending.
    bool is_ready() const {
        if (cached_result) return true;

        bool ready;
        cudaMemcpy(&ready, &device_future->ready, sizeof(bool), cudaMemcpyDeviceToHost);
        return ready;
    }

    // True if the chain owing this future was skipped (no terminal task ran,
    // or set_skipped() was explicitly called). When this returns true,
    // get() returns the zero-init default — there's no real result.
    bool was_skipped() const {
        bool skipped;
        cudaMemcpy(&skipped, &device_future->was_skipped, sizeof(bool), cudaMemcpyDeviceToHost);
        return skipped;
    }

    // SubmissionHandleBase override. Called by ActiveHandleManager at the
    // end of Executor::launch_tasks. If the kernel left the future unset
    // (neither ready nor skipped), flip was_skipped=true so the host can
    // distinguish "kernel ran but no terminal reached" from "kernel hasn't
    // run yet". `ready` stays false — a skipped future has no real result.
    // Idempotent: real set() already cleared was_skipped and set ready;
    // explicit set_skipped() already set was_skipped — both no-op here.
    void future_flags(bool*& ready, bool*& skipped) override {
        ready = &device_future->ready;
        skipped = &device_future->was_skipped;
    }

    void finalize_if_unready() override {
        bool ready = false;
        bool skipped = false;
        cudaMemcpy(&ready, &device_future->ready, sizeof(bool), cudaMemcpyDeviceToHost);
        cudaMemcpy(&skipped, &device_future->was_skipped, sizeof(bool), cudaMemcpyDeviceToHost);
        if (!ready && !skipped) {
            bool t = true;
            cudaMemcpy(&device_future->was_skipped, &t, sizeof(bool), cudaMemcpyHostToDevice);
        }
    }
};

// Operation that writes result to future from task metadata
template<typename... ResultTypes>
struct FinishFuture {
    template<typename Context>
    __device__ CudaTuple<> operator()(Context& ctx, const ResultTypes&... results) const {
        // Get future pointer from task metadata (last slot)
        auto* future = static_cast<DeviceFuture<ResultTypes...>*>(ctx.metadata());
        if (future != nullptr) {
            future->set(CudaTuple<ResultTypes...>(results...));
        }
#ifdef ANDES_DEBUG
        else {
            printf("WARNING: FinishFuture: future pointer is null!\n");
        }
#endif
        return CudaTuple<>();
    }
};

} // namespace andes

#endif // ANDES_SUBMISSION_HANDLE_CUH
