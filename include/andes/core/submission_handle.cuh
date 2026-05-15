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
     * @brief Clear all managed handles
     */
    void clear() {
        handles.clear();
    }
};

/**
 * @brief Base class for submission handles to allow polymorphic storage
 */
class SubmissionHandleBase {
public:
    virtual ~SubmissionHandleBase() = default;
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
    ReducerMetadataBase* parent_reducer = nullptr;  ///< If set, decremented when result is written
    void* chained_future = nullptr;    ///< If set, propagate result to this DeviceFuture on set()
    // Index in the framework allocation registry. cleanup_single_arg /
    // cleanup_future_holder use it to claim the slot before freeing so the
    // registry drain doesn't double-free. ~0 means "not registered".
    unsigned long long fw_slot = ~0ULL;
    
    /**
     * @brief Set the result value
     */
    __device__ void set(const CudaTuple<ResultTypes...>& res) {
        result = res;
        ready = true;
        if (parent_reducer != nullptr) {
            atomicSub(&parent_reducer->pending_defers, 1);
        }
        if (chained_future != nullptr) {
            auto* chained = reinterpret_cast<DeviceFuture<ResultTypes...>*>(chained_future);
            chained->set(res);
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

    bool fetch_if_ready() const {
        if (cached_result) return true;
        bool ready = false;
        cudaMemcpy(&ready, &device_future->ready, sizeof(bool), cudaMemcpyDeviceToHost);
        if (!ready) return false;
        CudaTuple<ResultTypes...> result(ResultTypes{}...);
        cudaMemcpy(&result, &device_future->result, sizeof(CudaTuple<ResultTypes...>), cudaMemcpyDeviceToHost);
        cached_result = result;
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
    // 0 results → bool (true if ready).
    // 1 result  → std::optional<T>.
    // N results → std::optional<std::tuple<T1, T2, ...>>.
    auto try_get() const {
        if constexpr (sizeof...(ResultTypes) == 0) {
            bool ready = false;
            cudaMemcpy(&ready, &device_future->ready, sizeof(bool), cudaMemcpyDeviceToHost);
            return ready;
        } else if constexpr (sizeof...(ResultTypes) == 1) {
            using T = std::tuple_element_t<0, std::tuple<ResultTypes...>>;
            if (!fetch_if_ready()) return std::optional<T>{};
            return std::optional<T>{cached_result->template get<0>()};
        } else {
            using Tup = std::tuple<ResultTypes...>;
            if (!fetch_if_ready()) return std::optional<Tup>{};
            return std::optional<Tup>{detail::cuda_tuple_to_std_tuple(*cached_result)};
        }
    }

    // Blocking get (call after launch_tasks returns).
    // 0 results → void.
    // 1 result  → T directly (no wrapper).
    // N results → std::tuple<T1, T2, ...> (supports structured bindings).
    auto get() const {
        if constexpr (sizeof...(ResultTypes) == 0) {
            return;
        } else {
            if (!cached_result) {
                bool ready = false;
                cudaMemcpy(&ready, &device_future->ready, sizeof(bool), cudaMemcpyDeviceToHost);
                if (!ready) {
                    fprintf(stderr, "ERROR: Future %p not ready after executor completion!\n", device_future.get());
                    fprintf(stderr, "This indicates the task never executed or didn't write to its future.\n");
                    throw std::runtime_error("Future not ready - task did not complete");
                }
                CudaTuple<ResultTypes...> result(ResultTypes{}...);
                cudaMemcpy(&result, &device_future->result, sizeof(CudaTuple<ResultTypes...>), cudaMemcpyDeviceToHost);
                cached_result = result;
            }
            if constexpr (sizeof...(ResultTypes) == 1) {
                return cached_result->template get<0>();
            } else {
                return detail::cuda_tuple_to_std_tuple(*cached_result);
            }
        }
    }
    
    // Non-blocking check
    bool is_ready() const {
        if (cached_result) return true;
        
        bool ready;
        cudaMemcpy(&ready, &device_future->ready, sizeof(bool), cudaMemcpyDeviceToHost);
        return ready;
    }
};

// Operation that writes result to future from task metadata
template<typename... ResultTypes>
struct FinishFuture {
    template<typename Context>
    __device__ CudaTuple<> operator()(Context& ctx, const ResultTypes&... results) const {
        printf("FinishFuture called with %lu result(s)\n", sizeof...(ResultTypes));
        // Get future pointer from task metadata (last slot)
        auto* future = static_cast<DeviceFuture<ResultTypes...>*>(ctx.metadata());
        printf("Future pointer from metadata: %p\n", future);
        if (future != nullptr) {
            future->set(CudaTuple<ResultTypes...>(results...));
            printf("Future set successfully\n");
        } else {
            printf("WARNING: Future pointer is null!\n");
        }
        return CudaTuple<>();
    }
};

} // namespace andes

#endif // ANDES_SUBMISSION_HANDLE_CUH
