// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file dummy_context.cuh
 * @brief Dummy context for compile-time type deduction
 * 
 * Provides a lightweight context type used purely for compile-time type
 * computation. Has all methods needed for type deduction but no runtime
 * functionality.
 */

#ifndef ANDES_DUMMY_CONTEXT_CUH
#define ANDES_DUMMY_CONTEXT_CUH

#include <andes/utils/stop_token.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/arg_pack.cuh>
#include <andes/utils/local_vector.cuh>
#include <cooperative_groups.h>

namespace andes {

/**
 * @brief Dummy context for compile-time type computation
 * 
 * Mirrors TaskPathContext interface but used only for type deduction.
 * Enables compile-time type checking without runtime overhead.
 */
struct DummyContext {
    bool filter_passed = true;  ///< For standalone test mode
    bool is_first = true;       ///< For guaranteed_first optimization
    uint32_t round = 0;        ///< For device_subflow type deduction
    void* executor = nullptr;  ///< For device_subflow type deduction

    /// Kill task (no-op for type deduction)
    __device__ void kill_task() {}

    /// Stop scope (type deduction: never stopped)
    __device__ bool stop_requested() const { return false; }
    __device__ void request_stop() const {}
    __device__ stop_token get_stop_token() const { return stop_token{}; }
    __device__ stop_reason get_stop_reason() const { return stop_reason::none; }
    /// Cooperative yield (type deduction: no-op)
    template<typename... A> __device__ bool yield(A...) { return false; }

    /// Subtask spawning (no-op for type deduction). Type tracing walks
    /// the body of `.recurse()` functors with DummyContext, so the
    /// trace needs these methods callable even though the runtime
    /// version lives on RecurseContext — keep them here so callers that
    /// do `ctx.subtask(...)` inside a recurse type-check at trace time.
    template<typename F, typename... SubArgs>
    __device__ void subtask(F func, SubArgs... args) {}

    /// Multi-threaded subtask spawning with DIMS (no-op for type deduction)
    template<uint32_t M, typename F, typename... SubArgs>
    __device__ void subtask(DIMS<M> dims, F func, SubArgs... args) {}
    using carried_type = CudaTuple<>;

    static constexpr uint32_t block_size = 1;

    /// Return placeholder coordinates
    __host__ __device__ auto get_coords() const {
        return DIMS<1>{0};
    }

    /// Metadata access (no-op)
    __device__ void* metadata() const { return nullptr; }

    /// Task submission (no-op)
    template<typename... Args>
    __device__ void submit_next_task(ArgPack<Args...> results) {}

    /// Thread ID access
    __device__ uint64_t get_task_id() const { return 0; }
    __device__ uint64_t get_parent_tid() const { return 0; }

    /// Block rank access
    __device__ uint32_t get_block_rank() const { return 0; }

    //memory defer (rounds_remaining ignored for type-deduction shim)
    __device__ void defer_free(void * allocation, uint32_t rounds_remaining = 0){ return; }

    /// Task-scoped global scratch (no-op for type deduction).
    template<typename T>
    __device__ T* allocate_scratch(uint64_t /*n*/) { return nullptr; }

    /// Block-shared LocalVector access — used by aggregate / deterministic_aggregate
    /// lambdas that want to push variable numbers of contributions per leaf.
    /// During type deduction we just need the typed pointer back; the runtime
    /// path on the real TaskPathContext does the actual smem allocation.
    template<typename T>
    __device__ LocalVector<T>* get_shared_vector(uint32_t /*default_capacity*/) {
        return nullptr;
    }

    /// Cooperative group access (returns dummy thread)
    __device__ auto get_block_team() const {
        return cooperative_groups::this_thread();
    }

    /// Sub-block tile (no-op for type deduction; templated on the requested
    /// tile width so type-deducing user code can call get_tile_team<N>()).
    template<uint32_t N>
    __device__ auto get_tile_team() const {
        return cooperative_groups::this_thread();
    }

    /// FrontierContext methods (no-ops for type deduction). The deferred
    /// signature check in `ComputeHolderOutput<frontier_holder, ...>`
    /// instantiates the frontier lambda's body against DummyContext while
    /// tracing types, so the trace needs these methods callable even
    /// though the runtime versions live on FrontierContext.
    template<typename... NewArgs>
    __device__ void spawn(NewArgs... new_args) {}

    template<uint32_t M, typename... NewArgs>
    __device__ void spawn(DIMS<M> dims, NewArgs... new_args) {}

    __device__ uint32_t reserve(uint32_t n) { return 0; }

    template<typename... NewArgs>
    __device__ void write(uint32_t idx, NewArgs... new_args) {}
};

} // namespace andes

#endif // ANDES_DUMMY_CONTEXT_CUH
