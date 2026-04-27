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

#include <andes/utils/dims.cuh>
#include <andes/utils/arg_pack.cuh>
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
    bool in_recurse = false;    ///< For recurse guard on subtask()
    uint32_t round = 0;        ///< For device_subflow type deduction
    void* executor = nullptr;  ///< For device_subflow type deduction

    /// Kill task (no-op for type deduction)
    __device__ void kill_task() {}

    /// Subtask spawning (no-op for type deduction)
    template<typename F, typename... SubArgs>
    __device__ void subtask(F func, SubArgs... args) {}

    /// Multi-threaded subtask spawning with DIMS (no-op for type deduction)
    template<uint32_t M, typename F, typename... SubArgs>
    __device__ void subtask(DIMS<M> dims, F func, SubArgs... args) {}
    using carried_type = CudaTuple<>;

    static constexpr uint32_t block_size = 1;
    static constexpr uint32_t tile_size = 1;
    
    /// Return placeholder coordinates
    __host__ __device__ auto get_coords() const {
        return DIMS<1>{0};
    }
    
    /// Metadata access (no-op)
    __device__ void set_metadata_slot(size_t slot, void* ptr) {}
    __device__ void* get_metadata_slot(size_t slot) const { return nullptr; }
    __device__ void* metadata() const { return nullptr; }
    
    /// Task submission (no-op)
    template<typename... Args>
    __device__ void submit_next_task(ArgPack<Args...> results) {}
    
    /// Thread ID access
    __device__ uint64_t get_task_id() const { return 0; }
    __device__ uint64_t get_parent_tid() const { return 0; }
    
    /// Block and tile rank access
    __device__ uint32_t get_block_rank() const { return 0; }
    __device__ uint32_t get_tile_rank() const { return 0; }

    //memory defer
    __device__ void defer_free(void * allocation){ return; }
    
    /// Cooperative group access (returns dummy thread)
    __device__ auto get_block_team() const {
        return cooperative_groups::this_thread();
    }
    
    __device__ auto get_tile_team() const {
        return cooperative_groups::this_thread();
    }
};

} // namespace andes

#endif // ANDES_DUMMY_CONTEXT_CUH
