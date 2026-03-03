/**
 * @file reduce.cuh
 * @brief Parallel reduction operation support
 * 
 * Provides metadata structures for reduction operations. Reducers are stored
 * in typed metadata that can be accessed during task execution.
 */

#ifndef ANDES_REDUCE_CUH
#define ANDES_REDUCE_CUH

#include <andes/utils/concurrent_vector.cuh>
#include <gpu_error/loads.cuh>

namespace andes {

/**
 * @brief Virtual base class for reducer metadata
 * 
 * Enables polymorphic storage of different reducer types.
 */
struct ReducerMetadataBase {
    uint32_t pending_defers = 0;  ///< Count of deferred tasks that must complete before finalization
    virtual ~ReducerMetadataBase() = default;
};

/**
 * @brief Typed reducer metadata storage
 * 
 * Stores a reducer instance with its specific type preserved.
 * 
 * @tparam ReducerType Type of the reducer
 */
template<typename ReducerType>
struct ReducerMetadata : ReducerMetadataBase {
    ReducerType reducer;  ///< The reducer instance
    
    /**
     * @brief Construct reducer metadata
     * 
     * @param r Reducer instance to store
     */
    __device__ ReducerMetadata(ReducerType r) : reducer(r) {}
};

/**
 * @brief Aggregate vector metadata storage
 * 
 * Wraps ConcurrentVector with base class for pending defer tracking.
 * 
 * @tparam T Element type of the vector
 */
template<typename T>
struct AggregateMetadata : ReducerMetadataBase {
    ConcurrentVector<T>* vector;  ///< The concurrent vector instance
    
    __device__ AggregateMetadata(ConcurrentVector<T>* v) : vector(v) {}
};

/// Metadata for close operation - stores one thread's args
template<typename T>
struct CloseMetadata : ReducerMetadataBase {
    alignas(T) char stored_value_buffer[sizeof(T)];  ///< Storage for the value
    uint32_t finalized_flag;                          ///< Flag for try_finalize
    
    __device__ CloseMetadata() : finalized_flag(0) {}
    
    __device__ bool try_finalize() {
        if (gpu_error::load_acquire(const_cast<const uint32_t*>(&finalized_flag)) == 1) return false;
        return atomicCAS(&finalized_flag, 0u, 1u) == 0;
    }
    
    __device__ T& get_stored_value() {
        return *reinterpret_cast<T*>(stored_value_buffer);
    }
};

} // namespace andes

#endif // ANDES_REDUCE_CUH
