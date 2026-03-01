/**
 * @file reduce.cuh
 * @brief Parallel reduction operation support
 * 
 * Provides metadata structures for reduction operations. Reducers are stored
 * in typed metadata that can be accessed during task execution.
 */

#ifndef ANDES_REDUCE_CUH
#define ANDES_REDUCE_CUH

namespace andes {

/**
 * @brief Virtual base class for reducer metadata
 * 
 * Enables polymorphic storage of different reducer types.
 */
struct ReducerMetadataBase {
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

} // namespace andes

#endif // ANDES_REDUCE_CUH
