// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file reducer_base.cuh
 * @brief Base class for parallel reduction operations
 * 
 * Provides a CRTP base class that handles boilerplate for implementing
 * custom reducers. Derived classes only need to implement aggregate(),
 * get_result(), and default_value().
 */

#ifndef ANDES_REDUCER_BASE_CUH
#define ANDES_REDUCER_BASE_CUH

namespace andes {

/**
 * @brief CRTP base class for reducers with automatic boilerplate handling
 * 
 * Simplifies reducer implementation by handling common patterns. Derived classes
 * only need to implement three methods:
 * - aggregate(T* accumulator, T value) - how to combine values atomically
 * - get_result() const - extract final result from accumulator
 * - static default_value() - identity/initial value
 * 
 * @tparam Derived The derived reducer class (CRTP pattern)
 * @tparam T The accumulator type
 * 
 * @code
 * struct SumReducer : public ReducerBase<SumReducer, int> {
 *     __device__ void aggregate(int* accumulator, int value) {
 *         atomicAdd(accumulator, value);
 *     }
 *     
 *     __device__ int get_result() const { 
 *         return this->accumulator; 
 *     }
 *     
 *     __device__ static int default_value() { return 0; }
 * };
 * @endcode
 */
template<typename Derived, typename T>
struct ReducerBase {
    T accumulator;        ///< Accumulator for reduction results
    bool finalized = false;  ///< Whether finalization has been claimed
    
    /**
     * @brief Construct reducer with default value
     */
    __device__ ReducerBase() : accumulator(Derived::default_value()) {}
    
    /**
     * @brief Main operator called by the flow system
     * 
     * Aggregates a value into the accumulator and returns the old value.
     * 
     * @tparam Context Execution context type
     * @param ctx Execution context
     * @param value Value to aggregate
     * @return Old accumulator value before aggregation
     */
    template<typename Context>
    __device__ T operator()(Context& ctx, T value) {
        // Get old value before aggregation
        T old_value = accumulator;
        
        // Call derived class's aggregate method
        static_cast<Derived*>(this)->aggregate(&accumulator, value);
        
        return old_value;
    }
    
    /**
     * @brief Try to claim finalization rights
     * 
     * Only one thread should finalize the reduction. This method uses atomic
     * operations to ensure only one thread returns true.
     * 
     * @return true if this thread should finalize, false otherwise
     */
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

} // namespace andes

#endif // ANDES_REDUCER_BASE_CUH
