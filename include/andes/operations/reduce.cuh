// SPDX-License-Identifier: BSD-3-Clause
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
#include <andes/utils/det_agg_result.cuh>
#include <andes/utils/aggregate_hash_table.cuh>
#include <andes/utils/global_allocator.cuh>
#include <gpu_error/loads.cuh>

namespace andes {

/**
 * @brief Virtual base class for reducer metadata
 * 
 * Enables polymorphic storage of different reducer types.
 */
struct ReducerMetadataBase {
    uint32_t pending_defers = 0;  ///< Count of deferred tasks that must complete before finalization
    bool guaranteed_first = false;  ///< True if no thread-killing ops between BUILD_METADATA and finalize
    ReducerMetadataBase* chained_free_ptr = nullptr;  ///< Freed (after release_resources) when this metadata is done
    virtual __device__ bool try_finalize() { return true; }
    virtual __device__ void release_resources() {}  ///< Free any owned device resources before global_free
    virtual ~ReducerMetadataBase() = default;
};

/**
 * @brief Base class for aggregate_by_key metadata
 */
struct AggregateByKeyMetadataBase : ReducerMetadataBase {
    void* table;
    uint64_t capacity;
    uint32_t completed_threads;  // Atomic counter: last thread to finish spawns continuation
    uint32_t init_count;  // Separate counter for INIT_AGGREGATE_TABLE (bug #4 fix)
    
    __device__ AggregateByKeyMetadataBase(void* t, uint64_t cap) 
        : table(t), capacity(cap), completed_threads(0), init_count(0) {}
};

/// Metadata for aggregate_by_key operation
template<typename Key, typename Value>
struct AggregateByKeyMetadata : AggregateByKeyMetadataBase {
    using AggregateByKeyMetadataBase::try_finalize;
    using ValueVector = ConcurrentVector<Value, 64, 4096>;
    using table_type = AggregateHashTable<Key, Value>;
    
    __device__ AggregateByKeyMetadata(table_type* t, uint64_t cap) 
        : AggregateByKeyMetadataBase(t, cap) {}
    
    __device__ table_type* get_table() {
        return static_cast<table_type*>(table);
    }
    
    __device__ void set_thread_count(uint32_t count) {
        // Not needed — we use completed_threads counting up
    }
    
    __device__ bool try_finalize(uint32_t total_threads) {
        // One-shot: the first task to reach aggregate_by_key claims the right
        // to spawn the (deferred) continuation. A count-up-to-total_threads
        // scheme leaves the result unresolved whenever a fused upstream filter
        // drops tasks before they reach the aggregate_by_key handler — those
        // tasks never call try_finalize, so completed_threads never reaches
        // total_threads and the continuation never spawns (the result future is
        // then marked was_skipped and reads back empty). Safe because the
        // continuation is deferred to the next executor round, which runs only
        // after every insert in this round has completed — identical to plain
        // aggregate's one-shot ConcurrentVector::try_finalize().
        (void)total_threads;
        return atomicCAS(&completed_threads, 0u, 1u) == 0u;
    }

    __device__ void release_resources() override {
        auto* tbl = get_table();
        if (tbl == nullptr) return;
        for (uint64_t i = 0; i < capacity; ++i) {
            if (tbl->is_index_filled(i)) {
                auto* vec = tbl->table[i].values;
                if (vec != nullptr) {
                    vec->release();
                    andes::global_free(vec);
                }
            }
        }
        tbl->release();
        andes::global_free(tbl);
    }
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
 * @brief Metadata for deterministic (hyperreducer-style) reductions.
 *
 * Owns the user reducer (so the final accumulated value can be retrieved by
 * EXTRACT_REDUCER_RESULT) and tags the metadata type at runtime so the FOR_EACH
 * and ctx.subtask spawn-site logic in task.cuh can recognise this reducer kind
 * and allocate DetView<T> arrays. The actual slot storage lives in per-spawn
 * DetView<T> instances reached through each task's det_view_array pointer.
 */
template<typename ReducerType>
struct DeterministicReducerMetadata : ReducerMetadataBase {
    using value_type = typename ReducerType::value_type;

    ReducerType reducer;            ///< Holds the final folded value in reducer.accumulator
    uint32_t finalized_flag;        ///< 0/1: set by the JoinTask thread that commits the root fold

    __device__ DeterministicReducerMetadata(ReducerType r)
        : reducer(r), finalized_flag(0) {}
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

/**
 * @brief Deterministic-aggregate metadata storage.
 *
 * Like `AggregateMetadata`, holds a `ConcurrentVector<T>*` for downstream
 * consumption — but the vector is populated by the deterministic-aggregate
 * cascade (slot-index ordered copy from per-leaf DetAggregateView slots),
 * not by concurrent push_back. The vector pointer is null until the cascade
 * finalises; consumers should only read it via the EXTRACT_AGGREGATE_RESULT
 * continuation that the cascade queues.
 *
 * @tparam T Element type of the vector.
 */
template<typename T>
struct DeterministicAggregateMetadata : ReducerMetadataBase {
    /// Flat result handed to the continuation lambda. Backed by the
    /// epilogue's out_buf — no copy, no CV directory growth.
    DetAggResult<T>* vector;
    bool guaranteed_first;        ///< Mirrors REDUCE metadata; threaded through createNextTask.

    __device__ DeterministicAggregateMetadata()
        : vector(nullptr), guaranteed_first(false) {}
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

/// Simple metadata to store table capacity
struct TableCapacityMetadata : ReducerMetadataBase {
    uint64_t capacity;
    
    __device__ TableCapacityMetadata(uint64_t cap) : capacity(cap) {}
};

} // namespace andes

#endif // ANDES_REDUCE_CUH
