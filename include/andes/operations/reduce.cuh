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
    /// Hook for collective ops that need a second pass (prefix scan) once the
    /// collection round has fully drained. Run by the EXTRACT_*_RESULT
    /// continuation in the *next* executor round, so every contributing task's
    /// push is guaranteed visible. Default no-op (single-pass ops never need it).
    virtual __device__ void run_second_pass() {}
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
        return atomicAdd(&completed_threads, 1u) == (total_threads - 1);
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

/**
 * @brief Scan (prefix-sum) metadata storage.
 *
 * Two-phase, mirroring `aggregate` for the collection half (docs/design/
 * parlay-primitives.md). During the SCAN round each element pushes its
 * projected value into `values` (lock-free, arrival order). The scanned
 * output lands in `prefixes`, filled by `run_second_pass()` which the
 * injected EXTRACT_SCAN_RESULT continuation runs in the *next* executor
 * round (so every push from the SCAN round is already visible).
 *
 * The combine/identity come from a `LambdaReducer`-shaped `Reducer` (same
 * interface `reduce` uses): `Reducer::combine(a, b)` and `Reducer::identity()`
 * are static, so we recover them by type without storing an instance.
 *
 * v1 runs the prefix pass *serially* on a single thread — correct but O(n).
 * A parallel work-efficient scan (block scan + carry, via an internal
 * sub-flow) is the documented v2 optimization; the type surface here does
 * not change when it lands.
 *
 * @tparam T       Element / prefix type.
 * @tparam Reducer Associative combine + identity provider.
 */
template<typename T, typename Reducer>
struct ScanMetadata : ReducerMetadataBase {
    ConcurrentVector<T>* values;    ///< raw projected values, collected during the SCAN round
    ConcurrentVector<T>* prefixes;  ///< dense scanned output, filled by run_second_pass()
    bool exclusive;                 ///< inclusive (false) vs exclusive (true) scan

    __device__ ScanMetadata(ConcurrentVector<T>* vals, ConcurrentVector<T>* pre, bool excl)
        : values(vals), prefixes(pre), exclusive(excl) {}

    /// Serial prefix scan of `values` into `prefixes`. Runs in the
    /// continuation round, so `values->size()` is final.
    __device__ void run_second_pass() override {
        uint64_t n = values->size();
        T running = Reducer::identity();
        for (uint64_t i = 0; i < n; ++i) {
            if (exclusive) {
                // out[i] = identity ⊕ a[0] ⊕ ... ⊕ a[i-1]
                prefixes->push_back(running);
                running = Reducer::combine(running, (*values)[i]);
            } else {
                // out[i] = a[0] ⊕ a[1] ⊕ ... ⊕ a[i]
                running = Reducer::combine(running, (*values)[i]);
                prefixes->push_back(running);
            }
        }
    }

    __device__ void release_resources() override {
        if (values != nullptr) {
            values->release();
            andes::global_free(values);
        }
        // `prefixes` is forwarded downstream — the consumer owns it. Do NOT
        // free it here (mirrors aggregate, whose vector outlives the metadata).
    }
};

/**
 * @brief Partition (two-way predicate split) metadata storage.
 *
 * One-pass, the closest of the parlay primitives to plain `aggregate`
 * (docs/design/parlay-primitives.md): each element evaluates the predicate
 * and pushes its projected value into `kept` (true) or `rejected` (false).
 * `ConcurrentVector`'s lock-free `push_back` reserves a dense slot, so both
 * sides come out compacted with no second pass. Both vectors are forwarded
 * downstream as `CudaTuple<ConcurrentVector<T>*, ConcurrentVector<T>*>`.
 *
 * @tparam T Element type of both partitions.
 */
template<typename T>
struct PartitionMetadata : ReducerMetadataBase {
    ConcurrentVector<T>* kept;      ///< elements where pred is true (dense)
    ConcurrentVector<T>* rejected;  ///< elements where pred is false (dense)

    __device__ PartitionMetadata(ConcurrentVector<T>* k, ConcurrentVector<T>* r)
        : kept(k), rejected(r) {}

    __device__ void release_resources() override {
        // Both vectors are forwarded downstream — the consumer owns them.
        // Mirrors aggregate / scan: only the metadata block itself is freed
        // by the EXTRACT_PARTITION_RESULT continuation.
    }
};

/// Simple metadata to store table capacity
struct TableCapacityMetadata : ReducerMetadataBase {
    uint64_t capacity;
    
    __device__ TableCapacityMetadata(uint64_t cap) : capacity(cap) {}
};

} // namespace andes

#endif // ANDES_REDUCE_CUH
