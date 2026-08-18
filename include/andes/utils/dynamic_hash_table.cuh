// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file dynamic_hash_table.cuh
 * @brief GPU double-hashing table with automatic on-device resize via Andes recurse().
 *
 * Resize protocol (all work happens on-device, no host involvement):
 *
 *   Round N   – insert fails (table full)
 *               └─ winner thread (CAS 0→1 on resize_state) spawns AllocAndSpawnFunctor
 *               └─ loser threads each spawn WaitFunctor
 *
 *   Round N+1 – AllocAndSpawnFunctor: allocates ResizeBuffer + new key/value arrays,
 *                 then spawns DIMS<1>(new_cap) InitSlotFunctor tasks.
 *               WaitFunctor: sees resize_state=1, re-queues itself.
 *
 *   Round N+2 – InitSlotFunctor (one per new slot): writes EmptyKey to new_keys[tid].
 *                 The last thread (init_done == new_cap) spawns DIMS<1>(old_cap)
 *                 CopySlotFunctor tasks.
 *               WaitFunctor: still resizing (or done), keeps waiting or retries.
 *
 *   Round N+3 – CopySlotFunctor (one per old slot): copies occupied entries into the
 *                 new table via CAS-based double hashing.
 *                 The last thread (copy_done == old_cap):
 *                   • swaps ht->keys / values / capacity to the new arrays,
 *                   • __threadfence() + atomicExch(resize_state, 0) to publish,
 *                   • frees old arrays and the ResizeBuffer,
 *                   • re-queues the original (key, value) as a fresh InsertFunctor.
 *               WaitFunctor: once resize_state flips to 0, retries the insert.
 *
 * Thread-safety guarantees:
 *   • Multiple simultaneous insert failures: exactly one thread wins the CAS
 *     (resize_state 0→1); all others become WaitFunctors.
 *   • Phase ordering (init→copy): enforced by the init_done atomic counter.
 *   • Pointer/capacity publication: the finalizer issues __threadfence() before
 *     the atomicExch(resize_state, 0) release.  Any WaitFunctor that observes
 *     resize_state=0 via load_acquire is guaranteed to see the new pointers.
 *   • Probe coverage: h2 always produces an ODD stride so gcd(stride, 2^k) = 1
 *     for any power-of-2 capacity, ensuring every slot is reachable.
 *
 * Limitations:
 *   • Concurrent lookup during an in-flight resize may observe the old table.
 *     The intended usage pattern is insert-all → sync → lookup-all (separate flows).
 *   • Value writes are not individually acquire/release guarded; a concurrent
 *     lookup of a key that is simultaneously being inserted may read a stale value.
 *     Again, separate insert and lookup phases are the safe pattern.
 *   • Key type must be a 2-, 4-, or 8-byte integer (required by typed_atomic_cas).
 */

#pragma once

#include <cuda_runtime.h>
#include <type_traits>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/dims.cuh>
#include <gpu_error/atomics.cuh>
#include <gpu_error/loads.cuh>

namespace andes {

// ─── forward declarations ────────────────────────────────────────────────────

template<typename Key, typename Value, Key EmptyKey> struct InsertFunctor;
template<typename Key, typename Value, Key EmptyKey> struct WaitFunctor;
template<typename Key, typename Value, Key EmptyKey> struct InitSlotFunctor;
template<typename Key, typename Value, Key EmptyKey> struct CopySlotFunctor;
template<typename Key, typename Value, Key EmptyKey> struct AllocAndSpawnFunctor;

// ─── hash table ──────────────────────────────────────────────────────────────

/**
 * @brief Double-hashing table that supports on-device resize through Andes tasks.
 *
 * @tparam Key      Integer key type, 2 / 4 / 8 bytes (required by typed_atomic_cas).
 * @tparam Value    Value type (trivially copyable).
 * @tparam EmptyKey Sentinel that marks an empty slot (default: all-ones bit pattern).
 *                  Must not be a valid key in the workload.
 */
template<typename Key, typename Value,
         Key EmptyKey = static_cast<Key>(~static_cast<Key>(0))>
struct DynamicHashTable {

    static_assert(std::is_integral_v<Key>,
                  "DynamicHashTable: Key must be an integral type");
    static_assert(sizeof(Key) == 2 || sizeof(Key) == 4 || sizeof(Key) == 8,
                  "DynamicHashTable: Key must be 2, 4, or 8 bytes (typed_atomic_cas)");

    static constexpr Key EMPTY = EmptyKey;

    // Resize triggers when n_occupied / capacity >= LOAD_NUM / LOAD_DEN.
    // 3/4 → 75 % is the standard open-addressing target.
    static constexpr uint64_t LOAD_NUM = 3;
    static constexpr uint64_t LOAD_DEN = 4;

    Key*     keys;
    Value*   values;
    uint64_t capacity;
    uint64_t n_occupied;     ///< atomically incremented on EmptyKey→k CAS success
    uint32_t resize_state;   ///< 0 = IDLE, 1 = RESIZING
    uint64_t seed;

    /**
     * @brief Allocate and initialise a new table.  Must be called from a single
     *        device thread (e.g. a <<<1,1>>> kernel or a single-threaded recurse task).
     *
     * @param cap   Initial capacity (must be >= 2).
     * @param seed  Hash seed.
     */
    __device__ static DynamicHashTable* create(uint64_t cap, uint64_t seed = 42) {
        andes_assert(cap >= 2, "DynamicHashTable: initial capacity must be >= 2\n");

        void* mem = andes::global_malloc(sizeof(DynamicHashTable));
        andes_assert(mem != nullptr, "DynamicHashTable::create: struct alloc failed\n");

        DynamicHashTable* ht = new(mem) DynamicHashTable();
        ht->capacity     = cap;
        ht->n_occupied   = 0;
        ht->seed         = seed;
        ht->resize_state = 0;

        ht->keys   = static_cast<Key*>  (andes::global_malloc(cap * sizeof(Key)));
        ht->values = static_cast<Value*>(andes::global_malloc(cap * sizeof(Value)));
        andes_assert(ht->keys && ht->values,
                     "DynamicHashTable::create: array alloc failed\n");

        for (uint64_t i = 0; i < cap; i++) ht->keys[i] = EmptyKey;
        return ht;
    }

    /**
     * @brief True when the load factor has hit the resize threshold.
     *
     * Reads n_occupied and capacity without atomics — both can move under us, so
     * is_full() is an approximation.  False positives just trigger one extra
     * resize attempt (wasted but correct); false negatives just waste one probe
     * sequence before try_insert exhausts and returns false anyway.
     */
    __device__ bool is_full() const {
        return n_occupied * LOAD_DEN >= capacity * LOAD_NUM;
    }

    // ── hash functions ────────────────────────────────────────────────────────

    __device__ uint64_t h1(Key k) const {
        uint64_t h = static_cast<uint64_t>(k) ^ seed;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        return h % capacity;
    }

    /**
     * Secondary hash.  Always returns an ODD stride in [1, capacity-1] so that
     * gcd(stride, capacity) = 1 for any power-of-2 capacity, guaranteeing that
     * the probe sequence visits every slot before repeating.
     */
    __device__ uint64_t h2(Key k) const {
        uint64_t h = static_cast<uint64_t>(k) ^ (seed + 1);
        h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33;
        // (h % (capacity/2)) gives a value in [0, capacity/2 - 1]; *2+1 makes it odd,
        // range [1, capacity-1].  Odd stride is coprime with any power-of-2 capacity.
        return (h % (capacity >> 1)) * 2 + 1;
    }

    // ── insertion / lookup ────────────────────────────────────────────────────

    /**
     * @brief Try to insert (key, value).  Returns false if the caller should
     *        defer (resize in progress, or load factor hit, or all slots visited).
     *
     * Thread-safe via CAS on the key slot.  Duplicate keys are accepted; the last
     * writer's value wins.
     *
     * Early-bail conditions (both O(1)):
     *   1. resize_state != 0  → bail; caller becomes WaitFunctor.
     *      Avoids inserts into a soon-to-be-discarded array AND avoids racing
     *      probes with the finalizer's pointer swap.
     *   2. is_full() (load >= 75%) → bail; caller triggers/joins a resize.
     *      Avoids the worst-case O(capacity) probe when the table is nearly full.
     *
     * NOTE: concurrent lookup of a key that is simultaneously being inserted may
     * observe a stale value.  Use separate insert and lookup phases.
     */
    __device__ bool try_insert(Key k, Value v) {
        if (gpu_error::load_acquire(&resize_state) != 0u) return false;
        if (is_full()) return false;

        uint64_t idx    = h1(k);
        uint64_t stride = h2(k);

        for (uint64_t p = 0; p < capacity; p++) {
            Key cur = gpu_error::load_acquire(&keys[idx]);

            if (cur == k) {
                values[idx] = v;
                __threadfence();
                return true;
            }

            if (cur == EmptyKey) {
                Key old = gpu_error::typed_atomic_cas(&keys[idx], EmptyKey, k);
                if (old == EmptyKey) {
                    values[idx] = v;
                    __threadfence();
                    atomicAdd(reinterpret_cast<unsigned long long*>(&n_occupied), 1ULL);
                    return true;
                }
                if (old == k) {
                    // Duplicate key — already counted on the original insert.
                    values[idx] = v;
                    __threadfence();
                    return true;
                }
                // Another thread claimed this slot; keep probing.
            }

            idx = (idx + stride) % capacity;
        }
        return false;  // all slots visited → table is full
    }

    /**
     * @brief Lookup a key.  Returns true and sets `out` if found.
     *
     * Safe to call after all inserts to the table have completed and the table is
     * in IDLE state.  Not safe to call concurrently with in-flight inserts.
     */
    __device__ bool lookup(Key k, Value& out) const {
        uint64_t idx    = h1(k);
        uint64_t stride = h2(k);

        for (uint64_t p = 0; p < capacity; p++) {
            Key cur = gpu_error::load_acquire(&keys[idx]);
            if (cur == k)        { out = values[idx]; return true; }
            if (cur == EmptyKey) { return false; }
            idx = (idx + stride) % capacity;
        }
        return false;
    }

    /**
     * @brief Insert into an arbitrary key/value array (used during resize copy).
     *
     * Safe to call concurrently from multiple threads on the same target arrays
     * provided the target arrays are already fully initialised with EmptyKey.
     * Each key in the old table is unique, so no two copy threads will contend on
     * the same destination slot via the `cur == k` (duplicate) branch.
     *
     * @param tcap  Target array capacity (must be >= 2).
     */
    __device__ static bool insert_into(Key* tkeys, Value* tvalues,
                                        uint64_t tcap, uint64_t tseed,
                                        Key k, Value v) {
        uint64_t h = static_cast<uint64_t>(k) ^ tseed;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        uint64_t idx = h % tcap;

        uint64_t h2v = static_cast<uint64_t>(k) ^ (tseed + 1);
        h2v ^= h2v >> 33; h2v *= 0xc4ceb9fe1a85ec53ULL; h2v ^= h2v >> 33;
        // Same odd-stride formula as h2() member, using tcap.
        uint64_t stride = (h2v % (tcap >> 1)) * 2 + 1;

        for (uint64_t p = 0; p < tcap; p++) {
            Key cur = gpu_error::load_acquire(&tkeys[idx]);
            if (cur == EmptyKey) {
                Key old = gpu_error::typed_atomic_cas(&tkeys[idx], EmptyKey, k);
                if (old == EmptyKey || old == k) {
                    tvalues[idx] = v;
                    __threadfence();
                    return true;
                }
            } else if (cur == k) {
                tvalues[idx] = v;
                __threadfence();
                return true;
            }
            idx = (idx + stride) % tcap;
        }
        return false;
    }

    __device__ void release() {
        if (keys)   andes::global_free(keys);
        if (values) andes::global_free(values);
    }
};

// ─── resize scratch buffer ────────────────────────────────────────────────────

/**
 * @brief Temporary bookkeeping allocated when a resize begins and freed by the
 *        last CopySlotFunctor thread when the resize commits.
 */
template<typename Key, typename Value, Key EmptyKey>
struct ResizeBuffer {
    using HT = DynamicHashTable<Key, Value, EmptyKey>;

    HT*      ht;
    Key*     new_keys;
    Value*   new_values;
    uint64_t new_capacity;
    uint64_t old_capacity;
    Key*     old_keys;       ///< ht->keys snapshot; freed on commit
    Value*   old_values;     ///< ht->values snapshot; freed on commit
    uint64_t init_done;      ///< atomic counter: #new slots initialised to EmptyKey
    uint64_t copy_done;      ///< atomic counter: #old slots copied to new table
    Key      pending_key;    ///< the insert that triggered the resize; retried on commit
    Value    pending_value;
};

// Chunk size for init/copy tasks during resize.  Each task processes RESIZE_CHUNK
// slots so the spawned task count is capacity/RESIZE_CHUNK rather than capacity
// — critical at 100M+ scale where 1-task-per-slot would exceed executor capacity.
static constexpr uint64_t RESIZE_CHUNK = 1024;

__device__ inline uint64_t resize_chunks(uint64_t cap) {
    return (cap + RESIZE_CHUNK - 1) / RESIZE_CHUNK;
}

// ─── InitSlotFunctor ─────────────────────────────────────────────────────────

/**
 * @brief One task per chunk of RESIZE_CHUNK new-table slots.  Writes EmptyKey
 *        to its chunk.  The last completing chunk (init_done reaches new_capacity)
 *        spawns DIMS<1>(resize_chunks(old_capacity)) CopySlotFunctor tasks.
 */
template<typename Key, typename Value, Key EmptyKey>
struct InitSlotFunctor {
    using RB = ResizeBuffer<Key, Value, EmptyKey>;
    RB* rb;

    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx) const {
        uint64_t chunk_id = ctx.get_task_id();
        uint64_t start    = chunk_id * RESIZE_CHUNK;
        uint64_t end      = start + RESIZE_CHUNK;
        if (end > rb->new_capacity) end = rb->new_capacity;

        for (uint64_t i = start; i < end; i++) rb->new_keys[i] = EmptyKey;

        uint64_t my_count = end - start;
        uint64_t done = atomicAdd(reinterpret_cast<unsigned long long*>(&rb->init_done),
                                  static_cast<unsigned long long>(my_count)) + my_count;
        if (done == rb->new_capacity) {
            ctx.subtask(DIMS<1>(resize_chunks(rb->old_capacity)),
                        CopySlotFunctor<Key, Value, EmptyKey>{rb});
        }
        ctx.kill_task();
        return wrap(0u);
    }
};

// ─── CopySlotFunctor ─────────────────────────────────────────────────────────

/**
 * @brief One task per old-table slot.  Copies the occupied entry (if any) into
 *        the new table using the same double-hash probe sequence.
 *
 *        The last completing thread (copy_done reaches old_capacity) commits:
 *          1. publishes new_keys / new_values / new_capacity to ht,
 *          2. __threadfence() so any subsequent load_acquire(resize_state)==0 sees them,
 *          3. atomicExch(resize_state, 0) — release,
 *          4. frees old arrays and the ResizeBuffer,
 *          5. re-queues the pending (key, value) as a fresh InsertFunctor subtask.
 */
template<typename Key, typename Value, Key EmptyKey>
struct CopySlotFunctor {
    using HT = DynamicHashTable<Key, Value, EmptyKey>;
    using RB = ResizeBuffer<Key, Value, EmptyKey>;
    RB* rb;

    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx) const {
        HT*      ht       = rb->ht;
        uint64_t chunk_id = ctx.get_task_id();
        uint64_t start    = chunk_id * RESIZE_CHUNK;
        uint64_t end      = start + RESIZE_CHUNK;
        if (end > rb->old_capacity) end = rb->old_capacity;

        for (uint64_t i = start; i < end; i++) {
            Key k = rb->old_keys[i];
            if (k != EmptyKey) {
                bool ok = HT::insert_into(rb->new_keys, rb->new_values,
                                          rb->new_capacity, ht->seed,
                                          k, rb->old_values[i]);
                andes_assert(ok,
                    "CopySlotFunctor: insert_into failed — new table undersized\n");
            }
        }

        uint64_t my_count = end - start;
        uint64_t done = atomicAdd(reinterpret_cast<unsigned long long*>(&rb->copy_done),
                                  static_cast<unsigned long long>(my_count)) + my_count;
        if (done == rb->old_capacity) {
            // All copy threads have finished; commit the new table atomically.
            ht->keys     = rb->new_keys;
            ht->values   = rb->new_values;
            ht->capacity = rb->new_capacity;
            // Fence ensures the above stores are globally visible before the
            // resize_state release below.  Any WaitFunctor that then observes
            // resize_state=0 via load_acquire is guaranteed to see the new pointers.
            __threadfence();
            atomicExch(&ht->resize_state, 0u);

            andes::global_free(rb->old_keys);
            andes::global_free(rb->old_values);

            // Copy pending key/value out of rb before freeing it.
            Key   pk = rb->pending_key;
            Value pv = rb->pending_value;
            andes::global_free(rb);

            ctx.subtask(InsertFunctor<Key, Value, EmptyKey>{ht}, pk, pv);
        }

        ctx.kill_task();
        return wrap(0u);
    }
};

// ─── AllocAndSpawnFunctor ─────────────────────────────────────────────────────

/**
 * @brief Single-threaded.  Allocates a ResizeBuffer and the new key/value arrays
 *        (2× the current capacity), then kicks off DIMS<1>(new_cap) InitSlotFunctor
 *        tasks to initialise the new arrays in parallel.
 */
template<typename Key, typename Value, Key EmptyKey>
struct AllocAndSpawnFunctor {
    using HT = DynamicHashTable<Key, Value, EmptyKey>;
    using RB = ResizeBuffer<Key, Value, EmptyKey>;
    HT*   ht;
    Key   key;
    Value value;

    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx) const {
        uint64_t old_cap = ht->capacity;
        andes_assert(old_cap <= (UINT64_MAX >> 1),
                     "AllocAndSpawnFunctor: capacity overflow on 2× resize\n");
        uint64_t new_cap = old_cap * 2;

        void* rb_mem = andes::global_malloc(sizeof(RB));
        andes_assert(rb_mem != nullptr, "AllocAndSpawnFunctor: ResizeBuffer alloc failed\n");
        RB* rb = new(rb_mem) RB();

        rb->ht            = ht;
        rb->new_capacity  = new_cap;
        rb->old_capacity  = old_cap;
        // Snapshot current pointers; they remain live until the finalizer swaps them.
        rb->old_keys      = ht->keys;
        rb->old_values    = ht->values;
        rb->init_done     = 0;
        rb->copy_done     = 0;
        rb->pending_key   = key;
        rb->pending_value = value;

        rb->new_keys   = static_cast<Key*>  (andes::global_malloc(new_cap * sizeof(Key)));
        rb->new_values = static_cast<Value*>(andes::global_malloc(new_cap * sizeof(Value)));
        andes_assert(rb->new_keys && rb->new_values,
                     "AllocAndSpawnFunctor: new-table array alloc failed\n");

        ctx.subtask(DIMS<1>(resize_chunks(new_cap)),
                    InitSlotFunctor<Key, Value, EmptyKey>{rb});

        ctx.kill_task();
        return wrap(0u);
    }
};

// ─── WaitFunctor ─────────────────────────────────────────────────────────────

/**
 * @brief Polls resize_state in a brief in-task spin (with __nanosleep backoff)
 *        instead of immediately re-queuing on every miss.  This dramatically
 *        reduces task-creation overhead when many waiters accumulate during a
 *        resize: instead of creating ~N tasks per polling cycle for N waiters,
 *        most waiters now observe IDLE within a single task lifetime.
 *
 *        Once IDLE (0): the load_acquire provides the acquire barrier paired
 *        with the finalizer's __threadfence() + atomicExch release, so all
 *        pointer/capacity writes are guaranteed visible; spawns InsertFunctor.
 */
template<typename Key, typename Value, Key EmptyKey>
struct WaitFunctor {
    using HT = DynamicHashTable<Key, Value, EmptyKey>;
    HT*   ht;
    Key   key;
    Value value;

    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx) const {
        // Tight spin: a few cheap reads usually catches the resize-finish; if
        // it doesn't, we re-queue another WaitFunctor and let the scheduler
        // come back to us.  Avoids per-key __nanosleep which serialises all
        // waiters on the wall clock.
        constexpr int SPINS = 32;
        for (int i = 0; i < SPINS; i++) {
            if (gpu_error::load_acquire(&ht->resize_state) == 0u) {
                ctx.subtask(InsertFunctor<Key, Value, EmptyKey>{ht}, key, value);
                ctx.kill_task();
                return wrap(0u);
            }
        }
        // Still resizing after the spin budget — re-queue another WaitFunctor.
        ctx.subtask(WaitFunctor{ht, key, value});
        ctx.kill_task();
        return wrap(0u);
    }
};

// ─── InsertFunctor ────────────────────────────────────────────────────────────

/**
 * @brief Main entry point for the .recurse() step.
 *
 * Receives (key, value) from the flow's initial submit() or from a subtask
 * spawned by WaitFunctor / CopySlotFunctor.
 *
 * On success: returns wrap(1u) → downstream transforms/reduces see it.
 * On failure: CAS-races for the resize role, spawns either AllocAndSpawnFunctor
 *             (winner) or WaitFunctor (loser), then kills itself.
 *
 * Example — inserting a batch of (key, value) pairs and counting successes:
 * @code
 *   using DHT = DynamicHashTable<uint64_t, float>;
 *   // Create the table from a <<<1,1>>> kernel: DHT* ht = DHT::create(initial_cap);
 *
 *   auto my_flow = flow(exec)
 *       .recurse(InsertFunctor<uint64_t, float>{ht})
 *       .reduce(MyCountReduce{});
 *   auto fin = my_flow.finalize_with_result();
 *   fin.submit(wrap(key, value));   // one submit per (key, value) pair
 *   exec->launch_tasks();
 * @endcode
 */
template<typename Key, typename Value,
         Key EmptyKey = static_cast<Key>(~static_cast<Key>(0))>
struct InsertFunctor {
    using HT = DynamicHashTable<Key, Value, EmptyKey>;
    HT* ht;

    template<typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, Key key, Value value) const {
        if (ht->try_insert(key, value)) {
            return wrap(1u);
        }

        // Table is full.  Race to claim the resize.
        uint32_t old = atomicCAS(&ht->resize_state, 0u, 1u);
        if (old == 0u) {
            ctx.subtask(AllocAndSpawnFunctor<Key, Value, EmptyKey>{ht, key, value});
        } else {
            ctx.subtask(WaitFunctor<Key, Value, EmptyKey>{ht, key, value});
        }
        ctx.kill_task();
        return wrap(0u);
    }
};

}  // namespace andes
