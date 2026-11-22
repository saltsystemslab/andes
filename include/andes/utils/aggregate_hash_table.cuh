// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file aggregate_hash_table.cuh
 * @brief Custom double-hashing table for aggregate_by_key, with on-device resize.
 *
 * Stores key -> ValueVector*. The table grows automatically when the load factor
 * is exceeded, so set_table_size() is only an initial hint, not a hard cap:
 * inserting more distinct keys than the initial capacity no longer silently
 * drops them.
 *
 * Concurrency model (reader-writer): every insert_or_append registers as an
 * "active prober" while it touches `table`. When the load factor trips, a single
 * CAS-winner performs the resize: it blocks new probers (resize_state=1), waits
 * for in-flight probers to drain (active_probers==0 — so the table it rehashes
 * from is quiescent and every claimed slot is visible), allocates + initialises a
 * 2x table, rehashes (moving only the key + ValueVector* pointer — the value
 * vectors themselves never move), republishes table/capacity, frees the old
 * array, and releases the lock. Because aggregate_by_key inserts synchronously
 * (the insert task doesn't complete until its value lands), all resizes finish
 * before the downstream stage reads the table.
 */

#pragma once

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <andes/utils/concurrent_vector.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/andes_assert.cuh>
#include <gpu_error/atomics.cuh>
#include <gpu_error/loads.cuh>

namespace andes {

/**
 * @brief Double-hashing table for aggregate_by_key (auto-resizing).
 */
template<typename Key, typename Value, Key EmptyKey = static_cast<Key>(0xFFFFFFFFFFFFFFFFULL)>
struct AggregateHashTable {
    using ValueVector = ConcurrentVector<Value, 64, 1048576>;

    // Resize when n_occupied / capacity >= LOAD_NUM / LOAD_DEN (75%).
    static constexpr uint64_t LOAD_NUM = 3;
    static constexpr uint64_t LOAD_DEN = 4;

    struct Entry {
        Key key;
        ValueVector* values;
    };

    Entry* table;
    uint64_t capacity;
    uint64_t seed;
    uint64_t n_occupied;      ///< distinct keys inserted (atomic); drives resize
    uint32_t resize_state;    ///< 0 = idle, 1 = a resize is in progress
    uint32_t active_probers;  ///< in-flight insert_or_append calls touching `table`

    __device__ static AggregateHashTable* create(uint64_t num_keys, uint64_t seed = 42) {
        // 110% + 1 overhead, rounded up to a power of two. Double-hashing covers
        // every slot only when gcd(stride, capacity) == 1; with a pow2 capacity and
        // the ODD stride from hash2_cap that always holds, so a resize can never
        // exhaust its probe on a table that still has room. (Even capacities + an
        // even stride visited only a fraction of the slots, so rehash_insert could
        // silently drop a key — the flaky LargeNRehashGrowth off-by-one.)
        uint64_t cap = num_keys + num_keys / 10 + 1;
        if (cap < 2) cap = 2;
        { uint64_t p2 = 2; while (p2 < cap) p2 <<= 1; cap = p2; }

        void* table_mem = andes::global_malloc(sizeof(AggregateHashTable));
        AggregateHashTable* ht = new(table_mem) AggregateHashTable();
        ht->capacity       = cap;
        ht->seed           = seed;
        ht->n_occupied     = 0;
        ht->resize_state   = 0;
        ht->active_probers = 0;

        void* entries_mem = andes::global_malloc(cap * sizeof(Entry));
        ht->table = static_cast<Entry*>(entries_mem);

        return ht;
    }

    __device__ void init_slot(uint64_t idx) {
        if (idx < capacity) {
            table[idx].key = EmptyKey;
            table[idx].values = nullptr;
        }
    }

    // Capacity-parameterised hashing so a prober can hash against the snapshot it
    // took under the reader lock (the member `capacity` may change out from under
    // a plain read only across a resize, which probers are excluded from).
    __device__ uint64_t hash1_cap(const Key& key, uint64_t cap) const {
        uint64_t h = key ^ seed;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return h % cap;
    }

    __device__ uint64_t hash2_cap(const Key& key, uint64_t cap) const {
        uint64_t h = key ^ (seed + 1);
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        // ODD stride in [1, cap-1]; with a power-of-two capacity this is always
        // coprime with cap, so the probe sequence visits every slot (see create()).
        return ((h % (cap >> 1)) << 1) | 1ULL;
    }

    __device__ uint64_t hash1(const Key& key) const { return hash1_cap(key, capacity); }
    __device__ uint64_t hash2(const Key& key) const { return hash2_cap(key, capacity); }

    // Spin-wait polls use atomic RMWs, not plain/acquire loads: a load-polling
    // waiter in the same warp as the owner can starve it (intra-warp hang).
    __device__ static unsigned int poll_u32(unsigned int* p) { return atomicOr(p, 0u); }

    // Spin until a slot's just-claimed value vector becomes visible.
    __device__ ValueVector* spin_get_vec(ValueVector** slot) const {
        ValueVector* vec = gpu_error::load_acquire(slot);
        while (vec == nullptr) {
            __nanosleep(64);
            vec = reinterpret_cast<ValueVector*>(
                atomicOr(reinterpret_cast<unsigned long long*>(slot), 0ull));
        }
        __threadfence();   // acquire: the vector's contents published before the slot
        return vec;
    }

    __device__ void insert_or_append(const Key& key, const Value& value) {
        while (true) {
            // 1. Don't start while a resize is in progress.
            while (poll_u32(&resize_state) != 0u) { __nanosleep(64); }
            __threadfence();

            // 2. Register as an active prober, then re-check: a resize may have
            //    started between the wait above and our increment. The fence
            //    orders our increment before the resize_state read so the resize
            //    winner cannot both set resize_state=1 and miss our increment.
            atomicAdd(&active_probers, 1u);
            __threadfence();
            if (gpu_error::load_acquire(&resize_state) != 0u) {
                atomicSub(&active_probers, 1u);
                continue;  // back off and retry
            }

            // 3. Snapshot table + capacity. Stable while we hold prober
            //    registration (the winner waits for active_probers==0 before it
            //    touches either).
            Entry*   t   = table;
            uint64_t cap = capacity;

            // 4. Proactive resize once we're over the load factor.
            if (n_occupied * LOAD_DEN >= cap * LOAD_NUM) {
                atomicSub(&active_probers, 1u);
                try_resize(cap);
                continue;
            }

            // 5. Probe + insert/append into the snapshot (t, cap).
            uint64_t idx    = hash1_cap(key, cap);
            uint64_t stride = hash2_cap(key, cap);
            bool done = false;
            for (uint64_t probe = 0; probe < cap; probe++) {
                Key current_key = t[idx].key;

                if (current_key == key) {
                    spin_get_vec(&t[idx].values)->push_back(value);
                    done = true;
                    break;
                }

                if (current_key == EmptyKey) {
                    Key old = gpu_error::typed_atomic_cas(&t[idx].key, EmptyKey, key);
                    if (old == EmptyKey) {
                        void* vec_mem = andes::global_malloc(sizeof(ValueVector));
                        ValueVector* vec = new(vec_mem) ValueVector();
                        vec->init();
                        __threadfence();
                        vec->push_back(value);
                        gpu_error::store_release(&t[idx].values, vec);
                        atomicAdd(reinterpret_cast<unsigned long long*>(&n_occupied), 1ULL);
                        done = true;
                        break;
                    } else if (old == key) {
                        spin_get_vec(&t[idx].values)->push_back(value);
                        done = true;
                        break;
                    }
                }

                idx = (idx + stride) % cap;
            }

            // Publish all our writes before unregistering, so the resize winner
            // (which waits for active_probers==0) sees any slot we just claimed.
            __threadfence();
            atomicSub(&active_probers, 1u);

            if (done) return;

            // 6. No free slot found (table full) — grow and retry.
            try_resize(cap);
        }
    }

    // Insert (key, vec) into a fresh, single-threaded target array during resize.
    // No CAS/contention: only the resize winner touches `nt`, and each source key
    // is unique.
    __device__ void rehash_insert(Entry* nt, uint64_t ncap, Key k, ValueVector* vec) const {
        uint64_t idx    = hash1_cap(k, ncap);
        uint64_t stride = hash2_cap(k, ncap);
        for (uint64_t p = 0; p < ncap; p++) {
            if (nt[idx].key == EmptyKey) {
                nt[idx].key    = k;
                nt[idx].values = vec;
                return;
            }
            idx = (idx + stride) % ncap;
        }
        andes_assert(false,
                     "AggregateHashTable rehash_insert: no empty slot in a 2x table "
                     "(double-hash coverage bug — stride not coprime with capacity?)\n");
    }

    __device__ void try_resize(uint64_t observed_cap) {
        // Elect a single resize winner; losers wait it out and let the caller retry.
        if (atomicCAS(&resize_state, 0u, 1u) != 0u) {
            while (poll_u32(&resize_state) != 0u) { __nanosleep(64); }
            __threadfence();
            return;
        }
        // Someone already grew the table past what we observed — nothing to do.
        if (capacity > observed_cap) {
            atomicExch(&resize_state, 0u);
            return;
        }

        // Order our resize_state=1 before reading active_probers so we can't miss
        // a prober that already registered against the current table.
        __threadfence();
        while (poll_u32(&active_probers) != 0u) { __nanosleep(64); }
        __threadfence();

        // Now quiescent: no prober is touching `table`. Build the new array.
        Entry*   old_t   = table;
        uint64_t old_cap = capacity;
        uint64_t new_cap = old_cap * 2;

        Entry* new_t = static_cast<Entry*>(andes::global_malloc(new_cap * sizeof(Entry)));
        andes_assert(new_t != nullptr, "AggregateHashTable resize: alloc failed\n");
        for (uint64_t i = 0; i < new_cap; i++) {
            new_t[i].key    = EmptyKey;
            new_t[i].values = nullptr;
        }
        for (uint64_t i = 0; i < old_cap; i++) {
            if (old_t[i].key != EmptyKey) {
                rehash_insert(new_t, new_cap, old_t[i].key, old_t[i].values);
            }
        }

        // Publish table, then capacity; the atomicExch(resize_state,0) below is the
        // release that lets the next prober's acquire-load observe both.
        gpu_error::store_release(&table, new_t);
        capacity = new_cap;
        __threadfence();

        andes::global_free(old_t);  // safe: no probers, new probers still blocked
        atomicExch(&resize_state, 0u);
    }

    __device__ ValueVector* get(const Key& key) const {
        uint64_t idx = hash1(key);
        uint64_t stride = hash2(key);

        for (uint64_t probe = 0; probe < capacity; probe++) {
            Key current_key = table[idx].key;

            if (current_key == key) {
                return table[idx].values;
            }

            if (current_key == EmptyKey) {
                return nullptr;
            }

            idx = (idx + stride) % capacity;
        }

        return nullptr;
    }

    __device__ bool is_index_filled(uint64_t idx) const {
        return idx < capacity && table[idx].key != EmptyKey;
    }

    __device__ CudaTuple<Key, ValueVector*> get_by_index(uint64_t idx) const {
        return wrap(table[idx].key, table[idx].values);
    }

    __device__ void release(){

        if (table != nullptr) andes::global_free(table);
    }

    template <typename Context>
    __device__ void release_deferred(Context & ctx){

        if (table != nullptr){
            ctx.defer_free(table);
        }

    }
};

} // namespace andes
