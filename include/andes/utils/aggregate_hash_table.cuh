// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file aggregate_hash_table.cuh
 * @brief Custom double hashing table for aggregate_by_key
 */

#pragma once

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <andes/utils/concurrent_vector.cuh>
#include <andes/utils/global_allocator.cuh>
#include <gpu_error/atomics.cuh>
#include <gpu_error/loads.cuh>

namespace andes {

/**
 * @brief Double hashing table for aggregate_by_key
 */
template<typename Key, typename Value, Key EmptyKey = static_cast<Key>(0xFFFFFFFFFFFFFFFFULL)>
struct AggregateHashTable {
    using ValueVector = ConcurrentVector<Value, 64, 1048576>;
    
    struct Entry {
        Key key;
        ValueVector* values;
    };
    
    Entry* table;
    uint64_t capacity;
    uint64_t seed;
    
    __device__ static AggregateHashTable* create(uint64_t num_keys, uint64_t seed = 42) {
        // 110% + 1 overhead for hash table efficiency
        uint64_t cap = num_keys + num_keys / 10 + 1;
        
        void* table_mem = andes::global_malloc(sizeof(AggregateHashTable));
        AggregateHashTable* ht = new(table_mem) AggregateHashTable();
        ht->capacity = cap;
        ht->seed = seed;
        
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
    
    __device__ uint64_t hash1(const Key& key) const {
        uint64_t h = key ^ seed;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdULL;
        h ^= h >> 33;
        return h % capacity;
    }
    
    __device__ uint64_t hash2(const Key& key) const {
        uint64_t h = key ^ (seed + 1);
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ULL;
        h ^= h >> 33;
        return (h % (capacity - 1)) + 1;
    }
    
    __device__ void insert_or_append(const Key& key, const Value& value) {
        uint64_t idx = hash1(key);
        uint64_t stride = hash2(key);
        
        for (uint64_t probe = 0; probe < capacity; probe++) {
            Key current_key = table[idx].key;
            
            if (current_key == key) {
                // Key exists - spin (with backoff) until publisher's vec is visible.
                // The publisher CAS-claimed the key BEFORE allocating + publishing the
                // vec, so this slot can have key set but values still nullptr for a
                // brief window. __nanosleep gives the scheduler a chance to run the
                // publisher when it's on a different warp/CTA.
                ValueVector* vec = gpu_error::load_acquire(&table[idx].values);
                while (vec == nullptr) {
                    __nanosleep(64);
                    vec = gpu_error::load_acquire(&table[idx].values);
                }
                vec->push_back(value);
                return;
            }
            
            if (current_key == EmptyKey) {
                Key old = gpu_error::typed_atomic_cas(&table[idx].key, EmptyKey, key);
                
                if (old == EmptyKey) {
                    // We claimed it - allocate vector, push, then publish
                    void* vec_mem = andes::global_malloc(sizeof(ValueVector));
                    ValueVector* vec = new(vec_mem) ValueVector();
                    vec->init();
                    __threadfence();
                    vec->push_back(value);
                    gpu_error::store_release(&table[idx].values, vec);
                    __threadfence();
                    return;
                } else if (old == key) {
                    // CAS lost: someone else won this slot with our key. Spin (with
                    // backoff) until their vec is visible, then push our value.
                    ValueVector* vec = gpu_error::load_acquire(&table[idx].values);
                    while (vec == nullptr) {
                        __nanosleep(64);
                        vec = gpu_error::load_acquire(&table[idx].values);
                    }
                    vec->push_back(value);
                    return;
                }
            }
            
            idx = (idx + stride) % capacity;
        }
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
