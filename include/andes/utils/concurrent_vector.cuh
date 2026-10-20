// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file concurrent_vector.cuh
 * @brief Thread-safe dynamic vector for GPU
 * 
 * Provides a lock-free concurrent vector with exponentially growing backing
 * arrays. Suitable for aggregation operations where multiple threads insert
 * elements concurrently.
 */

#ifndef ANDES_CONCURRENT_VECTOR_CUH
#include <andes/utils/andes_assert.cuh>
#define ANDES_CONCURRENT_VECTOR_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/warp_atomic.cuh>
// gpu_error/log.cuh is NOT included: Andes never uses the device log, and its
// non-template host helpers instantiate ~12k PTX lines of log-vector kernels
// in every translation unit. Include only what Andes uses from that chain.
#include <gallatin/allocators/alloc_utils.cuh>
#include <gallatin/allocators/global_allocator.cuh>
#include <gpu_error/global_alloc_singleton.cuh>
#include <gpu_error/gpu_singleton.cuh>
#include <string>

namespace andes {

/// Helper to count bits in a number
constexpr uint32_t numberOfBits(uint64_t x) {
    uint32_t count = 0;
    while (x > 0) {
        x >>= 1;
        count++;
    }
    return count;
}

/**
 * @brief Thread-safe concurrent vector for GPU
 * 
 * Lock-free vector with exponentially growing backing arrays. Multiple threads
 * can safely insert elements concurrently using push_back().
 * 
 * @tparam T Element type
 * @tparam min_items Minimum capacity (default 64)
 * @tparam max_items Maximum capacity (default 1048576)
 * 
 * @code
 * ConcurrentVector<int> vec;
 * vec.init();
 * 
 * // Multiple threads can safely insert
 * vec.push_back(42);
 * 
 * // Get final size
 * uint64_t count = vec.size();
 * @endcode
 */
template <typename T, uint64_t min_items = 64, uint64_t max_items = (1ull << 26)>
struct ConcurrentVector {
    using my_type = ConcurrentVector<T, min_items, max_items>;
    
    static constexpr uint32_t n_directory = (numberOfBits(max_items-1) + 1 - numberOfBits(min_items-1));
    static constexpr uint32_t min_bits = numberOfBits(min_items-1) + 1;
    
    T* directory[n_directory];  ///< Directory of backing arrays
    uint64_t locks;             ///< Lock bits for directory entries
    uint64_t size_;              ///< Current size
    uint64_t finalized;         ///< Finalization flag
    
    /**
     * @brief Initialize the vector
     * 
     * Must be called before first use. Allocates initial backing array.
     */
    __device__ void init() {
        size_ = 0;
        locks = 0;
        finalized = 0;
        
        for (uint32_t i = 0; i < n_directory; i++) {
            directory[i] = nullptr;
        }
        
        __threadfence();
        add_new_backing(0);
    }
    
    /**
     * @brief Try to claim finalization rights
     * 
     * @return true if this thread claimed finalization, false otherwise
     */
    __device__ bool try_finalize() {
        return atomicCAS((unsigned long long*)&finalized, 0ULL, 1ULL) == 0ULL;
    }

    /**
     * @brief Free all allocated memory
     */
    __device__ void release(){
        for (uint32_t i = 0; i < n_directory; i++) {
            if (directory[i] != nullptr){
                global_free(directory[i]);
            }
        }
    }

    template <typename Context>
    __device__ void release_deferred(Context & ctx){
        for (uint32_t i = 0; i < n_directory; i++) {
            if (directory[i] != nullptr){
                ctx.defer_free(directory[i]);
            }
        }
    }
    
    /**
     * @brief Add a new backing array at directory index
     * 
     * @param directory_index Index in directory
     * @return true if successfully added, false if already exists
     */
    __device__ bool add_new_backing(uint32_t directory_index) {
        uint64_t bit_mask = (1ULL << directory_index);
        if (atomicOr((unsigned long long int*)&locks, bit_mask) & bit_mask) {
            return false;
        }
        
        uint64_t new_size = min_items << (directory_index - 1);
        if (directory_index <= 1) {
            new_size = min_items;
        }
        
        T* new_backing = (T*)global_malloc(sizeof(T) * new_size);

        andes_assert(new_backing != nullptr, "Bad allocation on directory\n");
        
        unsigned long long int old = atomicCAS((unsigned long long int*)&directory[directory_index], 0ULL, (unsigned long long int)new_backing);
        
        __threadfence();
        andes_assert(old == 0ULL, "directory ", directory_index, " already set\n");
        
        return true;
    }
    
    __device__ uint64_t get_directory_index(uint64_t item_index) {
        uint64_t index = 0;
        uint64_t items_covered = min_items;
        
        while (true) {
            if (item_index < items_covered) {
                return index;
            }
            index += 1;
            items_covered = items_covered << 1;
        }
    }
    
    __device__ uint64_t get_local_position(uint64_t clipped_hash, uint64_t index) {
        if (index == 0) return clipped_hash;
        if (index == 1) return clipped_hash - min_items;
        
        // Total items before level index = min_items * 2^(index-1)
        uint64_t items_before = min_items << (index - 1);
        uint64_t result = clipped_hash - items_before;
        
        // Verify result is within bounds for this directory
        andes_assert(result < (min_items << (index - 1)), "local_position ", result, " larger than dir_size ", (min_items << (index - 1)), " for index ", index, "\n");
        
        return result;
    }
    
    __device__ uint64_t push_back(const T& item) {
#ifdef ANDES_WARP_AGG_APPEND
        // OpenCilk-reducer style: the warp coalesces its concurrent appends
        // into ONE atomicAdd on size_, each lane getting a unique slot
        // (base + intra-warp rank). Collapses up to 32 serialized atomics
        // on the single size_ counter into one.
        uint64_t my_index =
            andes::warp_coalesced_atomic_add_u64((unsigned long long*)&size_, 1ULL);
#else
        uint64_t my_index = atomicAdd((unsigned long long int*)&size_, 1ULL);
#endif

        if (my_index >= max_items) return ~0ULL;

        uint64_t directory_index = get_directory_index(my_index);
        if (directory_index >= n_directory) return ~0ULL;

        uint64_t local_index = get_local_position(my_index, directory_index);

        T* global_read_directory = directory[directory_index];

        if (global_read_directory == nullptr) {
            add_new_backing(directory_index);

            while (global_read_directory == nullptr) {
                __threadfence();
                global_read_directory = (T*) atomicAdd((unsigned long long int *)&directory[directory_index],0ULL);
            }
        }

        global_read_directory[local_index] = item;
        return my_index;
    }

    /**
     * @brief Bulk-initialise from a known-size source buffer.
     *
     * Replaces a `for (i in 0..n) push_back(src[i])` loop with a single
     * pass that:
     *   - allocates the exact directory backings needed for `n` elements,
     *   - copies the source into each backing's slice in a tight inner
     *     loop (no per-element atomicAdd on size_, no per-element
     *     directory navigation),
     *   - sets size_ = n.
     *
     * Caller contract:
     *   - Must have just `init()`-ed this CV (or be replacing an empty
     *     one) — bulk_init does not handle merging with existing data.
     *   - Single-threaded: no concurrent push_back / bulk_init.
     *
     * Returns the number of elements copied (== `n`, or `max_items` if
     * truncated).
     */
    __device__ uint64_t bulk_init(const T* src, uint64_t n) {
        if (n == 0) return 0;
        if (n > max_items) n = max_items;

        uint64_t items_done = 0;
        uint32_t k = 0;
        while (items_done < n && k < n_directory) {
            uint64_t dir_capacity = (k <= 1) ? min_items : (min_items << (k - 1));
            uint64_t items_in_dir = n - items_done;
            if (items_in_dir > dir_capacity) items_in_dir = dir_capacity;

            // Mark directory k allocated. init() pre-marked directory 0 + 1
            // (the lock bit + add_new_backing for index 0). For k=0, the
            // backing is already there. For k>=1, allocate now if not done.
            T* backing = directory[k];
            if (backing == nullptr) {
                void* mem = global_malloc(sizeof(T) * dir_capacity);
                andes_assert(mem != nullptr,
                             "ConcurrentVector::bulk_init: directory backing alloc failed (k=", k,
                             ", size=", dir_capacity, ")\n");
                backing = static_cast<T*>(mem);
                directory[k] = backing;
                // Lock bit (matches add_new_backing) for ownership bookkeeping.
                const uint64_t bit_mask = (1ULL << k);
                locks |= bit_mask;
            }

            // Tight inner copy. Compiler vectorises this for trivially-
            // copyable T.
            const T* src_slice = src + items_done;
            for (uint64_t i = 0; i < items_in_dir; ++i) {
                backing[i] = src_slice[i];
            }

            items_done += items_in_dir;
            ++k;
        }

        size_ = items_done;
        __threadfence();
        return items_done;
    }
    
    __device__ T& operator[](uint64_t my_index) {
        uint64_t directory_index = get_directory_index(my_index);
        uint64_t local_index = get_local_position(my_index, directory_index);
        return directory[directory_index][local_index];
    }
    
    __device__ uint64_t size() const {
        return size_;
    }
};

} // namespace andes

#endif // ANDES_CONCURRENT_VECTOR_CUH
