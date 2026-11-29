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
#include <type_traits>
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
 * Appends are warp-aggregated: the active lanes of a warp that push to the
 * same vector reserve their slots with one atomicAdd (grouped by vector
 * address, so lanes pushing to different vectors are fine). Backing arrays
 * grow ahead: reaching the middle of level k allocates level k+1.
 *
 * size() is the number of RESERVED slots; a slot may not be written yet while
 * other threads are still appending, so size()/operator[] are only safe to
 * read once all appends have finished (e.g. in a later flow stage). For reads
 * concurrent with appends, instantiate with Published = true and use
 * push_back_published() + published_size() / try_read() / for_each_published():
 * every slot below published_size() has been written and is visible.
 *
 * @tparam T Element type
 * @tparam min_items Capacity of the first level (default 64)
 * @tparam max_items Maximum capacity (default 2^26)
 * @tparam Published Track a published prefix for concurrent readers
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
template <typename T, uint64_t min_items = 64, uint64_t max_items = (1ull << 26), bool Published = false>
struct ConcurrentVector {
    using my_type = ConcurrentVector<T, min_items, max_items, Published>;
    // Element type in member signatures. The flow type tracer can name (and
    // argument-dependent lookup can implicitly instantiate) ConcurrentVector<void>
    // for an aggregate whose element type is not yet known; `T&` would be
    // ill-formed there, so void maps to a placeholder that is never used.
    using elem_t = std::conditional_t<std::is_void_v<T>, unsigned char, T>;
    static_assert(min_items >= 1, "ConcurrentVector: min_items must be positive");
    
    static constexpr uint32_t n_directory = (numberOfBits(max_items-1) + 1 - numberOfBits(min_items-1));
    static constexpr uint32_t min_bits = numberOfBits(min_items-1) + 1;
    
    T* directory[n_directory];  ///< Directory of backing arrays
    uint64_t locks;             ///< Lock bits for directory entries
    uint64_t size_;              ///< Current size
    uint64_t finalized;         ///< Finalization flag
    uint64_t published_;        ///< Published prefix (Published = true only)
    
    /**
     * @brief Initialize the vector
     * 
     * Must be called before first use. Allocates initial backing array.
     */
    __device__ void init() {
        size_ = 0;
        locks = 0;
        finalized = 0;
        published_ = 0;
        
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
    
    // Level k holds slots [0, min) for k = 0 and [min << (k-1), min << k) for
    // k >= 1, so the level of slot i is the bit length of i / min_items.
    __device__ __forceinline__ uint64_t get_directory_index(uint64_t item_index) const {
        const uint64_t q = item_index / min_items;  // constant divisor: a multiply
        return q == 0 ? 0 : (uint64_t)(64 - __clzll((long long)q));
    }

    __device__ __forceinline__ uint64_t get_local_position(uint64_t item_index, uint64_t index) const {
        return index == 0 ? item_index : item_index - (min_items << (index - 1));
    }

    __device__ __forceinline__ static uint64_t level_capacity(uint64_t index) {
        return index <= 1 ? min_items : (min_items << (index - 1));
    }

    /// Allocate every level needed to hold `n` items (single thread).
    __device__ void reserve(uint64_t n) {
        if (n == 0) return;
        if (n > max_items) n = max_items;
        const uint64_t last = get_directory_index(n - 1);
        for (uint64_t k = 0; k <= last && k < n_directory; ++k)
            if (directory[k] == nullptr) add_new_backing((uint32_t)k);
    }

    /// Number of slots whose element is written and visible (Published only).
    __device__ uint64_t published_size() const {
        static_assert(Published, "published_size() needs ConcurrentVector<..., Published = true>");
        uint64_t n = atomicAdd((unsigned long long*)&published_, 0ULL);
        __threadfence();
        return n < max_items ? n : max_items;
    }

    /// Copies slot i into `out` if it is published; returns whether it was.
    __device__ bool try_read(uint64_t i, elem_t& out) const {
        if (i >= published_size()) return false;
        out = const_cast<my_type*>(this)->operator[](i);
        return true;
    }

    /// Calls fn(i, item) for every published slot in [from, published_size())
    /// and returns the new cursor (pass it back as `from` to resume).
    template <typename F>
    __device__ uint64_t for_each_published(uint64_t from, F&& fn) const {
        const uint64_t n = published_size();
        for (uint64_t i = from; i < n; ++i) fn(i, const_cast<my_type*>(this)->operator[](i));
        return n > from ? n : from;
    }

    __device__ uint64_t push_back(const elem_t& item) { return push_impl<false>(item); }

    /// Append and publish: once this returns, every slot up to and including
    /// this one is visible to published_size() / try_read() readers.
    __device__ uint64_t push_back_published(const elem_t& item) {
        static_assert(Published, "push_back_published() needs ConcurrentVector<..., Published = true>");
        return push_impl<true>(item);
    }

private:
    template <bool Publish>
    __device__ uint64_t push_impl(const elem_t& item) {
        // Warp-aggregated reservation, grouped by vector address.
        const uint32_t active = __activemask();
        const uint32_t peers = __match_any_sync(active, (unsigned long long)this);
        uint32_t lane;
        asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));
        const uint32_t leader = __ffs(peers) - 1;
        const uint32_t rank = __popc(peers & ((1u << lane) - 1u));
        const uint32_t count = __popc(peers);
        unsigned long long base = 0;
        if (lane == leader) base = atomicAdd((unsigned long long*)&size_, (unsigned long long)count);
        base = __shfl_sync(peers, base, leader);
        const uint64_t my_index = base + rank;

        bool stored = false;
        if (my_index < max_items) {
            const uint64_t directory_index = get_directory_index(my_index);
            if (directory_index < n_directory) {
                const uint64_t local_index = get_local_position(my_index, directory_index);
                // Grow ahead: the slot in the middle of level k allocates k+1.
                if (local_index == level_capacity(directory_index) / 2 &&
                    directory_index + 1 < n_directory &&
                    directory[directory_index + 1] == nullptr)
                    add_new_backing((uint32_t)directory_index + 1);
                T* backing = directory[directory_index];
                if (backing == nullptr) {
                    add_new_backing((uint32_t)directory_index);
                    while (backing == nullptr) {
                        __threadfence();
                        backing = (T*)atomicAdd((unsigned long long*)&directory[directory_index], 0ULL);
                    }
                }
                backing[local_index] = item;
                stored = true;
            }
        }

        if constexpr (Publish) {
            // Every lane's element is written and fenced before the leader
            // advances the published prefix past this group, in reservation
            // order (earlier groups are running: they reserved first).
            __threadfence();
            __syncwarp(peers);
            if (lane == leader) {
                unsigned ns = 32;
                while (atomicAdd((unsigned long long*)&published_, 0ULL) != base) {
                    __nanosleep(ns);
                    if (ns < 1024) ns <<= 1;
                }
                __threadfence();
                atomicExch((unsigned long long*)&published_, base + count);
            }
            __syncwarp(peers);
        }
        return stored ? my_index : ~0ULL;
    }

public:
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
        published_ = items_done;
        __threadfence();
        return items_done;
    }
    
    __device__ elem_t& operator[](uint64_t my_index) {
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
