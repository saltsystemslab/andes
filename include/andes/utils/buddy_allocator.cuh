// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file buddy_allocator.cuh
 * @brief Device-side buddy allocator (toy implementation for benchmarking)
 *
 * A simple power-of-two buddy allocator callable from GPU threads.
 * Enable with -DANDES_USE_BUDDY_ALLOCATOR to replace Gallatin.
 *
 * Stores allocation size in a header so free() doesn't need a size argument.
 * Uses per-level spinlocks — NOT production quality, will serialize under
 * heavy contention at the same size class.
 */

#ifndef ANDES_BUDDY_ALLOCATOR
#define ANDES_BUDDY_ALLOCATOR

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>

namespace andes {

static constexpr uint32_t BUDDY_MIN_ORDER = 5;  // min block = 32 bytes
static constexpr uint64_t BUDDY_HEADER_SIZE = 16; // store alloc size before returned ptr (aligned)

struct BuddyAllocator {

    char* pool;
    uint64_t pool_size;
    uint32_t max_order;
    uint32_t num_levels;
    uint32_t** free_bits;  // per-level bitsets on device
    int* level_locks;      // per-level spinlocks

    // ---- helpers ----

    __device__ static uint32_t log2_ceil(uint64_t n) {
        if (n <= 1) return 0;
        uint32_t r = 0; n--;
        while (n > 0) { n >>= 1; r++; }
        return r;
    }

    __device__ uint32_t order_for_size(uint64_t bytes) const {
        uint32_t o = log2_ceil(bytes);
        return o < BUDDY_MIN_ORDER ? 0 : o - BUDDY_MIN_ORDER;
    }

    __device__ uint64_t blocks_at_level(uint32_t level) const {
        return 1ULL << (max_order - BUDDY_MIN_ORDER - level);
    }

    __device__ uint64_t block_size_at_level(uint32_t level) const {
        return 1ULL << (level + BUDDY_MIN_ORDER);
    }

    __device__ bool test_bit(uint32_t level, uint64_t idx) const {
        return (free_bits[level][idx / 32] >> (idx % 32)) & 1u;
    }
    __device__ void set_bit(uint32_t level, uint64_t idx) {
        atomicOr(&free_bits[level][idx / 32], 1u << (idx % 32));
    }
    __device__ void clear_bit(uint32_t level, uint64_t idx) {
        atomicAnd(&free_bits[level][idx / 32], ~(1u << (idx % 32)));
    }

    __device__ void lock(uint32_t level) {
        while (atomicCAS(&level_locks[level], 0, 1) != 0) {}
        __threadfence();
    }
    __device__ void unlock(uint32_t level) {
        __threadfence();
        atomicExch(&level_locks[level], 0);
    }

    __device__ int64_t find_free_block(uint32_t level) {
        lock(level);
        uint64_t n = blocks_at_level(level);
        uint64_t words = (n + 31) / 32;
        for (uint64_t w = 0; w < words; w++) {
            uint32_t word = free_bits[level][w];
            if (word != 0) {
                uint32_t bit = __ffs(word) - 1;
                uint64_t idx = w * 32 + bit;
                if (idx < n) {
                    clear_bit(level, idx);
                    unlock(level);
                    return (int64_t)idx;
                }
            }
        }
        unlock(level);

        if (level + 1 >= num_levels) return -1;
        int64_t parent = find_free_block(level + 1);
        if (parent < 0) return -1;

        // Split: give back child1, return child0
        uint64_t child0 = (uint64_t)parent * 2;
        uint64_t child1 = child0 + 1;
        lock(level);
        set_bit(level, child1);
        unlock(level);
        return (int64_t)child0;
    }

    // ---- public device API ----

    __device__ void* malloc(uint64_t num_bytes) {
        if (num_bytes == 0) return nullptr;

        // Add header to store the requested size so free() can recover it
        uint64_t total = num_bytes + BUDDY_HEADER_SIZE;
        uint32_t level = order_for_size(total);
        if (level >= num_levels) return nullptr;

        int64_t idx = find_free_block(level);
        if (idx < 0) return nullptr;

        char* block = pool + (uint64_t)idx * block_size_at_level(level);
        // Write the total allocation size in the header
        *((uint64_t*)block) = total;
        return block + BUDDY_HEADER_SIZE;
    }

    __device__ void free(void* ptr) {
        if (!ptr) return;
        char* block = (char*)ptr - BUDDY_HEADER_SIZE;
        uint64_t total = *((uint64_t*)block);
        uint32_t level = order_for_size(total);
        uint64_t offset = (uint64_t)(block - pool);
        uint64_t idx = offset / block_size_at_level(level);

        // Coalesce with buddy
        while (level + 1 < num_levels) {
            uint64_t buddy = idx ^ 1ULL;
            lock(level);
            if (test_bit(level, buddy)) {
                clear_bit(level, buddy);
                unlock(level);
                idx >>= 1;
                level++;
            } else {
                set_bit(level, idx);
                unlock(level);
                return;
            }
        }
        lock(level);
        set_bit(level, idx);
        unlock(level);
    }

    // ---- host setup / teardown ----

    static __host__ BuddyAllocator* generate_on_device(uint64_t num_bytes, bool print_info = false) {
        // Round up to power of 2
        uint64_t actual = 1;
        while (actual < num_bytes) actual <<= 1;

        uint32_t max_ord = 0;
        { uint64_t tmp = actual; while (tmp > 1) { tmp >>= 1; max_ord++; } }
        if (max_ord < BUDDY_MIN_ORDER) max_ord = BUDDY_MIN_ORDER;
        uint32_t n_levels = max_ord - BUDDY_MIN_ORDER + 1;

        char* d_pool;
        cudaMalloc(&d_pool, actual);

        // Per-level free bitsets
        uint32_t** h_fb = new uint32_t*[n_levels];
        for (uint32_t l = 0; l < n_levels; l++) {
            uint64_t nblk = 1ULL << (max_ord - BUDDY_MIN_ORDER - l);
            uint64_t words = (nblk + 31) / 32;
            cudaMalloc(&h_fb[l], words * sizeof(uint32_t));
            cudaMemset(h_fb[l], 0, words * sizeof(uint32_t));
        }
        // Top-level block starts free
        uint32_t one = 1u;
        cudaMemcpy(h_fb[n_levels - 1], &one, sizeof(uint32_t), cudaMemcpyHostToDevice);

        uint32_t** d_fb;
        cudaMalloc(&d_fb, n_levels * sizeof(uint32_t*));
        cudaMemcpy(d_fb, h_fb, n_levels * sizeof(uint32_t*), cudaMemcpyHostToDevice);

        int* d_locks;
        cudaMalloc(&d_locks, n_levels * sizeof(int));
        cudaMemset(d_locks, 0, n_levels * sizeof(int));

        BuddyAllocator h_alloc{};
        h_alloc.pool = d_pool;
        h_alloc.pool_size = actual;
        h_alloc.max_order = max_ord;
        h_alloc.num_levels = n_levels;
        h_alloc.free_bits = d_fb;
        h_alloc.level_locks = d_locks;

        BuddyAllocator* d_alloc;
        cudaMalloc(&d_alloc, sizeof(BuddyAllocator));
        cudaMemcpy(d_alloc, &h_alloc, sizeof(BuddyAllocator), cudaMemcpyHostToDevice);

        if (print_info) {
            printf("BuddyAllocator: pool=%llu bytes, %u levels (min_block=%u bytes)\n",
                   (unsigned long long)actual, n_levels, 1u << BUDDY_MIN_ORDER);
        }

        delete[] h_fb;
        return d_alloc;
    }

    static __host__ void free_on_device(BuddyAllocator* d_alloc) {
        BuddyAllocator h;
        cudaMemcpy(&h, d_alloc, sizeof(BuddyAllocator), cudaMemcpyDeviceToHost);

        uint32_t** h_fb = new uint32_t*[h.num_levels];
        cudaMemcpy(h_fb, h.free_bits, h.num_levels * sizeof(uint32_t*), cudaMemcpyDeviceToHost);
        for (uint32_t l = 0; l < h.num_levels; l++) cudaFree(h_fb[l]);
        delete[] h_fb;

        cudaFree(h.free_bits);
        cudaFree(h.level_locks);
        cudaFree(h.pool);
        cudaFree(d_alloc);
    }
};

}  // namespace andes

#endif  // ANDES_BUDDY_ALLOCATOR
