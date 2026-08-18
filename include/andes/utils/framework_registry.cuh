// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file framework_registry.cuh
 * @brief Lifetime-tracked registry for framework-internal allocations
 *        (TaskPath, SubTaskPath, etc.) that have no per-task lifetime.
 *
 * These objects must outlive every task they spawn but have no natural
 * cleanup point on device. The registry collects them in a managed-memory
 * array as they're allocated; the executor's launch_tasks() drains the
 * registry at the start of each call (before any timer), freeing
 * everything left over from the previous flow.
 *
 * Hot path cost: one atomicAdd per TaskPath construction (rare). Zero
 * cost on the per-task path. Drain runs once per launch_tasks(), outside
 * the timed region.
 *
 * Lifetime contract:
 *   Anything pushed via register_framework_alloc() will be freed at the
 *   START of the next launch_tasks(), or by free_global_allocator() if
 *   there is no next launch. Therefore, any handle the user keeps across
 *   launch_tasks() calls (e.g. a FinalizedFlow held between runs) MUST
 *   NOT live in the registry.
 */

#ifndef ANDES_FRAMEWORK_REGISTRY_CUH
#define ANDES_FRAMEWORK_REGISTRY_CUH

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#include <gpu_error/gpu_singleton.cuh>

#ifndef ANDES_FRAMEWORK_REGISTRY_CAPACITY
#define ANDES_FRAMEWORK_REGISTRY_CAPACITY 65536
#endif

namespace andes {

struct FrameworkAllocRegistry {
    void** entries;
    unsigned long long capacity;
    unsigned long long count;
};

using framework_registry_singleton = gpu_error::gpu_singleton<FrameworkAllocRegistry*>;

__host__ inline void init_framework_registry(unsigned long long capacity = ANDES_FRAMEWORK_REGISTRY_CAPACITY) {
    FrameworkAllocRegistry* reg = framework_registry_singleton::read_instance();
    if (reg != nullptr) return;  // idempotent
    cudaMallocManaged(&reg, sizeof(FrameworkAllocRegistry));
    cudaMallocManaged(&reg->entries, sizeof(void*) * capacity);
    cudaMemset(reg->entries, 0, sizeof(void*) * capacity);
    reg->capacity = capacity;
    reg->count = 0;
    framework_registry_singleton::write_instance(reg);
}

// Sentinel: returned by register_framework_alloc when the registry is
// unavailable or the entry didn't fit. Anyone that holds a slot index
// should compare against this before using it.
static constexpr unsigned long long ANDES_FRAMEWORK_NO_SLOT = ~0ULL;

/**
 * @brief Record a framework-internal allocation for later cleanup.
 *
 * Returns the slot index the allocation occupies. Callers that may want to
 * free the allocation eagerly (before the next drain) should remember this
 * slot and CAS-clear it to nullptr before freeing — otherwise the drain
 * will double-free.
 *
 * Cheap (one atomicAdd + one store). Safe to call even before registry init.
 */
__device__ inline unsigned long long register_framework_alloc(void* ptr) {
    if (ptr == nullptr) return ANDES_FRAMEWORK_NO_SLOT;
    FrameworkAllocRegistry* reg = framework_registry_singleton::instance();
    if (reg == nullptr) return ANDES_FRAMEWORK_NO_SLOT;
    unsigned long long idx = atomicAdd(&reg->count, 1ULL);
    if (idx >= reg->capacity) {
        printf("[andes] framework registry overflow at %p (count=%llu cap=%llu) — "
               "bump ANDES_FRAMEWORK_REGISTRY_CAPACITY\n",
               ptr, idx, reg->capacity);
        return ANDES_FRAMEWORK_NO_SLOT;
    }
    reg->entries[idx] = ptr;
    return idx;
}

/**
 * @brief Try to claim a registered allocation for eager free.
 *
 * Atomically CAS-clears the slot from `expected_ptr` to nullptr. Returns
 * true if the caller now owns the allocation and may free it; false if
 * another path (typically the drain) already cleared the slot, in which
 * case the caller MUST NOT free the pointer (drain will / already did).
 */
__device__ inline bool claim_framework_slot(void* expected_ptr, unsigned long long slot) {
    if (slot == ANDES_FRAMEWORK_NO_SLOT) return true;  // wasn't registered; caller is free to free
    FrameworkAllocRegistry* reg = framework_registry_singleton::instance();
    if (reg == nullptr || slot >= reg->capacity) return true;
    unsigned long long expected = (unsigned long long)expected_ptr;
    unsigned long long got = atomicCAS(
        (unsigned long long*)&reg->entries[slot], expected, 0ULL);
    return got == expected;
}

}  // namespace andes

#endif  // ANDES_FRAMEWORK_REGISTRY_CUH
