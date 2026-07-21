/**
 * @file managed_alloc.cuh
 * @brief Host helpers for CUDA Unified/Managed (UVM) allocations used by the
 *        opt-in host-scale-out path.
 *
 * `andes_managed_alloc<T>(n, zero, prefetch)` allocates `n` T's with
 * cudaMallocManaged and applies memory-placement hints so pages stay resident
 * on the GPU until the working set oversubscribes VRAM, then spill (LRU) to
 * host RAM. This is the mechanism that lets an Andes flow run an arbitrary
 * number of concurrent tasks, falling back to host memory when the device
 * pool is exhausted.
 *
 * Placement policy:
 *   - SetPreferredLocation = device  -> faulted pages migrate to and stay on
 *     the GPU; the UVM driver evicts LRU pages to host only under
 *     oversubscription (the "resident until full, then spill" behavior).
 *   - SetAccessedBy        = device  -> device page-table mappings are kept
 *     for spilled (host-resident) pages, so read-mostly access reads over the
 *     interconnect without a full migrate-back, damping thrash.
 * Both advises require cudaDevAttrConcurrentManagedAccess (Pascal+ with page
 * faulting); on devices without it cudaMemAdvise / cudaMemPrefetchAsync are
 * skipped (they are not meaningful there).
 *
 * cudaFree frees managed memory, so callers reuse their existing cudaFree
 * teardown unchanged — no matching free helper is needed.
 */

#ifndef ANDES_MANAGED_ALLOC_CUH
#define ANDES_MANAGED_ALLOC_CUH

#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdio>

namespace andes {

/**
 * Allocate `n` T's in managed memory with device-preferred placement.
 *
 * @param zero     memset the region to 0. Needed for buffers whose initial
 *                 state must be zero (e.g. the queue directories, which start
 *                 nullptr / UNALLOCATED). Skipping it avoids touching — and so
 *                 forcing resident — the whole region at allocation time, which
 *                 matters for the large task-pointer pool.
 * @param prefetch cudaMemPrefetchAsync the region to the device up front. Use
 *                 for small, always-hot structures touched every round.
 * @return device-usable managed pointer, or nullptr on failure.
 */
template <typename T>
__host__ inline T* andes_managed_alloc(uint64_t n, bool zero, bool prefetch) {
    T* ptr = nullptr;
    const uint64_t bytes = sizeof(T) * n;

    // (void**) cast so element types like `volatile Task*` don't perturb the
    // templated cudaMallocManaged<T**> deduction; likewise (void*) below.
    cudaError_t err = cudaMallocManaged((void**)&ptr, bytes);
    if (err != cudaSuccess || ptr == nullptr) {
        fprintf(stderr,
                "[andes/managed] cudaMallocManaged failed for %llu bytes "
                "(%llu x %zu): %s\n",
                (unsigned long long)bytes, (unsigned long long)n, sizeof(T),
                cudaGetErrorString(err));
        return nullptr;
    }

    int device = 0;
    cudaGetDevice(&device);

    int concurrent = 0;
    cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device);
    if (concurrent) {
        cudaMemAdvise((const void*)ptr, bytes, cudaMemAdviseSetPreferredLocation, device);
        cudaMemAdvise((const void*)ptr, bytes, cudaMemAdviseSetAccessedBy, device);
    }

    if (zero) {
        cudaMemset((void*)ptr, 0, bytes);
    }
    if (prefetch && concurrent) {
        cudaMemPrefetchAsync((void*)ptr, bytes, device);
    }

    return ptr;
}

} // namespace andes

#endif // ANDES_MANAGED_ALLOC_CUH
