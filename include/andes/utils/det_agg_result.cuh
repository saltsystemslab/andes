// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file det_agg_result.cuh
 * @brief Flat-buffer result type for deterministic_aggregate.
 *
 * deterministic_aggregate's old path produced a ConcurrentVector and
 * called bulk_init to copy the out_buf into the CV's directory
 * backings. At 25 M elements that single-thread copy + ~20 gallatin
 * directory-backing allocations cost ~1.3 seconds.
 *
 * `DetAggResult<T>` is just a flat (data, size) pair. The Phase-3
 * cascade already materialises into a single contiguous out_buf with
 * known absolute indices — we hand that buffer directly to the
 * continuation by stashing it in DeterministicAggregateMetadata. No
 * copy, no directory growth.
 *
 * API surface deliberately mirrors what det_agg consumers use:
 *   - `.size()`   → total element count
 *   - `[i]`        → element at index i
 *
 * Lifecycle: `data` is gallatin-allocated. The DetAggResult struct
 * itself is allocated in the epilogue and registered with the
 * framework registry so both are reclaimed at executor teardown /
 * atexit.
 */
#ifndef ANDES_DET_AGG_RESULT_CUH
#define ANDES_DET_AGG_RESULT_CUH

#include <cstdint>

namespace andes {

template<typename T>
struct DetAggResult {
    T*       data;
    uint64_t n;

    __device__ __host__ uint64_t size() const { return n; }
    __device__ __host__ T&        operator[](uint64_t i)       { return data[i]; }
    __device__ __host__ const T&  operator[](uint64_t i) const { return data[i]; }
};

}  // namespace andes

#endif  // ANDES_DET_AGG_RESULT_CUH
