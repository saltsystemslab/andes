// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file segmented_reduce.cuh
 * @brief Per-segment reduction primitives (sum/min/max/custom) -- CUB parity.
 *
 * Several graph and tree benchmarks reduce per-segment (per-vertex, per-tile,
 * per-component) by hand-rolling atomicMin/atomicAdd into a global, which
 * degrades on high fan-in. This gives a correct, fast per-segment reduction
 * behind a device_buffer<T> API, backed by CUB DeviceSegmentedReduce.
 *
 * Segments are delimited by an offsets array of length num_segments+1: segment s
 * covers in[offsets[s] .. offsets[s+1]) (the standard CSR row-offset layout).
 *
 *   //  in = [1,2, 3,4,5, 6],  offsets = [0,2,5,6]  -> 3 segments
 *   andes::device_buffer<int> out;                 // sums: [3, 12, 6]
 *   andes::segmented_sum(in, out, offsets);
 *
 * Host-launched (one CUB kernel). Include explicitly; not in <andes/andes.cuh>.
 * Requires CUB (ships with the CUDA Toolkit).
 */

#ifndef ANDES_PRIMITIVES_SEGMENTED_REDUCE_CUH
#define ANDES_PRIMITIVES_SEGMENTED_REDUCE_CUH

#include <cub/device/device_segmented_reduce.cuh>
#include <cuda_runtime.h>
#include <cstddef>
#include <andes/utils/device_buffer.cuh>

namespace andes {

namespace segreduce_detail {
using ::andes::device_buffer_detail::check;

// Two-call CUB temp-storage idiom shared by all the segmented reductions below.
// `launch` is invoked twice: first to size temp storage, then to run.
template<typename LaunchFn>
inline void run(LaunchFn&& launch, cudaStream_t stream) {
    std::size_t temp_bytes = 0;
    check(launch(nullptr, temp_bytes), "cub::DeviceSegmentedReduce (sizing)");
    void* d_temp = nullptr;
    check(cudaMalloc(&d_temp, temp_bytes), "segmented_reduce temp cudaMalloc");
    check(launch(d_temp, temp_bytes), "cub::DeviceSegmentedReduce");
    check(cudaStreamSynchronize(stream), "segmented_reduce stream sync");
    cudaFree(d_temp);
}
}  // namespace segreduce_detail

// ---- raw-pointer overloads ----
// `d_offsets` holds num_segments+1 entries; segment s = [offsets[s], offsets[s+1]).

/// Per-segment sum.
template<typename T>
inline void segmented_sum(const T* d_in, T* d_out, int num_segments,
                          const int* d_offsets, cudaStream_t stream = 0) {
    if (num_segments <= 0) return;
    segreduce_detail::run([&](void* t, std::size_t& tb) {
        return cub::DeviceSegmentedReduce::Sum(t, tb, d_in, d_out, num_segments,
                                               d_offsets, d_offsets + 1, stream);
    }, stream);
}

/// Per-segment minimum.
template<typename T>
inline void segmented_min(const T* d_in, T* d_out, int num_segments,
                          const int* d_offsets, cudaStream_t stream = 0) {
    if (num_segments <= 0) return;
    segreduce_detail::run([&](void* t, std::size_t& tb) {
        return cub::DeviceSegmentedReduce::Min(t, tb, d_in, d_out, num_segments,
                                               d_offsets, d_offsets + 1, stream);
    }, stream);
}

/// Per-segment maximum.
template<typename T>
inline void segmented_max(const T* d_in, T* d_out, int num_segments,
                          const int* d_offsets, cudaStream_t stream = 0) {
    if (num_segments <= 0) return;
    segreduce_detail::run([&](void* t, std::size_t& tb) {
        return cub::DeviceSegmentedReduce::Max(t, tb, d_in, d_out, num_segments,
                                               d_offsets, d_offsets + 1, stream);
    }, stream);
}

/// Per-segment reduction with a custom associative op and identity value.
template<typename T, typename ReductionOp>
inline void segmented_reduce(const T* d_in, T* d_out, int num_segments,
                             const int* d_offsets, ReductionOp op, T identity,
                             cudaStream_t stream = 0) {
    if (num_segments <= 0) return;
    segreduce_detail::run([&](void* t, std::size_t& tb) {
        return cub::DeviceSegmentedReduce::Reduce(t, tb, d_in, d_out, num_segments,
                                                  d_offsets, d_offsets + 1, op,
                                                  identity, stream);
    }, stream);
}

// ---- device_buffer overloads (num_segments = offsets.size() - 1) ----

template<typename T>
inline void segmented_sum(const device_buffer<T>& in, device_buffer<T>& out,
                          const device_buffer<int>& offsets, cudaStream_t stream = 0) {
    int num_segments = (int)offsets.size() - 1;
    if (num_segments <= 0) return;
    out.resize(num_segments);
    segmented_sum(in.data(), out.data(), num_segments, offsets.data(), stream);
}

template<typename T>
inline void segmented_min(const device_buffer<T>& in, device_buffer<T>& out,
                          const device_buffer<int>& offsets, cudaStream_t stream = 0) {
    int num_segments = (int)offsets.size() - 1;
    if (num_segments <= 0) return;
    out.resize(num_segments);
    segmented_min(in.data(), out.data(), num_segments, offsets.data(), stream);
}

template<typename T>
inline void segmented_max(const device_buffer<T>& in, device_buffer<T>& out,
                          const device_buffer<int>& offsets, cudaStream_t stream = 0) {
    int num_segments = (int)offsets.size() - 1;
    if (num_segments <= 0) return;
    out.resize(num_segments);
    segmented_max(in.data(), out.data(), num_segments, offsets.data(), stream);
}

template<typename T, typename ReductionOp>
inline void segmented_reduce(const device_buffer<T>& in, device_buffer<T>& out,
                             const device_buffer<int>& offsets, ReductionOp op,
                             T identity, cudaStream_t stream = 0) {
    int num_segments = (int)offsets.size() - 1;
    if (num_segments <= 0) return;
    out.resize(num_segments);
    segmented_reduce(in.data(), out.data(), num_segments, offsets.data(), op, identity, stream);
}

}  // namespace andes

#endif  // ANDES_PRIMITIVES_SEGMENTED_REDUCE_CUH
