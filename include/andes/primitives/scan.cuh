// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file scan.cuh
 * @brief Prefix-scan primitives (inclusive / exclusive) -- CUB parity.
 *
 * Nine of the canonical benchmarks hand-roll the same two-phase (local-chunk +
 * chunk-sums + finalize) scan, several with silent off-by-one bugs. This gives
 * Andes users a correct, fast, tested prefix scan they can call directly instead
 * of dropping to a raw kernel -- the standard CUB `DeviceScan` semantics
 * (stable, positional; in-place aliasing `d_in == d_out` is allowed) behind a
 * clean `device_buffer<T>` API.
 *
 *   andes::device_buffer<int> d = andes::to_device(host);
 *   andes::inclusive_scan(d);                 // in-place prefix sum
 *   // or out-of-place:
 *   andes::device_buffer<int> out(d.size());
 *   andes::exclusive_scan(d, out);
 *   // custom combine:
 *   andes::inclusive_scan(d, out, [] __device__ (int a, int b){ return max(a,b); });
 *
 * This is a host-launched primitive (one CUB kernel), distinct from the on-device
 * flow operators. It pairs with `device_buffer` for the common "upload -> scan ->
 * download" pass. A chainable `.inclusive_scan()` flow operator is a planned
 * follow-up; use this whenever the scan is a discrete stage over a buffer.
 *
 * Temp storage is allocated and freed per call; for tight loops, reuse the
 * `*_scan_into(..., temp)` overloads that take a caller-owned scratch buffer.
 *
 * Requires CUB (ships with the CUDA Toolkit). Include this header explicitly --
 * it is intentionally NOT pulled into <andes/andes.cuh> so the umbrella stays
 * light to compile.
 */

#ifndef ANDES_PRIMITIVES_SCAN_CUH
#define ANDES_PRIMITIVES_SCAN_CUH

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <cstddef>
#include <andes/utils/device_buffer.cuh>   // andes::device_buffer + device_buffer_detail::check

namespace andes {

namespace scan_detail {
using ::andes::device_buffer_detail::check;  // reuse the always-on cuda error check
}  // namespace scan_detail

// --- raw-pointer overloads ---------------------------------------------------
// d_in and d_out may alias (in-place). n == 0 is a no-op. These synchronize the
// stream before returning (they free the CUB temp allocation), so on return the
// scan is complete and d_out is readable.

/// Inclusive prefix sum: out[i] = in[0] + in[1] + ... + in[i].
template<typename T>
inline void inclusive_scan(const T* d_in, T* d_out, std::size_t n, cudaStream_t stream = 0) {
    if (n == 0) return;
    std::size_t temp_bytes = 0;
    scan_detail::check(
        cub::DeviceScan::InclusiveSum(nullptr, temp_bytes, d_in, d_out, (int)n, stream),
        "cub::DeviceScan::InclusiveSum (sizing)");
    void* d_temp = nullptr;
    scan_detail::check(cudaMalloc(&d_temp, temp_bytes), "cub temp cudaMalloc");
    scan_detail::check(
        cub::DeviceScan::InclusiveSum(d_temp, temp_bytes, d_in, d_out, (int)n, stream),
        "cub::DeviceScan::InclusiveSum");
    scan_detail::check(cudaStreamSynchronize(stream), "scan stream sync");
    cudaFree(d_temp);
}

/// Exclusive prefix sum: out[0] = 0; out[i] = in[0] + ... + in[i-1].
template<typename T>
inline void exclusive_scan(const T* d_in, T* d_out, std::size_t n, cudaStream_t stream = 0) {
    if (n == 0) return;
    std::size_t temp_bytes = 0;
    scan_detail::check(
        cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, d_in, d_out, (int)n, stream),
        "cub::DeviceScan::ExclusiveSum (sizing)");
    void* d_temp = nullptr;
    scan_detail::check(cudaMalloc(&d_temp, temp_bytes), "cub temp cudaMalloc");
    scan_detail::check(
        cub::DeviceScan::ExclusiveSum(d_temp, temp_bytes, d_in, d_out, (int)n, stream),
        "cub::DeviceScan::ExclusiveSum");
    scan_detail::check(cudaStreamSynchronize(stream), "scan stream sync");
    cudaFree(d_temp);
}

/// Inclusive scan with a custom associative combine op (e.g. max/min).
template<typename T, typename BinaryOp>
inline void inclusive_scan(const T* d_in, T* d_out, std::size_t n, BinaryOp op,
                           cudaStream_t stream = 0) {
    if (n == 0) return;
    std::size_t temp_bytes = 0;
    scan_detail::check(
        cub::DeviceScan::InclusiveScan(nullptr, temp_bytes, d_in, d_out, op, (int)n, stream),
        "cub::DeviceScan::InclusiveScan (sizing)");
    void* d_temp = nullptr;
    scan_detail::check(cudaMalloc(&d_temp, temp_bytes), "cub temp cudaMalloc");
    scan_detail::check(
        cub::DeviceScan::InclusiveScan(d_temp, temp_bytes, d_in, d_out, op, (int)n, stream),
        "cub::DeviceScan::InclusiveScan");
    scan_detail::check(cudaStreamSynchronize(stream), "scan stream sync");
    cudaFree(d_temp);
}

/// Exclusive scan with a custom combine op and explicit identity value.
template<typename T, typename BinaryOp>
inline void exclusive_scan(const T* d_in, T* d_out, std::size_t n, BinaryOp op, T identity,
                           cudaStream_t stream = 0) {
    if (n == 0) return;
    std::size_t temp_bytes = 0;
    scan_detail::check(
        cub::DeviceScan::ExclusiveScan(nullptr, temp_bytes, d_in, d_out, op, identity, (int)n, stream),
        "cub::DeviceScan::ExclusiveScan (sizing)");
    void* d_temp = nullptr;
    scan_detail::check(cudaMalloc(&d_temp, temp_bytes), "cub temp cudaMalloc");
    scan_detail::check(
        cub::DeviceScan::ExclusiveScan(d_temp, temp_bytes, d_in, d_out, op, identity, (int)n, stream),
        "cub::DeviceScan::ExclusiveScan");
    scan_detail::check(cudaStreamSynchronize(stream), "scan stream sync");
    cudaFree(d_temp);
}

// --- device_buffer overloads -------------------------------------------------

/// Inclusive prefix sum, out-of-place (out is resized to in.size()).
template<typename T>
inline void inclusive_scan(const device_buffer<T>& in, device_buffer<T>& out,
                           cudaStream_t stream = 0) {
    out.resize(in.size());
    inclusive_scan(in.data(), out.data(), in.size(), stream);
}

/// Inclusive prefix sum, in-place.
template<typename T>
inline void inclusive_scan(device_buffer<T>& buf, cudaStream_t stream = 0) {
    inclusive_scan(buf.data(), buf.data(), buf.size(), stream);
}

/// Exclusive prefix sum, out-of-place.
template<typename T>
inline void exclusive_scan(const device_buffer<T>& in, device_buffer<T>& out,
                           cudaStream_t stream = 0) {
    out.resize(in.size());
    exclusive_scan(in.data(), out.data(), in.size(), stream);
}

/// Exclusive prefix sum, in-place.
template<typename T>
inline void exclusive_scan(device_buffer<T>& buf, cudaStream_t stream = 0) {
    exclusive_scan(buf.data(), buf.data(), buf.size(), stream);
}

/// Inclusive scan with a custom combine op, out-of-place.
template<typename T, typename BinaryOp>
inline void inclusive_scan(const device_buffer<T>& in, device_buffer<T>& out, BinaryOp op,
                           cudaStream_t stream = 0) {
    out.resize(in.size());
    inclusive_scan(in.data(), out.data(), in.size(), op, stream);
}

}  // namespace andes

#endif  // ANDES_PRIMITIVES_SCAN_CUH
