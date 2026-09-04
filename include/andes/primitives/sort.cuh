// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file sort.cuh
 * @brief Radix-sort primitives (keys, key/value pairs) -- CUB parity.
 *
 * A correct, fast device sort behind a clean device_buffer<T> API, so users
 * stop hand-rolling radix passes (suffix array, radix_sort_recurse, several
 * tree builders each roll their own with hardcoded tile sizes). Standard CUB
 * `DeviceRadixSort` semantics: stable, ascending by default; keys must be an
 * arithmetic type (integral or floating point).
 *
 *   andes::device_buffer<int> d = andes::to_device(host);
 *   andes::sort(d);                       // in-place ascending
 *   andes::sort_descending(in, out);      // out-of-place
 *   andes::sort_pairs(keys, values);      // sort keys, permute values alongside
 *
 * Host-launched (one CUB kernel). Include explicitly -- not in <andes/andes.cuh>.
 * Requires CUB (ships with the CUDA Toolkit).
 */

#ifndef ANDES_PRIMITIVES_SORT_CUH
#define ANDES_PRIMITIVES_SORT_CUH

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime.h>
#include <cstddef>
#include <andes/utils/device_buffer.cuh>

namespace andes {

namespace sort_detail {
using ::andes::device_buffer_detail::check;
}  // namespace sort_detail

// --- raw-pointer overloads (out-of-place; d_in and d_out must NOT alias) -----

/// Ascending radix sort of keys, out-of-place.
template<typename T>
inline void sort(const T* d_in, T* d_out, std::size_t n, cudaStream_t stream = 0) {
    if (n == 0) return;
    std::size_t temp_bytes = 0;
    sort_detail::check(
        cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, d_in, d_out, (int)n,
                                       0, (int)(sizeof(T) * 8), stream),
        "cub::DeviceRadixSort::SortKeys (sizing)");
    void* d_temp = nullptr;
    sort_detail::check(cudaMalloc(&d_temp, temp_bytes), "sort temp cudaMalloc");
    sort_detail::check(
        cub::DeviceRadixSort::SortKeys(d_temp, temp_bytes, d_in, d_out, (int)n,
                                       0, (int)(sizeof(T) * 8), stream),
        "cub::DeviceRadixSort::SortKeys");
    sort_detail::check(cudaStreamSynchronize(stream), "sort stream sync");
    cudaFree(d_temp);
}

/// Descending radix sort of keys, out-of-place.
template<typename T>
inline void sort_descending(const T* d_in, T* d_out, std::size_t n, cudaStream_t stream = 0) {
    if (n == 0) return;
    std::size_t temp_bytes = 0;
    sort_detail::check(
        cub::DeviceRadixSort::SortKeysDescending(nullptr, temp_bytes, d_in, d_out, (int)n,
                                                 0, (int)(sizeof(T) * 8), stream),
        "cub::DeviceRadixSort::SortKeysDescending (sizing)");
    void* d_temp = nullptr;
    sort_detail::check(cudaMalloc(&d_temp, temp_bytes), "sort temp cudaMalloc");
    sort_detail::check(
        cub::DeviceRadixSort::SortKeysDescending(d_temp, temp_bytes, d_in, d_out, (int)n,
                                                 0, (int)(sizeof(T) * 8), stream),
        "cub::DeviceRadixSort::SortKeysDescending");
    sort_detail::check(cudaStreamSynchronize(stream), "sort stream sync");
    cudaFree(d_temp);
}

// --- device_buffer overloads -------------------------------------------------

/// Ascending sort, out-of-place (out resized to in.size()).
template<typename T>
inline void sort(const device_buffer<T>& in, device_buffer<T>& out, cudaStream_t stream = 0) {
    out.resize(in.size());
    sort(in.data(), out.data(), in.size(), stream);
}

/// Ascending sort, in-place (preserves buf.data() identity via a scratch copy).
template<typename T>
inline void sort(device_buffer<T>& buf, cudaStream_t stream = 0) {
    if (buf.size() < 2) return;
    device_buffer<T> tmp(buf.size());
    sort(buf.data(), tmp.data(), buf.size(), stream);
    sort_detail::check(cudaMemcpy(buf.data(), tmp.data(), buf.bytes(),
                                  cudaMemcpyDeviceToDevice),
                       "sort in-place copyback");
}

/// Descending sort, out-of-place.
template<typename T>
inline void sort_descending(const device_buffer<T>& in, device_buffer<T>& out,
                            cudaStream_t stream = 0) {
    out.resize(in.size());
    sort_descending(in.data(), out.data(), in.size(), stream);
}

/// Descending sort, in-place.
template<typename T>
inline void sort_descending(device_buffer<T>& buf, cudaStream_t stream = 0) {
    if (buf.size() < 2) return;
    device_buffer<T> tmp(buf.size());
    sort_descending(buf.data(), tmp.data(), buf.size(), stream);
    sort_detail::check(cudaMemcpy(buf.data(), tmp.data(), buf.bytes(),
                                  cudaMemcpyDeviceToDevice),
                       "sort in-place copyback");
}

/// Sort keys ascending and permute values alongside (in-place on both buffers).
/// keys.size() and vals.size() must match.
template<typename K, typename V>
inline void sort_pairs(device_buffer<K>& keys, device_buffer<V>& vals,
                       cudaStream_t stream = 0) {
    std::size_t n = keys.size();
    if (n < 2) return;
    device_buffer<K> ko(n);
    device_buffer<V> vo(n);
    std::size_t temp_bytes = 0;
    sort_detail::check(
        cub::DeviceRadixSort::SortPairs(nullptr, temp_bytes, keys.data(), ko.data(),
                                        vals.data(), vo.data(), (int)n,
                                        0, (int)(sizeof(K) * 8), stream),
        "cub::DeviceRadixSort::SortPairs (sizing)");
    void* d_temp = nullptr;
    sort_detail::check(cudaMalloc(&d_temp, temp_bytes), "sort_pairs temp cudaMalloc");
    sort_detail::check(
        cub::DeviceRadixSort::SortPairs(d_temp, temp_bytes, keys.data(), ko.data(),
                                        vals.data(), vo.data(), (int)n,
                                        0, (int)(sizeof(K) * 8), stream),
        "cub::DeviceRadixSort::SortPairs");
    sort_detail::check(cudaStreamSynchronize(stream), "sort_pairs stream sync");
    cudaFree(d_temp);
    sort_detail::check(cudaMemcpy(keys.data(), ko.data(), n * sizeof(K),
                                  cudaMemcpyDeviceToDevice), "sort_pairs keys copyback");
    sort_detail::check(cudaMemcpy(vals.data(), vo.data(), n * sizeof(V),
                                  cudaMemcpyDeviceToDevice), "sort_pairs vals copyback");
}

/// Sort keys DESCENDING and permute values alongside (in-place on both buffers).
template<typename K, typename V>
inline void sort_pairs_descending(device_buffer<K>& keys, device_buffer<V>& vals,
                                  cudaStream_t stream = 0) {
    std::size_t n = keys.size();
    if (n < 2) return;
    device_buffer<K> ko(n);
    device_buffer<V> vo(n);
    std::size_t temp_bytes = 0;
    sort_detail::check(
        cub::DeviceRadixSort::SortPairsDescending(nullptr, temp_bytes, keys.data(), ko.data(),
                                                  vals.data(), vo.data(), (int)n,
                                                  0, (int)(sizeof(K) * 8), stream),
        "cub::DeviceRadixSort::SortPairsDescending (sizing)");
    void* d_temp = nullptr;
    sort_detail::check(cudaMalloc(&d_temp, temp_bytes), "sort_pairs_desc temp cudaMalloc");
    sort_detail::check(
        cub::DeviceRadixSort::SortPairsDescending(d_temp, temp_bytes, keys.data(), ko.data(),
                                                  vals.data(), vo.data(), (int)n,
                                                  0, (int)(sizeof(K) * 8), stream),
        "cub::DeviceRadixSort::SortPairsDescending");
    sort_detail::check(cudaStreamSynchronize(stream), "sort_pairs_desc stream sync");
    cudaFree(d_temp);
    sort_detail::check(cudaMemcpy(keys.data(), ko.data(), n * sizeof(K),
                                  cudaMemcpyDeviceToDevice), "sort_pairs_desc keys copyback");
    sort_detail::check(cudaMemcpy(vals.data(), vo.data(), n * sizeof(V),
                                  cudaMemcpyDeviceToDevice), "sort_pairs_desc vals copyback");
}

}  // namespace andes

#endif  // ANDES_PRIMITIVES_SORT_CUH
