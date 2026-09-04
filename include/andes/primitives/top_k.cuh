// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file top_k.cuh
 * @brief Whole-array top-K / bottom-K selection over device_buffer<T>.
 *
 * ANNS beam search and x-drop maintain the best-K results; without a shared
 * primitive each rolls its own per-thread heap + shuffle merge (and has no
 * correctness test). This gives a correct, tested top-K: the K largest (top_k)
 * or K smallest (bottom_k) elements of a buffer, returned sorted.
 *
 *   andes::device_buffer<int> best;
 *   andes::top_k(scores, best, 8);   // 8 largest, descending
 *
 * Implemented as a full radix sort (from <andes/primitives/sort.cuh>) followed
 * by a K-prefix copy -- O(n log n), simple and correct. For very large n with
 * small K a radix-select would be faster; and a per-segment / per-warp beam
 * variant (the ANNS use case) is a planned follow-up. Host-launched; include
 * explicitly. Requires CUB.
 */

#ifndef ANDES_PRIMITIVES_TOP_K_CUH
#define ANDES_PRIMITIVES_TOP_K_CUH

#include <cuda_runtime.h>
#include <cstddef>
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/sort.cuh>

namespace andes {

namespace topk_detail {
using ::andes::device_buffer_detail::check;
inline int clampk(int k, std::size_t n) {
    if (k < 0) k = 0;
    if ((std::size_t)k > n) k = (int)n;
    return k;
}
}  // namespace topk_detail

/// The K largest elements of `in`, written to `out` (size K) in descending order.
template<typename T>
inline void top_k(const device_buffer<T>& in, device_buffer<T>& out, int k,
                  cudaStream_t stream = 0) {
    int kk = topk_detail::clampk(k, in.size());
    out.resize(kk);
    if (kk == 0) return;
    device_buffer<T> sorted(in.size());
    sort_descending(in.data(), sorted.data(), in.size(), stream);
    topk_detail::check(cudaMemcpy(out.data(), sorted.data(), (std::size_t)kk * sizeof(T),
                                  cudaMemcpyDeviceToDevice), "top_k copy");
}

/// The K smallest elements of `in`, written to `out` (size K) in ascending order.
template<typename T>
inline void bottom_k(const device_buffer<T>& in, device_buffer<T>& out, int k,
                     cudaStream_t stream = 0) {
    int kk = topk_detail::clampk(k, in.size());
    out.resize(kk);
    if (kk == 0) return;
    device_buffer<T> sorted(in.size());
    sort(in.data(), sorted.data(), in.size(), stream);  // ascending
    topk_detail::check(cudaMemcpy(out.data(), sorted.data(), (std::size_t)kk * sizeof(T),
                                  cudaMemcpyDeviceToDevice), "bottom_k copy");
}

/// Top-K by key, carrying values: the K pairs with the largest keys, written to
/// out_keys/out_vals (size K) in descending key order.
template<typename K, typename V>
inline void top_k_pairs(const device_buffer<K>& keys, const device_buffer<V>& vals,
                        device_buffer<K>& out_keys, device_buffer<V>& out_vals,
                        int k, cudaStream_t stream = 0) {
    std::size_t n = keys.size();
    int kk = topk_detail::clampk(k, n);
    out_keys.resize(kk);
    out_vals.resize(kk);
    if (kk == 0) return;
    // Sort a device-side scratch copy of (keys,vals) descending by key, then
    // take the K-prefix (sort_pairs_descending is in-place on both buffers).
    device_buffer<K> ks(n);
    device_buffer<V> vs(n);
    topk_detail::check(cudaMemcpy(ks.data(), keys.data(), n * sizeof(K),
                                  cudaMemcpyDeviceToDevice), "top_k_pairs keys scratch");
    topk_detail::check(cudaMemcpy(vs.data(), vals.data(), n * sizeof(V),
                                  cudaMemcpyDeviceToDevice), "top_k_pairs vals scratch");
    sort_pairs_descending(ks, vs, stream);
    topk_detail::check(cudaMemcpy(out_keys.data(), ks.data(), (std::size_t)kk * sizeof(K),
                                  cudaMemcpyDeviceToDevice), "top_k_pairs keys copy");
    topk_detail::check(cudaMemcpy(out_vals.data(), vs.data(), (std::size_t)kk * sizeof(V),
                                  cudaMemcpyDeviceToDevice), "top_k_pairs vals copy");
}

}  // namespace andes

#endif  // ANDES_PRIMITIVES_TOP_K_CUH
