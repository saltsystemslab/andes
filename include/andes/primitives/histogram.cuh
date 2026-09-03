// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file histogram.cuh
 * @brief Histogram primitives (even bins, explicit ranges) -- CUB parity.
 *
 * Ten benchmarks build histograms / bucket counts by hand (radix classification,
 * tile counts) with hardcoded tile sizes and separate counter-reset passes. This
 * gives a correct, tested device histogram behind a device_buffer<T> API,
 * backed by CUB `DeviceHistogram` (the output histogram is initialized and
 * written by CUB -- no manual zeroing needed).
 *
 *   // equal-width bins over [lower, upper): 10 bins over [0, 100)
 *   andes::device_buffer<int> counts;
 *   andes::histogram_even(samples, counts, 10, 0.0f, 100.0f);
 *
 *   // explicit bin boundaries (exact integer bucketing):
 *   auto levels = andes::to_device(std::vector<int>{0, 10, 100, 1000});  // 3 bins
 *   andes::histogram_range(samples, counts, levels);
 *
 * Host-launched (one CUB kernel). Include explicitly -- not in <andes/andes.cuh>.
 * Requires CUB (ships with the CUDA Toolkit).
 *
 * Note: histogram_even with an INTEGER sample type follows CUB's integer
 * even-bin rounding; for exact integer bucketing use histogram_range with
 * explicit boundaries.
 */

#ifndef ANDES_PRIMITIVES_HISTOGRAM_CUH
#define ANDES_PRIMITIVES_HISTOGRAM_CUH

#include <cub/device/device_histogram.cuh>
#include <cuda_runtime.h>
#include <cstddef>
#include <andes/utils/device_buffer.cuh>

namespace andes {

namespace histogram_detail {
using ::andes::device_buffer_detail::check;
}  // namespace histogram_detail

// --- even bins over [lower, upper) -------------------------------------------

/// Count samples into `num_bins` equal-width bins spanning [lower, upper).
/// d_hist must hold num_bins counters (CUB writes all of them).
template<typename T, typename CounterT>
inline void histogram_even(const T* d_samples, CounterT* d_hist, int num_bins,
                           T lower, T upper, std::size_t n, cudaStream_t stream = 0) {
    if (num_bins <= 0) return;
    int num_levels = num_bins + 1;
    std::size_t temp_bytes = 0;
    histogram_detail::check(
        cub::DeviceHistogram::HistogramEven(nullptr, temp_bytes, d_samples, d_hist,
                                            num_levels, lower, upper, (int)n, stream),
        "cub::DeviceHistogram::HistogramEven (sizing)");
    void* d_temp = nullptr;
    histogram_detail::check(cudaMalloc(&d_temp, temp_bytes), "histogram temp cudaMalloc");
    histogram_detail::check(
        cub::DeviceHistogram::HistogramEven(d_temp, temp_bytes, d_samples, d_hist,
                                            num_levels, lower, upper, (int)n, stream),
        "cub::DeviceHistogram::HistogramEven");
    histogram_detail::check(cudaStreamSynchronize(stream), "histogram stream sync");
    cudaFree(d_temp);
}

/// device_buffer overload: `hist` is resized to num_bins and filled with counts.
template<typename T>
inline void histogram_even(const device_buffer<T>& in, device_buffer<int>& hist,
                           int num_bins, T lower, T upper, cudaStream_t stream = 0) {
    hist.resize(num_bins);
    histogram_even(in.data(), hist.data(), num_bins, lower, upper, in.size(), stream);
}

// --- explicit bin boundaries (exact bucketing) -------------------------------

/// Count samples into bins delimited by `d_levels` (num_bins+1 boundaries):
/// bin i counts samples in [levels[i], levels[i+1]).
template<typename T, typename CounterT>
inline void histogram_range(const T* d_samples, CounterT* d_hist, int num_bins,
                            const T* d_levels, std::size_t n, cudaStream_t stream = 0) {
    if (num_bins <= 0) return;
    int num_levels = num_bins + 1;
    std::size_t temp_bytes = 0;
    histogram_detail::check(
        cub::DeviceHistogram::HistogramRange(nullptr, temp_bytes, d_samples, d_hist,
                                             num_levels, d_levels, (int)n, stream),
        "cub::DeviceHistogram::HistogramRange (sizing)");
    void* d_temp = nullptr;
    histogram_detail::check(cudaMalloc(&d_temp, temp_bytes), "histogram temp cudaMalloc");
    histogram_detail::check(
        cub::DeviceHistogram::HistogramRange(d_temp, temp_bytes, d_samples, d_hist,
                                             num_levels, d_levels, (int)n, stream),
        "cub::DeviceHistogram::HistogramRange");
    histogram_detail::check(cudaStreamSynchronize(stream), "histogram stream sync");
    cudaFree(d_temp);
}

/// device_buffer overload: `levels` holds num_bins+1 boundaries; `hist` is
/// resized to (levels.size() - 1) and filled with counts.
template<typename T>
inline void histogram_range(const device_buffer<T>& in, device_buffer<int>& hist,
                            const device_buffer<T>& levels, cudaStream_t stream = 0) {
    int num_bins = (int)levels.size() - 1;
    if (num_bins <= 0) return;
    hist.resize(num_bins);
    histogram_range(in.data(), hist.data(), num_bins, levels.data(), in.size(), stream);
}

}  // namespace andes

#endif  // ANDES_PRIMITIVES_HISTOGRAM_CUH
