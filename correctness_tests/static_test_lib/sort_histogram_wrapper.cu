// Tests for the CUB-backed sort + histogram primitives. Host-callable; need only
// a CUDA context (device_buffer's cudaMalloc provides one) -- no Gallatin/executor.

#include "sort_histogram_wrapper.h"
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/sort.cuh>
#include <andes/primitives/histogram.cuh>

#include <vector>

using namespace andes;

extern "C" int test_sort_ascending() {
    std::vector<int> host = {5, 3, 1, 4, 2};
    auto in = to_device(host);
    device_buffer<int> out(host.size());
    sort(in, out);
    std::vector<int> r = out.to_host();
    for (int i = 0; i < 5; ++i) if (r[i] != i + 1) return 0;
    return 1;
}

extern "C" int test_sort_descending() {
    std::vector<int> host = {5, 3, 1, 4, 2};
    auto in = to_device(host);
    device_buffer<int> out(host.size());
    sort_descending(in, out);
    std::vector<int> r = out.to_host();
    int expect[] = {5, 4, 3, 2, 1};
    for (int i = 0; i < 5; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_sort_inplace() {
    std::vector<int> host = {9, 7, 8, 6, 5};
    auto buf = to_device(host);
    int* before = buf.data();
    sort(buf);  // in-place; preserves data() identity
    if (buf.data() != before) return 0;
    std::vector<int> r = buf.to_host();
    int expect[] = {5, 6, 7, 8, 9};
    for (int i = 0; i < 5; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_sort_pairs() {
    std::vector<int> k = {3, 1, 2};
    std::vector<int> v = {30, 10, 20};
    auto keys = to_device(k);
    auto vals = to_device(v);
    sort_pairs(keys, vals);
    std::vector<int> rk = keys.to_host();
    std::vector<int> rv = vals.to_host();
    int ek[] = {1, 2, 3}, ev[] = {10, 20, 30};
    for (int i = 0; i < 3; ++i) if (rk[i] != ek[i] || rv[i] != ev[i]) return 0;
    return 1;
}

extern "C" int test_sort_large() {
    const int n = 10000;
    std::vector<int> host(n);
    for (int i = 0; i < n; ++i) host[i] = n - i;  // reversed
    auto in = to_device(host);
    device_buffer<int> out(n);
    sort(in, out);
    std::vector<int> r = out.to_host();
    for (int i = 0; i < n; ++i) if (r[i] != i + 1) return 0;
    return 1;
}

extern "C" int test_histogram_even_float() {
    // 10 values, one per equal-width bin over [0,100).
    std::vector<float> host = {5, 15, 25, 35, 45, 55, 65, 75, 85, 95};
    auto in = to_device(host);
    device_buffer<int> hist;
    histogram_even(in, hist, /*num_bins=*/10, /*lower=*/0.0f, /*upper=*/100.0f);
    std::vector<int> h = hist.to_host();
    if (h.size() != 10) return 0;
    for (int i = 0; i < 10; ++i) if (h[i] != 1) return 0;
    return 1;
}

extern "C" int test_histogram_range_int() {
    // levels {0,10,100,1000} -> 3 bins: [0,10),[10,100),[100,1000).
    std::vector<int> samples = {5, 7, 50, 500};
    std::vector<int> levels = {0, 10, 100, 1000};
    auto in = to_device(samples);
    auto lv = to_device(levels);
    device_buffer<int> hist;
    histogram_range(in, hist, lv);
    std::vector<int> h = hist.to_host();
    int expect[] = {2, 1, 1};  // {5,7}, {50}, {500}
    if (h.size() != 3) return 0;
    for (int i = 0; i < 3; ++i) if (h[i] != expect[i]) return 0;
    return 1;
}
