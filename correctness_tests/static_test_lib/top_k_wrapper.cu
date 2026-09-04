// Tests for whole-array top-K / bottom-K. Host-callable; device_buffer only.

#include "top_k_wrapper.h"
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/top_k.cuh>

#include <vector>

using namespace andes;

extern "C" int test_top_k() {
    auto in = to_device(std::vector<int>{3, 1, 4, 1, 5, 9, 2, 6});
    device_buffer<int> out;
    top_k(in, out, 3);
    std::vector<int> r = out.to_host();
    int expect[] = {9, 6, 5};
    if (r.size() != 3) return 0;
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_bottom_k() {
    auto in = to_device(std::vector<int>{3, 1, 4, 1, 5, 9, 2, 6});
    device_buffer<int> out;
    bottom_k(in, out, 3);
    std::vector<int> r = out.to_host();
    int expect[] = {1, 1, 2};
    if (r.size() != 3) return 0;
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_top_k_pairs() {
    auto keys = to_device(std::vector<int>{3, 1, 4, 1, 5});
    auto vals = to_device(std::vector<int>{30, 10, 40, 11, 50});
    device_buffer<int> ok, ov;
    top_k_pairs(keys, vals, ok, ov, 2);
    std::vector<int> rk = ok.to_host();
    std::vector<int> rv = ov.to_host();
    // top 2 by key desc: (5->50), (4->40)
    if (rk.size() != 2) return 0;
    if (rk[0] != 5 || rk[1] != 4) return 0;
    if (rv[0] != 50 || rv[1] != 40) return 0;
    return 1;
}

extern "C" int test_top_k_clamp() {
    // k > n -> returns all n, sorted descending.
    auto in = to_device(std::vector<int>{2, 7, 1});
    device_buffer<int> out;
    top_k(in, out, 10);
    std::vector<int> r = out.to_host();
    int expect[] = {7, 2, 1};
    if (r.size() != 3) return 0;
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}
