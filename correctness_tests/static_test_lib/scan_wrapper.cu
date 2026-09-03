// Tests for the CUB-backed prefix-scan primitives. These are host-callable and
// need only a CUDA context (device_buffer's cudaMalloc provides one) -- no
// Gallatin allocator or executor. Functors stay at TU scope per convention.

#include "scan_wrapper.h"
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/scan.cuh>

#include <vector>
#include <numeric>

using namespace andes;

struct MaxOp {
    __host__ __device__ int operator()(int a, int b) const { return a > b ? a : b; }
};

extern "C" int test_scan_inclusive_basic() {
    std::vector<int> host = {1, 2, 3, 4};
    auto in = to_device(host);
    device_buffer<int> out(host.size());
    inclusive_scan(in, out);
    std::vector<int> r = out.to_host();
    int expect[] = {1, 3, 6, 10};
    for (int i = 0; i < 4; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_scan_exclusive_basic() {
    std::vector<int> host = {1, 2, 3, 4};
    auto in = to_device(host);
    device_buffer<int> out(host.size());
    exclusive_scan(in, out);
    std::vector<int> r = out.to_host();
    int expect[] = {0, 1, 3, 6};
    for (int i = 0; i < 4; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_scan_inplace() {
    std::vector<int> host = {1, 2, 3, 4};
    auto buf = to_device(host);
    inclusive_scan(buf);  // in-place
    std::vector<int> r = buf.to_host();
    int expect[] = {1, 3, 6, 10};
    for (int i = 0; i < 4; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_scan_custom_max() {
    std::vector<int> host = {3, 1, 4, 1, 5};
    auto in = to_device(host);
    device_buffer<int> out(host.size());
    inclusive_scan(in, out, MaxOp{});  // running maximum
    std::vector<int> r = out.to_host();
    int expect[] = {3, 3, 4, 4, 5};
    for (int i = 0; i < 5; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_scan_large() {
    const int n = 65536;
    std::vector<int> host(n, 1);  // all ones -> inclusive scan yields i+1
    auto in = to_device(host);
    device_buffer<int> out(n);
    inclusive_scan(in, out);
    std::vector<int> r = out.to_host();
    for (int i = 0; i < n; ++i) if (r[i] != i + 1) return 0;
    if (r[n - 1] != n) return 0;
    return 1;
}
