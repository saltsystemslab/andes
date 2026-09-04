// Tests for the CUB-backed per-segment reduction primitives. Host-callable;
// need only a CUDA context (device_buffer's cudaMalloc) -- no Gallatin/executor.

#include "segmented_reduce_wrapper.h"
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/segmented_reduce.cuh>

#include <vector>

using namespace andes;

struct ProdOp {
    __host__ __device__ int operator()(int a, int b) const { return a * b; }
};

// in = [1,2, 3,4,5, 6], offsets = [0,2,5,6] -> 3 segments
static device_buffer<int> make_in()      { return to_device(std::vector<int>{1, 2, 3, 4, 5, 6}); }
static device_buffer<int> make_offsets() { return to_device(std::vector<int>{0, 2, 5, 6}); }

extern "C" int test_segmented_sum() {
    auto in = make_in(); auto off = make_offsets();
    device_buffer<int> out;
    segmented_sum(in, out, off);
    std::vector<int> r = out.to_host();
    int expect[] = {3, 12, 6};
    if (r.size() != 3) return 0;
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_segmented_min() {
    auto in = make_in(); auto off = make_offsets();
    device_buffer<int> out;
    segmented_min(in, out, off);
    std::vector<int> r = out.to_host();
    int expect[] = {1, 3, 6};
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_segmented_max() {
    auto in = make_in(); auto off = make_offsets();
    device_buffer<int> out;
    segmented_max(in, out, off);
    std::vector<int> r = out.to_host();
    int expect[] = {2, 5, 6};
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_segmented_custom_product() {
    auto in = make_in(); auto off = make_offsets();
    device_buffer<int> out;
    segmented_reduce(in, out, off, ProdOp{}, /*identity=*/1);
    std::vector<int> r = out.to_host();
    int expect[] = {2, 60, 6};  // 1*2, 3*4*5, 6
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}

extern "C" int test_segmented_empty_segment() {
    // Middle segment is empty (offsets[1]==offsets[2]) -> sum == 0.
    auto in = to_device(std::vector<int>{1, 2, 3, 4, 5});
    auto off = to_device(std::vector<int>{0, 2, 2, 5});
    device_buffer<int> out;
    segmented_sum(in, out, off);
    std::vector<int> r = out.to_host();
    int expect[] = {3, 0, 12};  // {1+2}, {}, {3+4+5}
    if (r.size() != 3) return 0;
    for (int i = 0; i < 3; ++i) if (r[i] != expect[i]) return 0;
    return 1;
}
