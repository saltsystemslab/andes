// Per-segment reduction over device_buffer<T>, backed by CUB
// DeviceSegmentedReduce. Segments use the CSR row-offset layout, so this is the
// "reduce per vertex / per tile / per component" primitive graph benchmarks
// otherwise hand-roll with atomics.
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/segmented_reduce.cuh>
#include <cstdio>
#include <vector>

using namespace andes;

int main() {
    // 3 "vertices"; per-vertex edge weights laid out CSR-style.
    //   vertex 0: [7, 3]      vertex 1: [5, 9, 1]      vertex 2: [4]
    std::vector<int> weights = {7, 3, 5, 9, 1, 4};
    std::vector<int> offsets = {0, 2, 5, 6};   // num_segments+1

    auto w   = to_device(weights);
    auto off = to_device(offsets);

    device_buffer<int> sums, mins;
    segmented_sum(w, sums, off);   // per-vertex total edge weight
    segmented_min(w, mins, off);   // per-vertex minimum outgoing edge

    std::vector<int> s = sums.to_host();
    std::vector<int> m = mins.to_host();

    std::printf("per-segment sum: %d %d %d (expected 10 15 4)\n", s[0], s[1], s[2]);
    std::printf("per-segment min: %d %d %d (expected 3 1 4)\n", m[0], m[1], m[2]);

    bool ok = s[0] == 10 && s[1] == 15 && s[2] == 4 &&
              m[0] == 3  && m[1] == 1  && m[2] == 4;
    std::printf("verify: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
