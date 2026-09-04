// Whole-array top-K / bottom-K over device_buffer<T> (sort-based, CUB radix).
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/top_k.cuh>
#include <cstdio>
#include <vector>

using namespace andes;

int main() {
    std::vector<int> scores = {3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5};
    auto d = to_device(scores);

    device_buffer<int> best, worst;
    top_k(d, best, 4);      // 4 largest, descending
    bottom_k(d, worst, 4);  // 4 smallest, ascending

    std::vector<int> b = best.to_host();
    std::vector<int> w = worst.to_host();

    std::printf("top 4   :");    for (int v : b) std::printf(" %d", v);
    std::printf("  (expected 9 6 5 5)\n");
    std::printf("bottom 4:");    for (int v : w) std::printf(" %d", v);
    std::printf("  (expected 1 1 2 3)\n");

    bool ok = b.size() == 4 && b[0] == 9 && b[1] == 6 && b[2] == 5 && b[3] == 5 &&
              w.size() == 4 && w[0] == 1 && w[1] == 1 && w[2] == 2 && w[3] == 3;
    std::printf("verify: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
