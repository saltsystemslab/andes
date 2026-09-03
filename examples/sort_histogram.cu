// Sort + histogram primitives over device_buffer<T>, backed by CUB.
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/sort.cuh>
#include <andes/primitives/histogram.cuh>
#include <cstdio>
#include <vector>

using namespace andes;

int main() {
    // --- sort ---
    std::vector<int> host = {5, 3, 8, 1, 9, 2, 7, 4, 6, 0};
    auto keys = to_device(host);
    sort(keys);  // in-place ascending
    std::vector<int> sorted = keys.to_host();
    std::printf("sorted   :");
    for (int v : sorted) std::printf(" %d", v);
    std::printf("\n");
    bool ok = true;
    for (int i = 0; i < (int)sorted.size(); ++i) ok = ok && (sorted[i] == i);

    // --- histogram (even bins) ---
    std::vector<float> samples = {5, 15, 25, 35, 45, 55, 65, 75, 85, 95};
    auto s = to_device(samples);
    device_buffer<int> hist;
    histogram_even(s, hist, /*num_bins=*/10, /*lower=*/0.0f, /*upper=*/100.0f);
    std::vector<int> h = hist.to_host();
    std::printf("histogram:");
    for (int c : h) std::printf(" %d", c);
    std::printf("\n");
    for (int c : h) ok = ok && (c == 1);

    std::printf("verify: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
