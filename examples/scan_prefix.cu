// Prefix-scan primitives -- andes::inclusive_scan / exclusive_scan over
// device_buffer<T>, backed by CUB DeviceScan. This is the discrete-stage form:
// upload a buffer, scan it, read it back -- no hand-rolled two-phase kernel.
#include <andes/utils/device_buffer.cuh>
#include <andes/primitives/scan.cuh>
#include <cstdio>
#include <vector>

using namespace andes;

// Custom associative combine: running maximum.
struct MaxOp {
    __host__ __device__ int operator()(int a, int b) const { return a > b ? a : b; }
};

int main() {
    std::vector<int> host = {3, 1, 4, 1, 5, 9, 2, 6};
    const int n = (int)host.size();

    auto in = to_device(host);
    device_buffer<int> out(n);

    // Inclusive prefix sum: out[i] = sum(host[0..i]).
    inclusive_scan(in, out);
    std::vector<int> inc = out.to_host();

    // Exclusive prefix sum: out[0]=0, out[i]=sum(host[0..i-1]).
    exclusive_scan(in, out);
    std::vector<int> exc = out.to_host();

    // Running maximum via a custom op.
    inclusive_scan(in, out, MaxOp{});
    std::vector<int> rmax = out.to_host();

    std::printf("input     :");
    for (int v : host) std::printf(" %d", v);
    std::printf("\ninclusive :");
    for (int v : inc) std::printf(" %d", v);
    std::printf("\nexclusive :");
    for (int v : exc) std::printf(" %d", v);
    std::printf("\nrunmax    :");
    for (int v : rmax) std::printf(" %d", v);
    std::printf("\n");

    // Verify against a host reference.
    bool ok = true;
    int acc = 0, run = host[0];
    for (int i = 0; i < n; ++i) {
        acc += host[i];
        if (inc[i] != acc) ok = false;
        int excl_expected = acc - host[i];
        if (exc[i] != excl_expected) ok = false;
        run = (host[i] > run) ? host[i] : run;
        if (rmax[i] != run) ok = false;
    }
    std::printf("verify: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
