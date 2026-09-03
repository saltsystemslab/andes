// device_buffer<T> + flow(...).run() — the host-side "data plane".
//
// Andes owns the task graph; this shows the batteries-included way to get data
// in and out without hand-rolling cudaMalloc/cudaMemcpy/cudaFree.
//
//   Before (what the benchmarks actually do):
//     int *d_in, *d_out;
//     cudaMalloc(&d_in,  n*sizeof(int));
//     cudaMalloc(&d_out, n*sizeof(int));
//     cudaMemcpy(d_in, h_in.data(), n*sizeof(int), cudaMemcpyHostToDevice);
//     auto h = flow(exec)....submit(d_in, d_out, n);
//     exec->launch_tasks();
//     long long s = h.get();
//     cudaMemcpy(h_out.data(), d_out, n*sizeof(int), cudaMemcpyDeviceToHost);
//     cudaFree(d_in); cudaFree(d_out);
//
//   After (this file):
//     auto d_in  = andes::to_device(h_in);          // upload
//     andes::device_buffer<int> d_out(n);           // allocate output
//     long long s = flow(exec)....run(d_in.data(), d_out.data(), n);
//     auto h_out = d_out.to_host();                 // download
//     // both buffers free themselves at scope exit.
#include <andes/andes.cuh>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

// for_each fans out one task per element. Its functor returns the fan-out count;
// the downstream transform sees the same args plus the per-task coordinate.
struct FanOutN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, const int* in, int* out, int n) const {
        return DIMS<1>((uint32_t)n);
    }
};

// Square in[i] into out[i] (the "download" side channel) and emit the square as
// this task's value for the reduce (the ".run() returns" side channel).
// NB: the accumulator is unsigned long long — CUDA atomicAdd has a 64-bit
// overload only for unsigned long long, not signed long long.
struct SquareInto {
    template<typename Ctx>
    __device__ CudaTuple<unsigned long long> operator()(Ctx& ctx, const int* in, int* out, int n) const {
        int i = ctx.get_coords()[0];
        unsigned long long sq = (unsigned long long)((long long)in[i] * in[i]);
        out[i] = (int)sq;
        return wrap(sq);
    }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::builder().build();
    if (!exec) { std::printf("executor build failed\n"); return 1; }

    const int n = 1024;
    std::vector<int> h_in(n);
    std::iota(h_in.begin(), h_in.end(), 1);   // 1, 2, 3, ..., n

    // Upload + allocate output — no raw CUDA calls.
    auto d_in = to_device(h_in);
    device_buffer<int> d_out(n);

    // One call: submit + launch_tasks + get.
    unsigned long long sum_sq = flow(exec)
        .for_each(FanOutN{})
        .transform(SquareInto{})
        .reduce(sum_reducer<unsigned long long>())
        .finalize_with_result()
        .run(d_in.data(), d_out.data(), n);

    // Download the transformed buffer.
    std::vector<int> h_out = d_out.to_host();

    // Verify both channels.
    unsigned long long expected_sum =
        (unsigned long long)n * (n + 1) * (2 * n + 1) / 6;
    bool ok = (sum_sq == expected_sum);
    for (int i = 0; i < n && ok; ++i)
        ok = (h_out[i] == (i + 1) * (i + 1));

    std::printf("sum of squares 1..%d = %llu (expected %llu)\n", n, sum_sq, expected_sum);
    std::printf("downloaded out[0]=%d out[%d]=%d  -> %s\n",
                h_out[0], n - 1, h_out[n - 1], ok ? "PASS" : "FAIL");

    // d_in / d_out free themselves here; scoped_runtime owns the executor.
    return ok ? 0 : 1;
}
