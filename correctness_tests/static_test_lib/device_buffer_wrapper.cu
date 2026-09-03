// Tests for the host-side data plane: device_buffer<T> and flow(...).run().
// Functors are kept at TU scope (not in an anonymous namespace) per the
// cudafe1 stub-generator convention used across the wrappers.

#include "device_buffer_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/device_buffer.cuh>
#include <andes/operations/lambda_reducer.cuh>
#include "gallatin_allocator_inst.h"

#include <numeric>
#include <vector>
#include <cstdio>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// for_each fan-out: one task per element.
struct FanOutN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, const int* in, int* out, int n) const {
        return DIMS<1>((uint32_t)n);
    }
};

// Square in[i] into out[i] (download channel) and emit the square (reduce channel).
// Accumulator is unsigned long long: CUDA atomicAdd's 64-bit overload is unsigned.
struct SquareInto {
    template<typename Ctx>
    __device__ CudaTuple<unsigned long long> operator()(Ctx& ctx, const int* in, int* out, int n) const {
        int i = ctx.get_coords()[0];
        unsigned long long sq = (unsigned long long)((long long)in[i] * in[i]);
        out[i] = (int)sq;
        return wrap(sq);
    }
};

// ── Pure device_buffer tests (no executor / allocator needed) ────────────────

extern "C" int test_device_buffer_roundtrip() {
    const int n = 256;
    std::vector<int> host(n);
    std::iota(host.begin(), host.end(), 1);

    auto d = to_device(host);
    if (d.size() != (size_t)n) return 0;
    if (d.bytes() != n * sizeof(int)) return 0;
    if (d.data() == nullptr) return 0;

    std::vector<int> back = d.to_host();
    if (back.size() != host.size()) return 0;
    for (int i = 0; i < n; ++i) if (back[i] != host[i]) return 0;
    return 1;
}

extern "C" int test_device_buffer_move() {
    std::vector<int> host = {10, 20, 30, 40};
    device_buffer<int> a(host);
    int* raw = a.data();

    device_buffer<int> b(std::move(a));
    // Source relinquished ownership.
    if (a.data() != nullptr || a.size() != 0 || !a.empty()) return 0;
    // Destination holds the same allocation and data.
    if (b.data() != raw || b.size() != host.size()) return 0;
    std::vector<int> back = b.to_host();
    for (size_t i = 0; i < host.size(); ++i) if (back[i] != host[i]) return 0;

    // Move-assignment frees the assignee's prior allocation and takes over.
    device_buffer<int> c(16);
    c = std::move(b);
    if (b.data() != nullptr || b.size() != 0) return 0;
    if (c.size() != host.size()) return 0;
    return 1;
}

extern "C" int test_device_buffer_fill_zero_resize() {
    device_buffer<int> d(100);
    d.fill_zero();
    std::vector<int> z = d.to_host();
    if (z.size() != 100) return 0;
    for (int v : z) if (v != 0) return 0;

    d.resize(50);
    if (d.size() != 50) return 0;
    d.fill_zero();
    std::vector<int> z2 = d.to_host();
    if (z2.size() != 50) return 0;
    for (int v : z2) if (v != 0) return 0;

    // Empty allocate frees.
    d.allocate(0);
    if (!d.empty() || d.data() != nullptr) return 0;
    return 1;
}

// ── flow(...).run() tests (need executor + allocator) ────────────────────────

extern "C" int test_run_with_result() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();

    TestExecutor* exec = TestExecutor::generate_on_device(10, 2000, 64, 64);
    if (exec == nullptr) { andes_test_free_global_allocator(); return 0; }

    const int n = 256;
    std::vector<int> h_in(n);
    std::iota(h_in.begin(), h_in.end(), 1);

    auto d_in = to_device(h_in);
    device_buffer<int> d_out(n);
    d_out.fill_zero();

    // One call: submit + launch_tasks + get.
    unsigned long long sum_sq = flow(exec)
        .for_each(FanOutN{})
        .transform(SquareInto{})
        .reduce(sum_reducer<unsigned long long>())
        .finalize_with_result()
        .run(d_in.data(), d_out.data(), n);

    unsigned long long expected = (unsigned long long)n * (n + 1) * (2 * n + 1) / 6;
    int ok = (sum_sq == expected) ? 1 : 0;

    std::vector<int> h_out = d_out.to_host();
    for (int i = 0; i < n && ok; ++i)
        if (h_out[i] != (i + 1) * (i + 1)) ok = 0;

    TestExecutor::free_on_device(exec);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return ok;
}

extern "C" int test_run_fire_and_forget() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();

    TestExecutor* exec = TestExecutor::generate_on_device(10, 2000, 64, 64);
    if (exec == nullptr) { andes_test_free_global_allocator(); return 0; }

    const int n = 128;
    std::vector<int> h_in(n);
    std::iota(h_in.begin(), h_in.end(), 1);

    auto d_in = to_device(h_in);
    device_buffer<int> d_out(n);
    d_out.fill_zero();

    // Fire-and-forget run(): submit + launch_tasks, no result handle. SquareInto
    // writes out[i] as a side effect; its returned value is simply dropped (this
    // is the terminal-transform + finalize() shape used by for_each_parallel).
    flow(exec)
        .for_each(FanOutN{})
        .transform(SquareInto{})
        .finalize()
        .run(d_in.data(), d_out.data(), n);
    cudaDeviceSynchronize();

    std::vector<int> h_out = d_out.to_host();
    int ok = 1;
    for (int i = 0; i < n && ok; ++i)
        if (h_out[i] != (i + 1) * (i + 1)) ok = 0;

    TestExecutor::free_on_device(exec);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return ok;
}
