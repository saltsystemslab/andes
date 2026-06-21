// Correctness wrapper for the native .load() operator and the load_object /
// load_buffer helpers (include/andes/operations/load.cuh), plus the block>1
// inline first-group fast path that .load()'s close fusion relies on.
//
// Functors are kept at TU scope (not in an anonymous namespace) per the
// cudafe1-stub convention used by the other wrappers. Source data is plain
// cudaMallocManaged memory — device-accessible, which is all .load() requires.

#include "load_wrapper.h"
#include <andes/andes.cuh>
#include <andes/operations/load.cuh>
#include <andes/core/task_path.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

using namespace andes;

// Executor backend via test_executor.h (bulk-sync default; WS under -DANDES_TEST_WS_BACKEND).
#include "test_executor.h"

inline void ensure_allocator_load() {
    static bool load_allocator_initialized = false;
    if (!load_allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("ERROR during allocator init: %s\n", cudaGetErrorString(err));
        }
        load_allocator_initialized = true;
    }
}

// 32 queue buckets => max_threads_per_task = 2^31, comfortably covering every
// for_each spawn these tests issue (see load.cuh's queue-bucket note).
inline TestExecutor* make_load_executor() {
    return TestExecutor::generate_on_device(32, 1'000'000, 10'000, 1024);
}

// --- functors shared across the native-.load() tests ------------------------

// .load(fn): fn returns the host_span describing what to fetch. The seed
// parameter is a concrete `int` (not a generic template) — a generic operator()
// breaks the flow type tracer's deduction of LoadJob<T> through the .load()
// expansion (it can't pin the element type), so mirror the concrete form the
// load benchmarks use.
struct MakeHostSpan {
    const int* src;
    uint64_t   n;
    template <typename Ctx>
    __device__ andes::host_span<int> operator()(Ctx& ctx, int) const {
        return andes::host_span<int>{src, n};
    }
};

// Consumer of the device_span forwarded out of .load(): sum it and reclaim the
// global_malloc'd buffer on-device (ownership was transferred to us). Returns
// the sum as the flow result — exercising native .load() composing into a
// finalize_with_result() tail (the path the MakeJob/CopyJobSpan explicit
// return-type fix enables).
struct SumSpanAndFree {
    template <typename Ctx>
    __device__ andes::CudaTuple<uint64_t> operator()(Ctx& ctx, andes::device_span<int> s) const {
        uint64_t acc = 0;
        for (uint64_t i = 0; i < s.n; ++i) acc += static_cast<uint64_t>(s.data[i]);
        andes::global_free(s.data);
        return andes::wrap(acc);
    }
};

struct IdentityInt {
    template <typename Ctx>
    __device__ andes::CudaTuple<int> operator()(Ctx& ctx, int x) const { return andes::wrap(x); }
};

struct PassThroughInt {
    template <typename Ctx>
    __device__ andes::CudaTuple<int> operator()(Ctx& ctx, int x) const { return andes::wrap(x); }
};

// --- functors for the load_buffer dependent-flow test -----------------------

struct SpawnFanout {
    uint64_t n;
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int* buf) const { return DIMS<1>(n); }
};

struct ReadBufAt {
    template <typename Ctx>
    __device__ andes::CudaTuple<uint64_t> operator()(Ctx& ctx, int* buf) const {
        return andes::wrap(static_cast<uint64_t>(buf[ctx.get_task_id()]));
    }
};

struct SumU64 {
    __host__ __device__ static uint64_t identity() { return 0; }
    __device__ static uint64_t combine(uint64_t a, uint64_t b) { return a + b; }
    __device__ static void commit(uint64_t* acc, uint64_t v) {
        atomicAdd(reinterpret_cast<unsigned long long*>(acc), static_cast<unsigned long long>(v));
    }
};

// --- functors for the block>1 inline first-group test -----------------------

struct Pass {
    template <typename Ctx>
    __device__ andes::CudaTuple<int> operator()(Ctx& ctx, int x) const { return andes::wrap(x); }
};
struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int x) const { return DIMS<1>(x); }
};
struct EmitOne {
    template <typename Ctx>
    __device__ andes::CudaTuple<int> operator()(Ctx& ctx, int x) const { return andes::wrap(1); }
};
struct SumInt {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

// --- "complicated object": mixed-layout POD with a scalar of each width and an
// array member (32 bytes, 8-byte aligned). Exercises .load() for non-scalar T.
struct Widget {
    int      id;
    float    weight;
    uint64_t key;
    int      tags[4];
};

__host__ inline Widget make_widget(uint64_t i) {
    Widget w;
    w.id     = static_cast<int>(i * 3 + 1);
    w.weight = static_cast<float>(i) * 0.5f;
    w.key    = i * 1000ull + 7ull;
    for (int t = 0; t < 4; ++t) w.tags[t] = static_cast<int>(i) + t;
    return w;
}

// A derived per-widget quantity, computed identically on host and device so the
// reduce result is exactly predictable.
__host__ __device__ inline uint64_t widget_score(const Widget& w) {
    uint64_t s = static_cast<uint64_t>(w.id) + w.key;
    for (int t = 0; t < 4; ++t) s += static_cast<uint64_t>(w.tags[t]);
    return s;
}

struct MakeWidgetSpan {
    const Widget* src;
    uint64_t      n;
    template <typename Ctx>
    __device__ andes::host_span<Widget> operator()(Ctx& ctx, int) const {
        return andes::host_span<Widget>{src, n};
    }
};

struct SumWidgetScoresAndFree {
    template <typename Ctx>
    __device__ andes::CudaTuple<uint64_t> operator()(Ctx& ctx, andes::device_span<Widget> s) const {
        uint64_t acc = 0;
        for (uint64_t i = 0; i < s.n; ++i) acc += widget_score(s.data[i]);
        andes::global_free(s.data);
        return andes::wrap(acc);
    }
};

struct ExtractWidgetKey {
    template <typename Ctx>
    __device__ andes::CudaTuple<uint64_t> operator()(Ctx& ctx, Widget w) const {
        return andes::wrap(w.key);
    }
};

// ---------------------------------------------------------------------------

extern "C" void test_load_native_buffer(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    const uint64_t n = 4096;
    int* src = nullptr;
    cudaMallocManaged(&src, n * sizeof(int));
    uint64_t expected = 0;
    for (uint64_t i = 0; i < n; ++i) { src[i] = static_cast<int>(i + 1); expected += (i + 1); }

    auto fut = flow(exec)
        .load(MakeHostSpan{src, n})
        .transform(SumSpanAndFree{})
        .finalize_with_result()
        .submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = fut.get();
    *result = (got == expected) ? 1 : 0;
    if (!*result) printf("test_load_native_buffer: got %llu expected %llu\n",
                         (unsigned long long)got, (unsigned long long)expected);

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_native_in_chain(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    const uint64_t n = 1000;
    int* src = nullptr;
    cudaMallocManaged(&src, n * sizeof(int));
    uint64_t expected = 0;
    for (uint64_t i = 0; i < n; ++i) { src[i] = static_cast<int>(i + 1); expected += (i + 1); }

    auto fut = flow(exec)
        .transform(IdentityInt{})
        .load(MakeHostSpan{src, n})
        .transform(SumSpanAndFree{})
        .finalize_with_result()
        .submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = fut.get();
    *result = (got == expected) ? 1 : 0;
    if (!*result) printf("test_load_native_in_chain: got %llu expected %llu\n",
                         (unsigned long long)got, (unsigned long long)expected);

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_object_scalar(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    int* src = nullptr;
    cudaMallocManaged(&src, sizeof(int));
    *src = 4242;

    auto handle = andes::load_object(exec, src);                 // SubmissionHandle<int>
    auto out = flow(exec)
        .transform(PassThroughInt{})
        .finalize_with_result()
        .submit(handle);                                         // defers on the load
    exec->launch_tasks();
    cudaDeviceSynchronize();

    int got = out.get();
    *result = (got == 4242) ? 1 : 0;
    if (!*result) printf("test_load_object_scalar: got %d expected 4242\n", got);

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_buffer_copies_correctly(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    const uint64_t n = 4096;
    int* src = nullptr;
    cudaMallocManaged(&src, n * sizeof(int));
    for (uint64_t i = 0; i < n; ++i) src[i] = static_cast<int>(i * 2 + 1);

    auto loaded = andes::load_buffer(exec, src, n);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    std::vector<int> back(n);
    cudaMemcpy(back.data(), loaded.device_ptr(), n * sizeof(int), cudaMemcpyDeviceToHost);

    bool ok = true;
    for (uint64_t i = 0; i < n && ok; ++i) ok = (back[i] == src[i]);
    *result = ok ? 1 : 0;
    if (!ok) printf("test_load_buffer_copies_correctly: mismatch\n");

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_buffer_feeds_dependent(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    const uint64_t n = 2048;
    int* src = nullptr;
    cudaMallocManaged(&src, n * sizeof(int));
    uint64_t expected = 0;
    for (uint64_t i = 0; i < n; ++i) { src[i] = static_cast<int>(i + 1); expected += (i + 1); }

    auto loaded = andes::load_buffer(exec, src, n);
    auto out = flow(exec)
        .for_each(SpawnFanout{n})
        .transform(ReadBufAt{})
        .reduce(ReducerWrapper<SumU64>{})
        .finalize_with_result()
        .submit(loaded.future);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = out.get();
    *result = (got == expected) ? 1 : 0;
    if (!*result) printf("test_load_buffer_feeds_dependent: got %llu expected %llu\n",
                         (unsigned long long)got, (unsigned long long)expected);

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_block_inline_first_group(int* result) {
    ensure_allocator_load();

    // Compile-time: a uniform block-256 first group ending in for_each is
    // inline-safe and launches 256 threads (the path .load()'s close fusion
    // and any .block<N>() setup prefix depend on).
    {
        TestExecutor* d = nullptr;
        auto f = flow(d).transform(Pass{}).block<256>()
                        .for_each(SpawnN{}).block<256>()
                        .transform(EmitOne{})
                        .reduce(ReducerWrapper<SumInt>{});
        using TP = TaskPath<decltype(f), TestExecutor>;
        static_assert(TP::first_group_ends_with_for_each, "G0 must end with FOR_EACH");
        static_assert(TP::first_group_inline_safe, "uniform block>1 G0 ending in for_each must be inline-safe");
        static_assert(TP::first_group_block_size == 256, "inline run must launch 256 threads");
        static_assert(TP::first_group_block_uniform, "inline-safe G0 must be block-uniform");
    }

    TestExecutor* exec = make_load_executor();
    const int N = 1000;
    auto h = flow(exec).transform(Pass{}).block<256>()
                       .for_each(SpawnN{}).block<256>()
                       .transform(EmitOne{})
                       .reduce(ReducerWrapper<SumInt>{})
                       .finalize_with_result()
                       .submit(N);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    int got = h.get();
    *result = (got == N) ? 1 : 0;
    if (!*result) printf("test_load_block_inline_first_group: got %d expected %d\n", got, N);

    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_struct_native(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    const uint64_t n = 4096;
    Widget* src = nullptr;
    cudaMallocManaged(&src, n * sizeof(Widget));
    uint64_t expected = 0;
    for (uint64_t i = 0; i < n; ++i) { src[i] = make_widget(i); expected += widget_score(src[i]); }

    auto fut = flow(exec)
        .load(MakeWidgetSpan{src, n})
        .transform(SumWidgetScoresAndFree{})
        .finalize_with_result()
        .submit(0);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = fut.get();
    *result = (got == expected) ? 1 : 0;
    if (!*result) printf("test_load_struct_native: got %llu expected %llu\n",
                         (unsigned long long)got, (unsigned long long)expected);

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_object_struct(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    Widget* src = nullptr;
    cudaMallocManaged(&src, sizeof(Widget));
    *src = make_widget(99);
    uint64_t expected = src->key;

    auto handle = andes::load_object(exec, src);                 // SubmissionHandle<Widget>
    auto out = flow(exec)
        .transform(ExtractWidgetKey{})
        .finalize_with_result()
        .submit(handle);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    uint64_t got = out.get();
    *result = (got == expected) ? 1 : 0;
    if (!*result) printf("test_load_object_struct: got %llu expected %llu\n",
                         (unsigned long long)got, (unsigned long long)expected);

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_buffer_struct(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    const uint64_t n = 3000;
    Widget* src = nullptr;
    cudaMallocManaged(&src, n * sizeof(Widget));
    for (uint64_t i = 0; i < n; ++i) src[i] = make_widget(i * 2 + 1);

    auto loaded = andes::load_buffer(exec, src, n);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    std::vector<Widget> back(n);
    cudaMemcpy(back.data(), loaded.device_ptr(), n * sizeof(Widget), cudaMemcpyDeviceToHost);

    bool ok = true;
    for (uint64_t i = 0; i < n && ok; ++i) {
        ok = back[i].id == src[i].id && back[i].weight == src[i].weight &&
             back[i].key == src[i].key &&
             back[i].tags[0] == src[i].tags[0] && back[i].tags[1] == src[i].tags[1] &&
             back[i].tags[2] == src[i].tags[2] && back[i].tags[3] == src[i].tags[3];
    }
    *result = ok ? 1 : 0;
    if (!ok) printf("test_load_buffer_struct: field mismatch\n");

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}

extern "C" void test_load_buffer_double(int* result) {
    ensure_allocator_load();
    TestExecutor* exec = make_load_executor();

    const uint64_t n = 4096;
    double* src = nullptr;
    cudaMallocManaged(&src, n * sizeof(double));
    for (uint64_t i = 0; i < n; ++i) src[i] = static_cast<double>(i) * 1.5 + 0.25;

    auto loaded = andes::load_buffer(exec, src, n);
    exec->launch_tasks();
    cudaDeviceSynchronize();

    std::vector<double> back(n);
    cudaMemcpy(back.data(), loaded.device_ptr(), n * sizeof(double), cudaMemcpyDeviceToHost);

    bool ok = true;
    for (uint64_t i = 0; i < n && ok; ++i) ok = (back[i] == src[i]);
    *result = ok ? 1 : 0;
    if (!ok) printf("test_load_buffer_double: value mismatch\n");

    cudaFree(src);
    TestExecutor::free_on_device(exec);
}
