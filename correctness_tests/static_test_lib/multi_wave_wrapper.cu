// Multi-function waves: .wave(A, a_sel, B, b_sel, ...) (fixed cycle) and
// .wave(wave_phases(A, B, ...), schedule) (schedule picks each phase).
#include "multi_wave_wrapper.h"
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/wave.cuh>
#include "gallatin_allocator_inst.h"
#include <stdio.h>
#include <vector>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

static bool allocator_initialized = false;

void ensure_allocator_multi_wave() {
    if (!allocator_initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSynchronize();
        allocator_initialized = true;
    }
}

static TestExecutor* make_executor() {
    return TestExecutor::generate_on_device(3, 1000, 100, 64);
}

static constexpr uint32_t N = 1000;

// Non-commuting element updates: any reordering changes the result.
struct TimesThree {
    unsigned long long* v;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); v[i] = v[i] * 3ull; return wrap();
    }
};
struct PlusOne {
    unsigned long long* v;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); v[i] = v[i] + 1ull; return wrap();
    }
};
struct XorSeven {
    unsigned long long* v;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t, uint32_t) const {
        const uint64_t i = ctx.get_task_id(); v[i] = v[i] ^ 7ull; return wrap();
    }
};

// Cycle selectors over args (step, limit): the first function decides whether a
// new cycle starts; the last one advances the step.
struct SelStartCycle {
    __device__ uint32_t operator()(uint32_t& step, uint32_t& limit) const { return step < limit ? N : 0u; }
};
struct SelContinue {
    __device__ uint32_t operator()(uint32_t&, uint32_t&) const { return N; }
};
struct SelEndCycle {
    __device__ uint32_t operator()(uint32_t& step, uint32_t&) const { ++step; return N; }
};

static unsigned long long* make_v() {
    std::vector<unsigned long long> h(N);
    for (uint32_t i = 0; i < N; ++i) h[i] = i;
    unsigned long long* d; cudaMalloc(&d, N * sizeof(unsigned long long));
    cudaMemcpy(d, h.data(), N * sizeof(unsigned long long), cudaMemcpyHostToDevice);
    return d;
}
static int check_v(unsigned long long* d, const std::vector<int>& seq, const char* name) {
    std::vector<unsigned long long> h(N);
    cudaMemcpy(h.data(), d, N * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    for (uint32_t i = 0; i < N; ++i) {
        unsigned long long e = i;
        for (int f : seq) e = (f == 0) ? e * 3ull : (f == 1) ? e + 1ull : (e ^ 7ull);
        if (h[i] != e) {
            printf("%s: v[%u] = %llu, expected %llu (%zu phases)\n", name, i, h[i], e, seq.size());
            return 0;
        }
    }
    return 1;
}

int test_multi_wave_cycle_order() {
    ensure_allocator_multi_wave();
    TestExecutor* executor = make_executor();
    unsigned long long* v = make_v();
    const uint32_t limit = 50;   // 100 phases: several 32-phase batches
    auto f = flow(executor).wave(TimesThree{v}, SelStartCycle{}, PlusOne{v}, SelEndCycle{}).finalize();
    f.submit(0u, limit);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    std::vector<int> seq;
    for (uint32_t s = 0; s < limit; ++s) { seq.push_back(0); seq.push_back(1); }
    const int ok = check_v(v, seq, "cycle_order");
    cudaFree(v);
    TestExecutor::free_on_device(executor);
    return ok;
}

int test_multi_wave_three_function_cycle() {
    ensure_allocator_multi_wave();
    TestExecutor* executor = make_executor();
    unsigned long long* v = make_v();
    const uint32_t limit = 23;   // 69 phases
    auto f = flow(executor)
        .wave(TimesThree{v}, SelStartCycle{}, XorSeven{v}, SelContinue{}, PlusOne{v}, SelEndCycle{})
        .finalize();
    f.submit(0u, limit);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    std::vector<int> seq;
    for (uint32_t s = 0; s < limit; ++s) { seq.push_back(0); seq.push_back(2); seq.push_back(1); }
    const int ok = check_v(v, seq, "three_function_cycle");
    cudaFree(v);
    TestExecutor::free_on_device(executor);
    return ok;
}

// Schedule form: the schedule picks the function each phase (A, A, B, A, A, B, ...).
struct SchedAAB {
    __device__ WaveStep operator()(uint32_t& step, uint32_t& limit) const {
        if (step >= limit) return WaveStep{0, 0};
        const uint32_t fn = (step % 3u == 2u) ? 1u : 0u;
        ++step;
        return WaveStep{fn, N};
    }
};

int test_multi_wave_schedule_picks() {
    ensure_allocator_multi_wave();
    TestExecutor* executor = make_executor();
    unsigned long long* v = make_v();
    const uint32_t limit = 70;
    auto f = flow(executor).wave(wave_phases(TimesThree{v}, PlusOne{v}), SchedAAB{}).finalize();
    f.submit(0u, limit);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    std::vector<int> seq;
    for (uint32_t s = 0; s < limit; ++s) seq.push_back(s % 3u == 2u ? 1 : 0);
    const int ok = check_v(v, seq, "schedule_picks");
    cudaFree(v);
    TestExecutor::free_on_device(executor);
    return ok;
}

// Sync schedule: decides from a counter the phases increment. Exact only if it
// runs after the previous phase completed (a pre-evaluated batch would see 0).
struct CountUp {
    unsigned int* counter;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx&, uint32_t, uint32_t) const { atomicAdd(counter, 1u); return wrap(); }
};
struct CountUpTwice {
    unsigned int* counter;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx&, uint32_t, uint32_t) const { atomicAdd(counter, 2u); return wrap(); }
};
struct SchedUntil {
    unsigned int* counter;
    unsigned int target;
    __device__ WaveStep operator()(uint32_t& step, uint32_t&) const {
        const unsigned int c = *reinterpret_cast<volatile unsigned int*>(counter);
        if (c >= target) return WaveStep{0, 0};
        ++step;
        // Alternate by observed state: below half the target count by 1, above by 2.
        return WaveStep{c * 2u < target ? 0u : 1u, N};
    }
};

int test_multi_wave_sync_reads_phase_output() {
    ensure_allocator_multi_wave();
    TestExecutor* executor = make_executor();
    unsigned int* counter; cudaMalloc(&counter, sizeof(unsigned int)); cudaMemset(counter, 0, sizeof(unsigned int));
    const unsigned int target = 20u * N;
    auto f = flow(executor)
        .wave(wave_phases(CountUp{counter}, CountUpTwice{counter}), wave_sync(SchedUntil{counter, target}))
        .finalize();
    f.submit(0u, 0u);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    unsigned int h = 0; cudaMemcpy(&h, counter, sizeof(h), cudaMemcpyDeviceToHost);
    // 10 phases of +N (to target/2) then 5 phases of +2N: exactly target.
    const int ok = (h == target) ? 1 : 0;
    if (!ok) printf("sync_reads_phase_output: counter = %u, expected %u\n", h, target);
    cudaFree(counter);
    TestExecutor::free_on_device(executor);
    return ok;
}

// Continuation: the next operator sees the args after the terminating selector call.
struct StoreStep {
    unsigned int* out;
    template<typename Ctx>
    __device__ CudaTuple<uint32_t, uint32_t> operator()(Ctx&, uint32_t step, uint32_t limit) const {
        *out = step * 1000u + limit; return wrap(step, limit);
    }
};

int test_multi_wave_continuation_gets_final_args() {
    ensure_allocator_multi_wave();
    TestExecutor* executor = make_executor();
    unsigned long long* v = make_v();
    unsigned int* out; cudaMalloc(&out, sizeof(unsigned int)); cudaMemset(out, 0xff, sizeof(unsigned int));
    const uint32_t limit = 37;
    auto f = flow(executor)
        .wave(TimesThree{v}, SelStartCycle{}, PlusOne{v}, SelEndCycle{})
        .transform(StoreStep{out})
        .finalize();
    f.submit(0u, limit);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    unsigned int h = 0; cudaMemcpy(&h, out, sizeof(h), cudaMemcpyDeviceToHost);
    std::vector<int> seq;
    for (uint32_t s = 0; s < limit; ++s) { seq.push_back(0); seq.push_back(1); }
    int ok = check_v(v, seq, "continuation_gets_final_args");
    if (h != limit * 1000u + limit) { printf("continuation: got %u, expected %u\n", h, limit * 1000u + limit); ok = 0; }
    cudaFree(v); cudaFree(out);
    TestExecutor::free_on_device(executor);
    return ok;
}
