// Proof of concept for the .submit_autotune() architecture.
//
// Validates the critical cross-binary boundary: a JIT-compiled .so contains
// a DIFFERENT andes flow definition. The AOT host:
//   1. Builds its executor normally.
//   2. Runs a baseline flow A through the executor (sanity check).
//   3. Spawns nvcc to compile a JIT source file to a .so.
//   4. dlopen's the .so.
//   5. Calls a host function exported by the .so, handing it the SAME
//      AOT-allocated executor pointer.
//   6. The .so constructs a different flow B against that executor,
//      submits its tasks, runs them through executor->launch_tasks().
//   7. The AOT executor's dispatch kernel virtual-dispatches into the .so's
//      task code.
//
// If this runs end-to-end, the architecture for .submit_autotune() works:
// per-variant .so's, each pushing their own (mutated) tasks into the shared
// AOT executor.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <sstream>
#include <string>
#include <dlfcn.h>

// ─── Functors: A is AOT, B is what the JIT'd .so will use ─────────────
struct GenRange {
    template<typename Context>
    __device__ andes::DIMS<1> operator()(Context& ctx, int n) const {
        return andes::DIMS<1>(10);
    }
};
struct AddOne {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context& ctx, int x) const {
        return andes::wrap(x + 1);
    }
};
struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

// ─── The JIT source: a different flow B that the .so will construct ───
// At runtime we write this to /tmp/, spawn nvcc -shared, dlopen.
constexpr const char* kJitSource = R"CUDA(
#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>

// "Mutated" functor — multiplies instead of adding. Proves the JIT'd code
// is genuinely independent of AOT's; the result differs measurably.
struct MulTwo {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context& ctx, int x) const {
        return andes::wrap(x * 2);
    }
};
struct GenRangeJit {
    template<typename Context>
    __device__ andes::DIMS<1> operator()(Context& ctx, int n) const {
        return andes::DIMS<1>(10);
    }
};
struct SumReducerJit {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

// Entry point the AOT host calls via dlsym. Takes the AOT executor pointer
// AND the AOT-side gallatin pool pointer (because this .so's cubin has its
// own gpu_singleton<...>::instance()::s that needs seeding before any
// allocator-using code runs).
using ExecutorT = andes::Executor<andes::GpuTaskBase*>;
using PoolT     = andes::global_allocator_type;

extern "C"
int andes_jit_run_flow_b(ExecutorT* exec, PoolT* pool, int input) {
    // Seed this .so's gallatin singleton with the AOT-side pool.
    andes::global_gallatin_singleton::write_instance(pool);

    auto flow_b = andes::flow(exec)
        .for_each(GenRangeJit{})
        .transform(MulTwo{})
        .reduce(andes::ReducerWrapper<SumReducerJit>{});
    auto finalized = flow_b.finalize_with_result();
    auto handle = finalized.submit(input);
    exec->launch_tasks();
    int result = handle.get();
    return result;
}
)CUDA";

// ─── Driver ────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const int input = 5;
    std::printf("== AOT init (8 GB gallatin pool) ==\n");
    andes::init_global_allocator(8ULL << 30, /*seed=*/42, /*print_info=*/false);

    using ExecutorT = andes::Executor<andes::GpuTaskBase*>;
    ExecutorT* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);

    // --- 1. Run a baseline AOT flow to confirm the executor works -------
    std::printf("\n== AOT baseline: flow A (AddOne) ==\n");
    auto flow_a = andes::flow(exec)
        .for_each(GenRange{})
        .transform(AddOne{})
        .reduce(andes::ReducerWrapper<SumReducer>{});
    auto fin_a = flow_a.finalize_with_result();
    auto handle_a = fin_a.submit(input);
    exec->launch_tasks();
    int result_a = handle_a.get();
    // 10 for_each tasks * (input+1) summed
    const int expected_a = 10 * (input + 1);
    std::printf("  result=%d expected=%d -> %s\n", result_a, expected_a,
                result_a == expected_a ? "PASS" : "FAIL");

    // --- 2. Write the JIT source ----------------------------------------
    std::printf("\n== JIT: write source to /tmp/ ==\n");
    const std::string src_path = "/tmp/andes_jit_flow_b.cu";
    const std::string so_path  = "/tmp/andes_jit_flow_b.so";
    {
        std::ofstream f(src_path);
        f << kJitSource;
    }

    // --- 3. Spawn nvcc -shared to compile the .so -----------------------
    // Compile env mirrors what andes' interface lib injects in a real
    // CMake integration. Hardcoded for the demo.
    std::ostringstream cmd;
    cmd << "nvcc -arch=sm_120 --std=c++20 -shared -Xcompiler -fPIC -rdc=true"
        << " --extended-lambda --expt-relaxed-constexpr"
        << " -I" << ANDES_INC
        << " -I" << GALLATIN_INC
        << " -I" << GPU_ERROR_INC
        << " " << src_path
        << " -o " << so_path
        << " 2>&1";
    std::printf("  cmd: %s\n", cmd.str().c_str());

    auto t0 = std::chrono::steady_clock::now();
    int rc = std::system(cmd.str().c_str());
    auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  rc=%d took %.1f ms\n", rc, ms);
    if (rc != 0) { std::fprintf(stderr, "nvcc failed\n"); return 1; }

    // --- 4. dlopen + dlsym ---------------------------------------------
    std::printf("\n== JIT: dlopen + dlsym ==\n");
    void* handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!handle) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }

    using JitFn = int(*)(ExecutorT*, andes::global_allocator_type*, int);
    JitFn jit_fn = reinterpret_cast<JitFn>(
        dlsym(handle, "andes_jit_run_flow_b"));
    if (!jit_fn) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }
    std::printf("  loaded andes_jit_run_flow_b @ %p\n", (void*)jit_fn);

    // --- 5. Call the JIT'd function with the AOT executor* + pool* -------
    auto* pool = andes::global_gallatin_singleton::read_instance();
    std::printf("\n== JIT: call jit_fn(exec, pool=%p, %d) ==\n", (void*)pool, input);
    int result_b = jit_fn(exec, pool, input);
    // 10 for_each tasks * (input*2) summed
    const int expected_b = 10 * (input * 2);
    std::printf("  result=%d expected=%d -> %s\n", result_b, expected_b,
                result_b == expected_b ? "PASS" : "FAIL");

    dlclose(handle);

    std::printf("\n== VERDICT ==\n");
    std::printf("  AOT flow A:  %s\n", result_a == expected_a ? "PASS" : "FAIL");
    std::printf("  JIT flow B:  %s  (different flow, same executor)\n",
                result_b == expected_b ? "PASS" : "FAIL");

    return (result_a == expected_a && result_b == expected_b) ? 0 : 1;
}
