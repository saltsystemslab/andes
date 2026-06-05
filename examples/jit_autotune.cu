// JIT autotune demo, end-to-end.
//
// Builds on jit_proof.cu (which proved cross-binary task execution works).
// Here the autotune sweep runs:
//   1. User declares an andes flow normally, with `.block_range<32, 256>()`
//      on the tunable step. (block_range is just a template-args-only method
//      here — no macro magic, no LineTag yet. We pass the explicit chosen
//      block-size into the JIT .so via a per-variant `using` alias.)
//   2. For each variant block_size ∈ {32, 64, 128, 256}, the demo generates
//      a per-variant JIT .cu source that constructs the SAME flow shape but
//      with `.block<N>()` instead of `.block_range<>()`, then nvcc-compiles
//      to .so, dlopens, calls, times.
//   3. The winner is picked by min ms/it. Verification re-runs the winner.
//
// The user-side code change is ONE thing: their flow construction lives in
// a function (the factory) so the JIT'd .so can call it. The factory is a
// template on `BlockSize` so the autotuner instantiates each variant by
// just calling the factory with the right template arg. No source-text
// surgery, no macro tags — pure C++ templates + nvcc subprocess.

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

// ─── Functors ────────────────────────────────────────────────────────────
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

// ─── Factory: parameterized by the tunable block size ───────────────────
// The .block<BlockSize>() call bakes the chosen value into the holder's
// template instantiation. Per-variant JIT .so's call this with different
// BlockSize values. The AOT main can also call it with whatever default
// (here: 256, the .block_range max).
using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

template<int BlockSize>
auto build_tunable_flow(ExecutorT* exec) {
    return andes::flow(exec)
        .for_each(GenRange{})
        .transform(andes::op(AddOne{}).template block<BlockSize>())
        .reduce(andes::ReducerWrapper<SumReducer>{})
        .finalize_with_result();
}

// ─── JIT source template ────────────────────────────────────────────────
// Each variant is just: include user.cu (for functors + factory),
// instantiate the factory at the variant's BlockSize, run, return result.
// Note no AutotuneOverride or LineTag mechanism needed — template arg
// substitution does it.
constexpr const char* kJitSourceTemplate = R"CUDA(
#define ANDES_JIT_AUTOTUNE_VARIANT 1
#include "%s"

using PoolT = andes::global_allocator_type;

extern "C" int andes_jit_variant_%d(ExecutorT* exec, PoolT* pool, int input) {
    andes::global_gallatin_singleton::write_instance(pool);
    auto f = build_tunable_flow<%d>(exec);
    auto handle = f.submit(input);
    exec->launch_tasks();
    return handle.get();
}
)CUDA";

// Everything below is AOT-driver-only. The JIT'd .so re-#includes this file
// just to pick up the functors + factory above, and defines this macro so
// the driver code (which uses ANDES_INC/GALLATIN_INC/GPU_ERROR_INC macros
// injected by the AOT build) is excluded.
#ifndef ANDES_JIT_AUTOTUNE_VARIANT

// ─── Helpers ────────────────────────────────────────────────────────────
namespace {

std::string format_str(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt);
    va_list ap2; va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, fmt, ap);
    va_end(ap);
    std::string s(n + 1, '\0');
    std::vsnprintf(s.data(), s.size(), fmt, ap2);
    va_end(ap2);
    s.resize(n);
    return s;
}

bool write_file(const std::string& path, const std::string& content) {
    std::ofstream f(path); if (!f) return false; f << content; return true;
}

}  // namespace

// ─── Driver ─────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    const int input = 5;
    std::printf("== AOT init ==\n");
    andes::init_global_allocator(8ULL << 30, /*seed=*/42, /*print_info=*/false);
    auto* pool = andes::global_gallatin_singleton::read_instance();
    const int expected = 10 * (input + 1);

    // --- Baseline AOT run with default block_size = 16 -----------------
    // Uses a dedicated executor so JIT sweep starts from clean state.
    int baseline_result = 0;
    {
        std::printf("\n== AOT baseline (block=16) ==\n");
        ExecutorT* exec_aot = ExecutorT::generate_on_device(10, 1000, 100, 64);
        auto base_flow = build_tunable_flow<16>(exec_aot);
        auto base_handle = base_flow.submit(input);
        exec_aot->launch_tasks();
        baseline_result = base_handle.get();
        std::printf("  result=%d expected=%d -> %s\n",
                    baseline_result, expected,
                    baseline_result == expected ? "PASS" : "FAIL");
        ExecutorT::free_on_device(exec_aot);
    }

    // --- JIT sweep over variants ---------------------------------------
    // andes' `.block<N>()` means N CUDA blocks PER TASK, not threads-per-block.
    // The autotune_example sweeps {1, 2, 4, 8, 16} — same scale here.
    const std::vector<int> candidates = {1, 2, 4, 8, 16};
    std::printf("\n== JIT sweep over block_size variants ==\n");
    std::printf("%-10s %-12s %-14s %-10s\n",
                "block", "compile(ms)", "run+launch(ms)", "result");
    std::printf("---------- ------------ -------------- ----------\n");

    struct VariantResult {
        int  block;
        double compile_ms;
        double run_ms;
        int  result;
        bool ok;
    };
    std::vector<VariantResult> results;

    for (int block : candidates) {
        // 1. Write per-variant JIT source
        // SELF_SRC must be an absolute path; injected via -DSELF_SRC=... by sbatch.
#ifndef SELF_SRC
#define SELF_SRC __FILE__
#endif
        std::string src = format_str(kJitSourceTemplate,
                                     SELF_SRC, block, block);
        const std::string src_path  = "/tmp/andes_autotune_v" + std::to_string(block) + ".cu";
        const std::string so_path   = "/tmp/andes_autotune_v" + std::to_string(block) + ".so";
        write_file(src_path, src);

        // 2. Compile via nvcc -shared
        std::ostringstream cmd;
        cmd << "nvcc -arch=sm_120 --std=c++20 -shared -Xcompiler -fPIC -rdc=true"
            << " --extended-lambda --expt-relaxed-constexpr"
            << " -I" << ANDES_INC
            << " -I" << GALLATIN_INC
            << " -I" << GPU_ERROR_INC
            << " " << src_path << " -o " << so_path
            << " > /tmp/andes_autotune_v" << block << ".log 2>&1";

        auto t0 = std::chrono::steady_clock::now();
        int rc = std::system(cmd.str().c_str());
        auto t1 = std::chrono::steady_clock::now();
        const double compile_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (rc != 0) {
            std::printf("%-10d %-12.2f FAIL (nvcc rc=%d) — see /tmp/andes_autotune_v%d.log\n",
                        block, compile_ms, rc, block);
            // Dump the log to stdout so it ends up in the sbatch log
            std::ifstream lf("/tmp/andes_autotune_v" + std::to_string(block) + ".log");
            std::string line;
            int n = 0;
            while (std::getline(lf, line) && n < 30) {
                std::printf("   | %s\n", line.c_str());
                ++n;
            }
            results.push_back({block, compile_ms, 0, -1, false});
            continue;
        }

        // 3. dlopen + dlsym
        // RTLD_LOCAL: keep each .so's symbols isolated. With RTLD_GLOBAL,
        // the first .so loaded "wins" and subsequent .so's resolve their
        // `andes::*` statics (ActiveHandleManager::instance, the gallatin
        // gpu_singleton, etc.) to the first .so's copies — which already
        // hold variant-1's state by the time variant-2 runs.
        void* h = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) {
            std::printf("%-10d %-12.2f FAIL (dlopen: %s)\n", block, compile_ms, dlerror());
            results.push_back({block, compile_ms, 0, -1, false});
            continue;
        }
        std::string sym = "andes_jit_variant_" + std::to_string(block);
        using JitFn = int(*)(ExecutorT*, andes::global_allocator_type*, int);
        JitFn fn = reinterpret_cast<JitFn>(dlsym(h, sym.c_str()));
        if (!fn) {
            std::printf("%-10d %-12.2f FAIL (dlsym: %s)\n", block, compile_ms, dlerror());
            results.push_back({block, compile_ms, 0, -1, false});
            dlclose(h);
            continue;
        }

        // 4. Fresh executor per variant — sidesteps the cross-.so handle-
        //    manager / queue-state interactions that show up when the same
        //    executor is reused across multiple dlopen'd .so's. This is
        //    also what a real .submit_autotune() should do: isolated timing
        //    per variant, no cross-talk.
        ExecutorT* exec_v = ExecutorT::generate_on_device(10, 1000, 100, 64);

        auto r0 = std::chrono::steady_clock::now();
        int result = fn(exec_v, pool, input);
        auto r1 = std::chrono::steady_clock::now();

        ExecutorT::free_on_device(exec_v);
        const double run_ms =
            std::chrono::duration<double, std::milli>(r1 - r0).count();

        const bool ok = (result == expected);
        std::printf("%-10d %-12.2f %-14.4f %-10d%s\n",
                    block, compile_ms, run_ms, result, ok ? "" : "  ← MISMATCH");
        results.push_back({block, compile_ms, run_ms, result, ok});

        // Note: NOT calling dlclose because the AOT executor may still hold
        // references to vtables in the .so. Cleanup at process exit.
    }

    // --- Pick winner ----------------------------------------------------
    VariantResult* winner = nullptr;
    for (auto& r : results) {
        if (!r.ok) continue;
        if (!winner || r.run_ms < winner->run_ms) winner = &r;
    }
    std::printf("\n== VERDICT ==\n");
    std::printf("  baseline (AOT, block=16): %d  (expected %d)\n",
                baseline_result, expected);
    if (winner) {
        std::printf("  JIT winner: block=%d at %.4f ms (compile %.2f ms)\n",
                    winner->block, winner->run_ms, winner->compile_ms);
    } else {
        std::printf("  no JIT variant succeeded\n");
    }

    int passed = 0;
    for (auto& r : results) if (r.ok) ++passed;
    std::printf("  %d/%zu variants correct\n", passed, results.size());

    return (baseline_result == expected && winner) ? 0 : 1;
}

#endif  // !ANDES_JIT_AUTOTUNE_VARIANT
