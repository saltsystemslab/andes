// SPDX-License-Identifier: BSD-3-Clause
// JIT autotune driver for andes flows.
//
// Spawns nvcc as a subprocess at runtime to compile per-variant cubins, then
// loads and launches them via the CUDA driver API. Gated by ANDES_AUTOTUNE
// at the CMake layer — the macro `ANDES_AUTOTUNE_ENABLED` is defined by the
// andes interface target only when the option is ON, so .autotune() is a
// compile-time static_assert otherwise.
//
// Key design choices:
//   - nvcc-subprocess (not NVRTC) so the JIT'd source can be full CUDA C++:
//     `<andes/andes.cuh>`, the user's `main()`, `std::vector`, etc. all
//     compile fine because nvcc emits only device code to the cubin and
//     parses host code without trying to lower it.
//   - The JIT source `#include`s the user's source file directly. Functor
//     definitions, the flow declaration, and any AOT-visible types are all
//     in scope. No __CUDACC_RTC__ guards, no source extraction.
//   - Mutation is per-holder type-string emission (holder_regen.cuh).
//   - Compile environment (arch, std, -I paths, -D defines, extra flags)
//     comes from CMake-injected defines on the andes interface target — so
//     the JIT compile matches the AOT compile exactly.
//   - Gallatin pool sharing across cubins: each JIT'd cubin has its own
//     gpu_singleton<...>::instance()::s storage. After cuModuleLoadData
//     we launch andes_seed_allocator to copy the AOT pool pointer into it,
//     same trick we proved in cudaJIT's jit_andes_alloc demo.

#ifndef ANDES_JIT_AUTOTUNER_CUH
#define ANDES_JIT_AUTOTUNER_CUH

#ifndef __CUDACC_RTC__

#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>
#include <unistd.h>   // getpid — PID-namespaced JIT temp files

#include <andes/utils/global_allocator.cuh>

namespace andes {

// ─── Capture the CMake-injected compile env ───────────────────────────
// The andes interface library populates these via generator expressions
// when ANDES_AUTOTUNE=ON. If they're missing, .autotune() static-asserts.
namespace autotune_env {

inline std::vector<std::string> split_(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, sep)) if (!tok.empty()) out.push_back(tok);
    return out;
}

struct CompileEnv {
    std::string arch;
    std::string std_ver;
    std::vector<std::string> extra_flags;
    std::vector<std::string> include_paths;
    std::vector<std::string> defines;
};

inline CompileEnv current() {
    CompileEnv e;
#ifdef CUDAJIT_ARCH_STR
    e.arch = CUDAJIT_ARCH_STR;
#endif
#ifdef CUDAJIT_STD_VER
    e.std_ver = CUDAJIT_STD_VER;
#endif
#ifdef CUDAJIT_EXTRA_FLAGS
    e.extra_flags = split_(CUDAJIT_EXTRA_FLAGS, ';');
#endif
#ifdef CUDAJIT_INCLUDE_PATHS
    e.include_paths = split_(CUDAJIT_INCLUDE_PATHS, ';');
#endif
#ifdef CUDAJIT_DEFINES
    e.defines = split_(CUDAJIT_DEFINES, ';');
#endif
    return e;
}

}  // namespace autotune_env

#define ANDES_AUTOTUNE_CHECK_DRIVER(x)                                       \
    do {                                                                     \
        CUresult _r = (x);                                                   \
        if (_r != CUDA_SUCCESS) {                                            \
            const char* _n = nullptr; cuGetErrorName(_r, &_n);               \
            std::fprintf(stderr, "[autotune] driver error %s at %s:%d: %s\n",\
                         _n ? _n : "?", __FILE__, __LINE__, #x);             \
            std::exit(1);                                                    \
        }                                                                    \
    } while (0)

// ─── A single autotune candidate after the sweep ──────────────────────
struct AutotuneConfig {
    // Keys are holder indices ("0", "1", "2", ...). Values are chosen block sizes.
    std::map<std::string, int> params;
};

class TunedKernel {
 public:
    TunedKernel(std::vector<char> cubin, AutotuneConfig cfg, double launch_ms,
                global_allocator_type* pool_to_seed = nullptr,
                std::string block_dim_key = "")
        : cubin_(std::move(cubin)),
          config_(std::move(cfg)),
          launch_ms_(launch_ms),
          block_dim_key_(std::move(block_dim_key)) {
        ANDES_AUTOTUNE_CHECK_DRIVER(cuModuleLoadData(&module_, cubin_.data()));
        if (pool_to_seed) seed_with(pool_to_seed);
    }
    TunedKernel(const TunedKernel&) = delete;
    TunedKernel& operator=(const TunedKernel&) = delete;
    TunedKernel(TunedKernel&& o) noexcept
        : cubin_(std::move(o.cubin_)), config_(std::move(o.config_)),
          launch_ms_(o.launch_ms_), module_(o.module_),
          block_dim_key_(std::move(o.block_dim_key_)) {
        o.module_ = nullptr;
    }
    ~TunedKernel() { if (module_) cuModuleUnload(module_); }

    CUfunction function(const char* name) const {
        CUfunction f;
        ANDES_AUTOTUNE_CHECK_DRIVER(cuModuleGetFunction(&f, module_, name));
        return f;
    }
    // The autotuner's andes_seed_allocator kernel is launched once per cubin
    // load to copy the AOT-side pool pointer into this cubin's gallatin
    // singleton storage. Without this, andes::global_malloc inside the JIT'd
    // cubin would return nullptr.
    void seed_with(global_allocator_type* pool_ptr) {
        CUfunction seed;
        ANDES_AUTOTUNE_CHECK_DRIVER(
            cuModuleGetFunction(&seed, module_, "andes_seed_allocator"));
        void* args[] = { &pool_ptr };
        ANDES_AUTOTUNE_CHECK_DRIVER(
            cuLaunchKernel(seed, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
        ANDES_AUTOTUNE_CHECK_DRIVER(cuCtxSynchronize());
    }

    int param(const std::string& key) const { return config_.params.at(key); }
    int block_dim() const { return config_.params.at(block_dim_key_); }
    const std::string& block_dim_key() const { return block_dim_key_; }
    const AutotuneConfig& config() const { return config_; }
    double launch_ms() const { return launch_ms_; }

 private:
    std::vector<char> cubin_;
    AutotuneConfig config_;
    double launch_ms_;
    CUmodule module_ = nullptr;
    std::string block_dim_key_;
};

// ─── The Autotuner ────────────────────────────────────────────────────
// Builder API. .autotune() on FinalizedFlow constructs this with the
// tunables auto-discovered + the source file from __builtin_FILE().
// Caller fills in the launch context (grid, args, optional repeats) and
// calls .run() to execute the sweep.
class Autotuner {
 public:
    Autotuner& source_file(std::string p) { source_path_ = std::move(p); return *this; }
    Autotuner& entry(std::string n)       { entry_ = std::move(n); return *this; }
    Autotuner& tune(std::string key, std::vector<int> candidates) {
        knobs_.emplace_back(std::move(key), std::move(candidates));
        return *this;
    }
    Autotuner& block_dim_from(std::string key) { block_dim_key_ = std::move(key); return *this; }
    Autotuner& grid(int g)               { grid_ = g; return *this; }
    Autotuner& repeats(int r)            { repeats_ = r; return *this; }
    Autotuner& args(std::vector<void*> a){ args_ = std::move(a); return *this; }
    Autotuner& shared_mem_per_thread(int b) { smem_per_thread_ = b; return *this; }
    Autotuner& pool(global_allocator_type* p) { pool_ptr_ = p; return *this; }
    // Optional override of the per-variant type-mutation source prefix
    // (set by FinalizedFlow::autotune via the holder regen machinery).
    Autotuner& source_prefix_builder(
            std::function<std::string(const AutotuneConfig&)> fn) {
        prefix_fn_ = std::move(fn);
        return *this;
    }

    TunedKernel run() {
        validate_();

        // Enumerate cartesian product of all tunable candidates
        std::vector<AutotuneConfig> configs;
        std::vector<std::pair<std::string, int>> stack;
        enumerate_(0, stack, configs);

        std::printf("[autotune] %zu candidates, entry=%s, arch=%s\n",
                    configs.size(), entry_.c_str(),
                    autotune_env::current().arch.c_str());
        std::printf("%-60s %-12s %-14s\n", "config", "compile(ms)", "launch(ms/it)");
        std::printf("------------------------------------------------------------ "
                    "------------ --------------\n");

        std::unique_ptr<TunedKernel> best;
        double total_compile_ms = 0.0;

        for (auto& cfg : configs) {
            auto t0 = std::chrono::steady_clock::now();
            std::vector<char> cubin = compile_(cfg);
            auto t1 = std::chrono::steady_clock::now();
            const double cms =
                std::chrono::duration<double, std::milli>(t1 - t0).count();
            total_compile_ms += cms;
            if (cubin.empty()) {
                std::printf("%-60s %-12.2f %-14s\n",
                            format_cfg_(cfg).c_str(), cms, "COMPILE-FAIL");
                continue;
            }

            CUmodule mod;
            ANDES_AUTOTUNE_CHECK_DRIVER(cuModuleLoadData(&mod, cubin.data()));
            seed_module_(mod);

            CUfunction k;
            ANDES_AUTOTUNE_CHECK_DRIVER(
                cuModuleGetFunction(&k, mod, entry_.c_str()));

            const int block = cfg.params.at(block_dim_key_);
            const double ms = time_(k, block);
            cuModuleUnload(mod);

            const bool fail = ms != ms;   // NaN check
            if (fail) {
                std::printf("%-60s %-12.2f %-14s\n",
                            format_cfg_(cfg).c_str(), cms, "RUN-FAIL");
            } else {
                std::printf("%-60s %-12.2f %-14.4f\n",
                            format_cfg_(cfg).c_str(), cms, ms);
            }

            if (!fail && (!best || ms < best->launch_ms())) {
                best = std::make_unique<TunedKernel>(
                    std::move(cubin), cfg, ms, pool_ptr_, block_dim_key_);
            }
        }

        if (!best) {
            std::fprintf(stderr, "[autotune] no candidate launched successfully\n");
            std::exit(1);
        }
        std::printf("\n[autotune] winner: %s @ %.4f ms/it (total nvcc %.1f ms across %zu)\n",
                    format_cfg_(best->config()).c_str(), best->launch_ms(),
                    total_compile_ms, configs.size());
        return std::move(*best);
    }

 private:
    void validate_() const {
        if (source_path_.empty()) {
            std::fprintf(stderr, "[autotune] source_file not set\n"); std::exit(1);
        }
        if (entry_.empty()) {
            std::fprintf(stderr, "[autotune] entry not set\n"); std::exit(1);
        }
        if (knobs_.empty()) {
            std::fprintf(stderr, "[autotune] no tunables declared\n"); std::exit(1);
        }
        if (block_dim_key_.empty()) {
            std::fprintf(stderr, "[autotune] block_dim_from(<key>) must be set\n");
            std::exit(1);
        }
        if (!pool_ptr_) {
            std::fprintf(stderr, "[autotune] .pool(...) must be set\n");
            std::exit(1);
        }
    }

    void enumerate_(size_t i,
                    std::vector<std::pair<std::string,int>>& stack,
                    std::vector<AutotuneConfig>& out) const {
        if (i == knobs_.size()) {
            AutotuneConfig c;
            for (auto& kv : stack) c.params[kv.first] = kv.second;
            out.push_back(std::move(c));
            return;
        }
        for (int v : knobs_[i].second) {
            stack.emplace_back(knobs_[i].first, v);
            enumerate_(i + 1, stack, out);
            stack.pop_back();
        }
    }

    // Spawn nvcc to compile a per-variant source string to a cubin.
    std::vector<char> compile_(const AutotuneConfig& cfg) const {
        auto env = autotune_env::current();

        // Per-variant JIT source. Prepended prefix is either the holder
        // regen's mutated type aliases (if set by FinalizedFlow::autotune)
        // or empty. The source file itself is #included so the user's
        // functors, flow declaration, and andes types are all in scope.
        std::string src;
        if (prefix_fn_) src += prefix_fn_(cfg);
        src += "#include \"" + source_path_ + "\"\n";

        // Write per-variant source + invoke nvcc.
        // Each cfg gets a unique filename so concurrent autotune runs don't collide.
        std::string tag;
        for (auto& kv : cfg.params) tag += "_" + kv.first + "_" + std::to_string(kv.second);
        // Per-process, TMPDIR-aware temp paths. Keying only on the config (as
        // before) collides when two processes/users autotune the same config in
        // world-writable /tmp on a shared machine; the PID namespaces them, and
        // $TMPDIR is honored for clusters whose /tmp is small or per-job. Files
        // are unlinked on every return path so runs don't leak temp files.
        const char* tmpdir_env = std::getenv("TMPDIR");
        const std::string tmpdir = (tmpdir_env && *tmpdir_env) ? std::string(tmpdir_env)
                                                               : std::string("/tmp");
        const std::string base = tmpdir + "/andes_jit_" + std::to_string((long long)getpid()) + tag;
        const std::string src_path  = base + ".cu";
        const std::string cubin_path = base + ".cubin";

        { std::ofstream f(src_path); if (!f) return {}; f << src; }

        std::ostringstream cmd;
        cmd << "nvcc -arch=" << env.arch
            << " --std=" << env.std_ver << " -cubin -rdc=true";
        for (auto& f : env.extra_flags) cmd << " " << f;
        for (auto& p : env.include_paths) cmd << " -I" << p;
        for (auto& d : env.defines) cmd << " -D" << d;
        cmd << " " << src_path << " -o " << cubin_path << " 2>&1";

        int rc = std::system(cmd.str().c_str());
        if (rc != 0) {
            std::fprintf(stderr, "[autotune] nvcc rc=%d on %s\n", rc, src_path.c_str());
            std::remove(src_path.c_str());
            return {};
        }

        std::ifstream cubin_file(cubin_path, std::ios::binary | std::ios::ate);
        if (!cubin_file) {
            std::remove(src_path.c_str());
            return {};
        }
        const std::streamsize n = cubin_file.tellg();
        cubin_file.seekg(0);
        std::vector<char> cubin(n);
        cubin_file.read(cubin.data(), n);
        cubin_file.close();
        std::remove(src_path.c_str());
        std::remove(cubin_path.c_str());
        return cubin;
    }

    void seed_module_(CUmodule mod) const {
        if (!mod) return;
        CUfunction seed;
        ANDES_AUTOTUNE_CHECK_DRIVER(
            cuModuleGetFunction(&seed, mod, "andes_seed_allocator"));
        auto pool_copy = pool_ptr_;
        void* args[] = { &pool_copy };
        ANDES_AUTOTUNE_CHECK_DRIVER(
            cuLaunchKernel(seed, 1, 1, 1, 1, 1, 1, 0, nullptr, args, nullptr));
        ANDES_AUTOTUNE_CHECK_DRIVER(cuCtxSynchronize());
    }

    double time_(CUfunction k, int block) const {
        const unsigned smem = static_cast<unsigned>(smem_per_thread_ * block);
        // warmup
        CUresult r = cuLaunchKernel(k, grid_, 1, 1, block, 1, 1,
                                    smem, nullptr,
                                    const_cast<void**>(args_.data()), nullptr);
        if (r != CUDA_SUCCESS) {
            const char* n = nullptr; cuGetErrorName(r, &n);
            std::fprintf(stderr, "[autotune] launch failed (%s) — skipping\n",
                         n ? n : "?");
            return std::numeric_limits<double>::quiet_NaN();
        }
        r = cuCtxSynchronize();
        if (r != CUDA_SUCCESS) {
            const char* n = nullptr; cuGetErrorName(r, &n);
            std::fprintf(stderr, "[autotune] sync failed (%s) — skipping\n",
                         n ? n : "?");
            return std::numeric_limits<double>::quiet_NaN();
        }

        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int i = 0; i < repeats_; ++i) {
            cuLaunchKernel(k, grid_, 1, 1, block, 1, 1,
                           smem, nullptr,
                           const_cast<void**>(args_.data()), nullptr);
        }
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a); cudaEventDestroy(b);
        return double(ms) / repeats_;
    }

    static std::string format_cfg_(const AutotuneConfig& cfg) {
        std::string s;
        bool first = true;
        for (auto& kv : cfg.params) {
            if (!first) s += " ";
            first = false;
            s += "h" + kv.first + "=" + std::to_string(kv.second);
        }
        return s;
    }

    std::string source_path_;
    std::string entry_;
    std::vector<std::pair<std::string, std::vector<int>>> knobs_;
    std::string block_dim_key_;
    int grid_ = 1;
    int repeats_ = 50;
    int smem_per_thread_ = 0;
    std::vector<void*> args_;
    global_allocator_type* pool_ptr_ = nullptr;
    std::function<std::string(const AutotuneConfig&)> prefix_fn_;
};

#undef ANDES_AUTOTUNE_CHECK_DRIVER

}  // namespace andes

#endif  // __CUDACC_RTC__
#endif  // ANDES_JIT_AUTOTUNER_CUH
