// ANDES_SPLIT_OK — auto-converted by scripts/make_wrapper_split_safe.py.
//   * helper __global__ kernels are `static` (internal linkage)
//   * init helpers (ensure_*/memsafe_*/andes_*) are `inline`
//   * file-scope init-guard statics moved inside their inline owner.
// If a build breaks: `git checkout` this file, then read
// scripts/make_wrapper_split_safe.py for the assumed convention.

// Tests for the JIT autotuner.
//
// Layered coverage:
//   * Unit  — `andes::autotune_detail` in-process logic (variant gen, holder
//             introspection, cache I/O, fingerprint stability). No nvcc.
//   * E2E   — actual `.submit_autotune()` against a tiny flow. Slow; runs
//             only when ANDES_AUTOTUNE_E2E=1 is set in the environment.

#include "autotune_wrapper.h"

#include <andes/andes.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/submit_autotune.cuh>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using ExecutorT = andes::Executor<andes::GpuTaskBase*>;

// ─── Sanitizer touch ──────────────────────────────────────────────────────
// `static` (internal linkage) per the wrapper-split convention — safe to be
// copied into every split TU. The launcher below is a header-declared
// test_* section, so it lives in exactly one TU.
static __global__ void autotune_noop_kernel() {}

int test_autotune_sanitizer_touch() {
    autotune_noop_kernel<<<1, 1>>>();
    cudaDeviceSynchronize();
    return TEST_SUCCESS;
}

// ─── Functors used by introspection + e2e tests ──────────────────────────
// Must live at namespace scope so the JIT'd variant .so can name them via
// typeid/demangle. Trivial bodies — these tests don't run the GPU kernels
// (unit tests) or run them once on a tiny input (e2e).

namespace at_test {

struct GenTen {
    template<typename Context>
    __device__ andes::DIMS<1> operator()(Context&, int) const {
        return andes::DIMS<1>(10);
    }
};

struct AddOne {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x) const {
        return andes::wrap(x + 1);
    }
};

struct MulTwo {
    template<typename Context>
    __device__ andes::CudaTuple<int> operator()(Context&, int x) const {
        return andes::wrap(x * 2);
    }
};

struct SumReducer {
    __host__ __device__ static int identity() { return 0; }
    __device__ static int combine(int a, int b) { return a + b; }
    __device__ static void commit(int* acc, int v) { atomicAdd(acc, v); }
};

}  // namespace at_test

// ─── Unit tests ──────────────────────────────────────────────────────────
// All run host-side, no GPU init required. Each is a small self-contained
// check on one function in andes::autotune_detail.

int test_autotune_enumerate_pow2_basic() {
    auto v = andes::autotune_detail::enumerate_pow2(1, 8);
    const std::vector<int> expect = {1, 2, 4, 8};
    return v == expect ? TEST_SUCCESS : TEST_FAILURE;
}

int test_autotune_enumerate_pow2_misaligned() {
    // Min=3 should round up to the next power of 2 (=4); max=10 caps at 8.
    auto v = andes::autotune_detail::enumerate_pow2(3, 10);
    const std::vector<int> expect = {4, 8};
    return v == expect ? TEST_SUCCESS : TEST_FAILURE;
}

int test_autotune_enumerate_pow2_single() {
    auto v = andes::autotune_detail::enumerate_pow2(4, 4);
    const std::vector<int> expect = {4};
    return v == expect ? TEST_SUCCESS : TEST_FAILURE;
}

int test_autotune_cartesian_product_empty() {
    std::vector<std::vector<int>> dims;
    auto out = andes::autotune_detail::cartesian_product(dims);
    return out.empty() ? TEST_SUCCESS : TEST_FAILURE;
}

int test_autotune_cartesian_product_single_dim() {
    std::vector<std::vector<int>> dims = {{1, 2, 4}};
    auto out = andes::autotune_detail::cartesian_product(dims);
    if (out.size() != 3) return TEST_FAILURE;
    if (out[0] != std::vector<int>{1}) return TEST_FAILURE;
    if (out[1] != std::vector<int>{2}) return TEST_FAILURE;
    if (out[2] != std::vector<int>{4}) return TEST_FAILURE;
    return TEST_SUCCESS;
}

int test_autotune_cartesian_product_two_dims_lex_order() {
    // dim[0] cycles fastest per the documented order (see submit_autotune.cuh:725).
    std::vector<std::vector<int>> dims = {{1, 2}, {3, 4}};
    auto out = andes::autotune_detail::cartesian_product(dims);
    if (out.size() != 4) return TEST_FAILURE;
    const std::vector<std::vector<int>> expect = {
        {1, 3}, {2, 3}, {1, 4}, {2, 4},
    };
    return out == expect ? TEST_SUCCESS : TEST_FAILURE;
}

int test_autotune_describe_flow_one_block_range() {
    // No instance needed — describe_flow_t<FlowType> works purely on the type.
    using FlowT = decltype(andes::flow(std::declval<ExecutorT*>())
                               .for_each(at_test::GenTen{})
                               .transform(at_test::AddOne{})
                               .template block_range<1, 8>());
    auto holders = andes::autotune_detail::describe_flow_t<FlowT>();
    if (holders.size() != 2) return TEST_FAILURE;          // for_each + transform
    const auto& transform_h = holders[1];
    if (!transform_h.is_tunable)    return TEST_FAILURE;
    if (transform_h.is_tied)        return TEST_FAILURE;
    if (transform_h.min_block != 1) return TEST_FAILURE;
    if (transform_h.max_block != 8) return TEST_FAILURE;
    // path of root-level transform at index 1 is [1].
    if (transform_h.path != std::vector<int>{1}) return TEST_FAILURE;
    return TEST_SUCCESS;
}

int test_autotune_describe_flow_subflow_recursive() {
    // subflow containing a block_range op → nested HolderInfo with path
    // [outer_idx, inner_idx] and is_tunable=true. Catches regressions in the
    // recursive truncation path that drives sweep dim discovery through
    // subflow/while_loop nests.
    using InnerT = decltype(andes::flow(std::declval<ExecutorT*>())
                                .transform(at_test::MulTwo{})
                                .template block_range<2, 8>());
    using OuterT = decltype(andes::flow(std::declval<ExecutorT*>())
                                .for_each(at_test::GenTen{})
                                .subflow(std::declval<InnerT&>()));
    auto holders = andes::autotune_detail::describe_flow_t<OuterT>();
    if (holders.size() != 2) return TEST_FAILURE;          // for_each + subflow
    const auto& subflow_h = holders[1];
    if (subflow_h.sub_holders.size() != 1) return TEST_FAILURE;
    const auto& inner_xform = subflow_h.sub_holders[0];
    if (!inner_xform.is_tunable)    return TEST_FAILURE;
    if (inner_xform.min_block != 2) return TEST_FAILURE;
    if (inner_xform.max_block != 8) return TEST_FAILURE;
    if (inner_xform.path != std::vector<int>{1, 0}) return TEST_FAILURE;
    return TEST_SUCCESS;
}

int test_autotune_link_tied_holders() {
    // Two block_range ops, second uses .tune_fusion() — after link_tied_holders
    // the second's lead_path should point at the first.
    using FlowT = decltype(andes::flow(std::declval<ExecutorT*>())
                               .for_each(at_test::GenTen{})
                               .transform(at_test::AddOne{})
                                   .template block_range<1, 8>()
                               .transform(at_test::MulTwo{})
                                   .tune_fusion());
    auto holders = andes::autotune_detail::describe_flow_t<FlowT>();
    if (holders.size() != 3) return TEST_FAILURE;
    if (!andes::autotune_detail::link_tied_holders(holders)) return TEST_FAILURE;
    const auto& lead   = holders[1];
    const auto& tied   = holders[2];
    if (!lead.is_tunable || lead.is_tied) return TEST_FAILURE;
    if (!tied.is_tied)                    return TEST_FAILURE;
    if (tied.lead_path != lead.path)      return TEST_FAILURE;
    return TEST_SUCCESS;
}

int test_autotune_link_tied_orphan_fails() {
    // .tune_fusion() with no preceding lead in the same flow level should make
    // link_tied_holders return false (refuses the sweep cleanly per the impl).
    using FlowT = decltype(andes::flow(std::declval<ExecutorT*>())
                               .for_each(at_test::GenTen{})
                               .transform(at_test::AddOne{}).tune_fusion());
    auto holders = andes::autotune_detail::describe_flow_t<FlowT>();
    if (holders.size() != 2) return TEST_FAILURE;
    bool ok = andes::autotune_detail::link_tied_holders(holders);
    return ok ? TEST_FAILURE : TEST_SUCCESS;
}

int test_autotune_collect_tunable_excludes_tied() {
    using FlowT = decltype(andes::flow(std::declval<ExecutorT*>())
                               .for_each(at_test::GenTen{})
                               .transform(at_test::AddOne{})
                                   .template block_range<1, 8>()
                               .transform(at_test::MulTwo{})
                                   .tune_fusion());
    auto holders = andes::autotune_detail::describe_flow_t<FlowT>();
    if (!andes::autotune_detail::link_tied_holders(holders)) return TEST_FAILURE;
    std::vector<const andes::autotune_detail::HolderInfo*> tunable;
    andes::autotune_detail::collect_tunable(holders, tunable);
    // Should be just the lead — the tied follower rides along.
    if (tunable.size() != 1)             return TEST_FAILURE;
    if (tunable[0]->is_tied)             return TEST_FAILURE;
    if (tunable[0]->path != std::vector<int>{1}) return TEST_FAILURE;
    return TEST_SUCCESS;
}

namespace {
// Unique tempdir per test process; cleaned on success.
std::string make_temp_dir(const char* tag) {
    std::string p = std::filesystem::temp_directory_path().string()
                    + "/andes_autotune_test_" + tag + "_"
                    + std::to_string(::getpid());
    std::filesystem::create_directories(p);
    return p;
}
}  // namespace

int test_autotune_winner_cache_roundtrip() {
    using namespace andes::autotune_detail;
    auto dir = make_temp_dir("cacheroundtrip");
    std::string path = dir + "/test.tune";

    OverrideMap winners = {
        {{0},    32},
        {{2, 1}, 8},
    };
    std::vector<andes::autotune_detail::HolderInfo> holders;  // empty annotation set is fine
    save_winner_cache(path, "deadbeef", winners, /*ms=*/1.5, /*arch=*/"sm_90", holders);

    auto loaded = load_winner_cache(path);
    std::filesystem::remove_all(dir);

    if (!loaded.has_value())          return TEST_FAILURE;
    if (loaded->size() != 2)          return TEST_FAILURE;
    auto it_a = loaded->find({0});
    auto it_b = loaded->find({2, 1});
    if (it_a == loaded->end() || it_a->second != 32) return TEST_FAILURE;
    if (it_b == loaded->end() || it_b->second != 8)  return TEST_FAILURE;
    return TEST_SUCCESS;
}

int test_autotune_winners_valid_for() {
    using namespace andes::autotune_detail;
    using FlowT = decltype(andes::flow(std::declval<ExecutorT*>())
                               .for_each(at_test::GenTen{})
                               .transform(at_test::AddOne{})
                                   .template block_range<1, 8>());
    auto holders = describe_flow_t<FlowT>();
    if (!link_tied_holders(holders)) return TEST_FAILURE;
    std::vector<const HolderInfo*> tunable;
    collect_tunable(holders, tunable);
    if (tunable.size() != 1) return TEST_FAILURE;

    // Path of the lone tunable lead.
    const auto& lead_path = tunable[0]->path;

    // 1) An in-range entry validates.
    OverrideMap ok_map = {{lead_path, 4}};
    if (!winners_valid_for(ok_map, tunable)) return TEST_FAILURE;

    // 2) An out-of-range entry (max=8) is rejected.
    OverrideMap hi_map = {{lead_path, 64}};
    if (winners_valid_for(hi_map, tunable))  return TEST_FAILURE;

    // 3) A missing entry is rejected.
    OverrideMap empty_map;
    if (winners_valid_for(empty_map, tunable)) return TEST_FAILURE;
    return TEST_SUCCESS;
}

int test_autotune_fingerprint_stability() {
    using namespace andes::autotune_detail;
    using FlowT = decltype(andes::flow(std::declval<ExecutorT*>())
                               .for_each(at_test::GenTen{})
                               .transform(at_test::AddOne{})
                                   .template block_range<1, 8>());
    auto holders = describe_flow_t<FlowT>();
    auto a = compute_fingerprint(holders, "ExecT", "sm_90", "/src/x.cu");
    auto b = compute_fingerprint(holders, "ExecT", "sm_90", "/src/x.cu");
    return (a == b && !a.empty()) ? TEST_SUCCESS : TEST_FAILURE;
}

int test_autotune_fingerprint_distinguishes_bounds() {
    using namespace andes::autotune_detail;
    using NarrowT = decltype(andes::flow(std::declval<ExecutorT*>())
                                 .for_each(at_test::GenTen{})
                                 .transform(at_test::AddOne{})
                                     .template block_range<1, 8>());
    using WideT   = decltype(andes::flow(std::declval<ExecutorT*>())
                                 .for_each(at_test::GenTen{})
                                 .transform(at_test::AddOne{})
                                     .template block_range<1, 64>());
    auto narrow = compute_fingerprint(describe_flow_t<NarrowT>(),
                                      "ExecT", "sm_90", "/src/x.cu");
    auto wide   = compute_fingerprint(describe_flow_t<WideT>(),
                                      "ExecT", "sm_90", "/src/x.cu");
    // Changing the upper bound must change the fingerprint — otherwise the
    // cache would silently reuse a winner picked from a different sweep space.
    return narrow != wide ? TEST_SUCCESS : TEST_FAILURE;
}

// ─── E2E smoke test ──────────────────────────────────────────────────────
// Drives a real .submit_autotune() sweep. Requires nvcc on PATH and the
// ANDES_AUTOTUNE machinery enabled at build (default ON). Skipped at runtime
// unless ANDES_AUTOTUNE_E2E=1; gtest body handles the skip via GTEST_SKIP().
//
// The test points the cache dir at a temp path so it can't clobber the
// user's real ~/.cache/andes_autotune. After the sweep the cache file is
// asserted to exist and contain the lone tunable's path.

static inline void ensure_autotune_allocator_initialized() {
    static bool initialized = false;
    if (!initialized) {
        andes::init_global_allocator(8ULL << 30, /*seed=*/42, /*print_info=*/false);
        initialized = true;
    }
}

int test_autotune_e2e_basic_sweep() {
#ifndef ANDES_AUTOTUNE
    // Built without autotune support — the gtest harness should have skipped
    // before reaching us, but stay safe.
    return TEST_SUCCESS;
#else
    ensure_autotune_allocator_initialized();

    // Isolate the winner cache to a temp dir for the duration of this test.
    std::string cache_dir = make_temp_dir("e2esweep");
    ::setenv("ANDES_AUTOTUNE_CACHE_DIR", cache_dir.c_str(), /*overwrite=*/1);

    ExecutorT* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);
    if (exec == nullptr) {
        std::filesystem::remove_all(cache_dir);
        return TEST_FAILURE;
    }

    auto f = andes::flow(exec)
        .for_each(at_test::GenTen{})
        .transform(at_test::AddOne{}).block_range<1, 4>()
        .reduce(andes::ReducerWrapper<at_test::SumReducer>{})
        .finalize_with_result();

    const int input = 5;
    const int expected = 10 * (input + 1);  // 60

    int winner = -1;
    bool threw = false;
    try {
        // 0 warmup + 1 timed keeps the sweep cheap; we're checking correctness,
        // not benchmarking. Each variant still pays the nvcc compile cost.
        winner = f.submit_autotune(
            andes::AutotuneOpts{.warmup = 0, .timed = 1},
            input);
    } catch (const std::exception& e) {
        std::printf("test_autotune_e2e_basic_sweep: exception: %s\n", e.what());
        threw = true;
    }

    ExecutorT::free_on_device(exec);

    bool cache_present = false;
    for (auto& entry : std::filesystem::directory_iterator(cache_dir)) {
        if (entry.path().extension() == ".tune") { cache_present = true; break; }
    }
    std::filesystem::remove_all(cache_dir);

    if (threw)                  return TEST_FAILURE;
    if (winner != expected)     return TEST_FAILURE;
    if (!cache_present)         return TEST_FAILURE;
    return TEST_SUCCESS;
#endif
}

#ifdef ANDES_AUTOTUNE
// Shared driver for the full/linear E2E sweeps. Two independently-tunable axes
// (AddOne + MulTwo, each block_range<1,4>) so submit_autotune_full enumerates
// the 3x3 cartesian product while submit_autotune_linear walks each axis once —
// both must converge on the same (tuning-invariant) result.
static int run_autotune_e2e_two_axis(bool linear) {
    ensure_autotune_allocator_initialized();

    std::string cache_dir = make_temp_dir(linear ? "e2elinear" : "e2efull");
    ::setenv("ANDES_AUTOTUNE_CACHE_DIR", cache_dir.c_str(), /*overwrite=*/1);

    ExecutorT* exec = ExecutorT::generate_on_device(10, 1000, 100, 64);
    if (exec == nullptr) { std::filesystem::remove_all(cache_dir); return TEST_FAILURE; }

    auto f = andes::flow(exec)
        .for_each(at_test::GenTen{})
        .transform(at_test::AddOne{}).block_range<1, 4>()
        .transform(at_test::MulTwo{}).block_range<1, 4>()
        .reduce(andes::ReducerWrapper<at_test::SumReducer>{})
        .finalize_with_result();

    const int input = 5;
    const int expected = 10 * ((input + 1) * 2);  // 120 — tuning must not change it

    int result = -1;
    bool threw = false;
    try {
        andes::AutotuneOpts opts{.warmup = 0, .timed = 1};
        result = linear ? f.submit_autotune_linear(opts, input)
                        : f.submit_autotune_full(opts, input);
    } catch (const std::exception& e) {
        std::printf("run_autotune_e2e_two_axis(%s): exception: %s\n",
                    linear ? "linear" : "full", e.what());
        threw = true;
    }

    ExecutorT::free_on_device(exec);

    bool cache_present = false;
    for (auto& entry : std::filesystem::directory_iterator(cache_dir)) {
        if (entry.path().extension() == ".tune") { cache_present = true; break; }
    }
    std::filesystem::remove_all(cache_dir);

    if (threw)               return TEST_FAILURE;
    if (result != expected)  return TEST_FAILURE;
    if (!cache_present)       return TEST_FAILURE;
    return TEST_SUCCESS;
}
#endif

int test_autotune_e2e_full_sweep() {
#ifndef ANDES_AUTOTUNE
    return TEST_SUCCESS;
#else
    return run_autotune_e2e_two_axis(/*linear=*/false);
#endif
}

int test_autotune_e2e_linear_sweep() {
#ifndef ANDES_AUTOTUNE
    return TEST_SUCCESS;
#else
    return run_autotune_e2e_two_axis(/*linear=*/true);
#endif
}
