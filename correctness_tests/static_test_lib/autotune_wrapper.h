#ifndef AUTOTUNE_WRAPPER_H
#define AUTOTUNE_WRAPPER_H

// Test entry points for the JIT autotune regression suite. Each function
// returns TEST_SUCCESS / TEST_FAILURE; gtest cases in autotune_tests.cpp
// dispatch via EXPECT_EQ.
//
// Two layers:
//   * Unit  — exercise the in-process bits in `andes::autotune_detail`
//             (variant gen / holder introspection / cache I/O / fingerprint
//             stability). No nvcc required.
//   * E2E   — drive `.submit_autotune()` end-to-end on a tiny flow.
//             Requires ANDES_AUTOTUNE compile-def (always on by default) AND
//             the `ANDES_AUTOTUNE_E2E=1` env var at runtime; otherwise the
//             gtest body GTEST_SKIPs.

// Test result codes (shared with the other wrappers).
constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// ── Unit tests (hermetic, no nvcc) ──────────────────────────────────────
int test_autotune_enumerate_pow2_basic();
int test_autotune_enumerate_pow2_misaligned();
int test_autotune_enumerate_pow2_single();
int test_autotune_cartesian_product_empty();
int test_autotune_cartesian_product_single_dim();
int test_autotune_cartesian_product_two_dims_lex_order();
int test_autotune_describe_flow_one_block_range();
int test_autotune_describe_flow_subflow_recursive();
int test_autotune_link_tied_holders();
int test_autotune_link_tied_orphan_fails();
int test_autotune_collect_tunable_excludes_tied();
int test_autotune_winner_cache_roundtrip();
int test_autotune_winners_valid_for();
int test_autotune_fingerprint_stability();
int test_autotune_fingerprint_distinguishes_bounds();

// ── End-to-end smoke test (gated) ───────────────────────────────────────
// Runs an actual JIT sweep: emits source, forks nvcc, dlopens .so, times,
// picks winner. Slow (multi-second) — gtest body should GTEST_SKIP unless
// the user opts in via ANDES_AUTOTUNE_E2E=1.
int test_autotune_e2e_basic_sweep();
// Two-axis E2E sweeps: submit_autotune_full (cartesian) and _linear (per-axis).
int test_autotune_e2e_full_sweep();
int test_autotune_e2e_linear_sweep();

// ── Sanitizer touch (always-run GPU test) ───────────────────────────────
// Launches a trivial no-op kernel so a compute-sanitizer run of this binary
// makes at least one instrumented CUDA API call. The 15 unit tests are pure
// host logic and the E2E test GTEST_SKIPs by default, so without this the
// process never touches CUDA and compute-sanitizer exits non-zero with
// "Target application terminated before first instrumented API call" — which
// run_tests.sh reads as a failure. `test_`-prefixed so the wrapper splitter
// gives it its own section/TU (single definition, callable from the .cpp).
int test_autotune_sanitizer_touch();

#endif // AUTOTUNE_WRAPPER_H
