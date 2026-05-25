/**
 * @file leak_guard.h
 * @brief Per-test leak detection — public declarations only.
 *
 * Wraps andes::take_snapshot() / andes::diff_against() (alloc_tracker.cuh)
 * as a gtest listener so every test in a binary is automatically
 * bracketed by a snapshot/diff pair. Leak counts go to stderr; tests
 * fail loudly when they leak so order-dependent regressions
 * (e.g. "Billion crashes only when ForEach24MVec ran first") get caught
 * by the failing test rather than by a downstream test that happens to
 * be running when the pool exhausts.
 *
 * Activation:
 *   - Build with -DANDES_TRACK_ALLOCS=ON to enable the underlying tracker.
 *   - Call andes::install_leak_guard_listener() from your test main()
 *     *after* InitGoogleTest. Without the build flag the function is a
 *     no-op (the tracker isn't compiled in, so there's nothing to diff
 *     against).
 *
 * Whitelist:
 *   Some framework allocations are intentionally outlived by the test
 *   (e.g. Phase 3's `out_buf`, which the executor's framework registry
 *   reclaims only on the next launch_tasks). For those, call
 *   andes::leak_guard_expected_delta(N) from inside the test body
 *   before the leak source. The listener only fails when count > expected;
 *   under-running is fine.
 *
 * File split:
 *   - leak_guard.h         (this file) — pure declarations, no gtest, no CUDA.
 *   - leak_guard.cu        — snapshot/diff wrappers (compiled by nvcc).
 *   - leak_guard_host.cpp  — gtest listener + install function (host compiler).
 *
 * Either side can be left out cleanly: if the .cu side is missing the
 * stubs default to "no tracker". If the .cpp side is missing nothing
 * registers the listener, and tests run unchanged.
 */

#pragma once

#include <cstdint>

namespace andes {

// ── CUDA-side wrappers (defined in leak_guard.cu) ────────────────────
//
// Plain C++ ABI bridge over alloc_tracker.cuh's take_snapshot / diff_against.
// Returns 0 / false when the tracker isn't compiled in.
bool     leak_guard_tracker_initialized();
uint64_t leak_guard_take_snapshot_seq();
uint64_t leak_guard_diff_count(uint64_t snap_seq, unsigned max_print);
bool     leak_guard_enabled();

// ── Host-side listener (defined in leak_guard_host.cpp) ─────────────
//
// Installs an ::testing::TestEventListener that wraps every test in a
// snapshot/diff pair. Idempotent.
void install_leak_guard_listener();

// Set the expected leak count for the CURRENT test (consumed in
// OnTestEnd, then reset to 0). Use to whitelist intentional leaks.
void leak_guard_expected_delta(uint64_t expected);

}  // namespace andes
