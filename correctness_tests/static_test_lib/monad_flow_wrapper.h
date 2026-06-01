#ifndef MONAD_FLOW_WRAPPER_H
#define MONAD_FLOW_WRAPPER_H

// Phase 1 monad-aware Flow tests.

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Maybe<int> with a present value flows through transform (lifted) then
// unwrap_present then a counter-write transform. Expected counter == 2*input.
int test_monad_transform_present();

// Maybe<int> empty input. The lifted transform short-circuits, unwrap_present
// drops it, the counter remains at zero.
int test_monad_transform_empty();

// Filter pred returns true on the present value → element flows through →
// downstream sees the doubled value.
int test_monad_filter_pred_true();

// Filter pred returns false on the present value → element dropped before
// the counter step.
int test_monad_filter_pred_false();

// Filter receives an empty Maybe → dropped without invoking pred.
int test_monad_filter_empty();

// User transform returns Maybe<int> directly (bind-style). Dispatch must
// pass it through without re-wrapping; the chain stays Flow<Maybe<int>>.
int test_monad_bind_style_transform_present();

// Same bind-style transform, but the user lambda returns empty Maybe<int>.
int test_monad_bind_style_transform_drop();

// .unwrap_or(default) with a present Maybe — the inner value is unwrapped,
// default is unused.
int test_monad_unwrap_or_present();

// .unwrap_or(default) with an empty Maybe — the default is substituted.
int test_monad_unwrap_or_empty();

// .wrap_in<Maybe>() applied to a plain int input, followed by a lifted
// transform — exercises the entry operator.
int test_monad_wrap_in_then_transform();

// for_each on a present Maybe spawns N child tasks; the spawned tasks see
// the unwrapped value and increment a counter N times.
int test_monad_for_each_present();

// for_each on an empty Maybe spawns zero children; counter stays at 0.
int test_monad_for_each_empty();

// Monadic reduce on a single present Maybe — value is accumulated and the
// future resolves with the user's reducer's accumulated state.
int test_monad_reduce_present();

// Monadic reduce on a single empty Maybe — no accumulation; future is
// marked skipped by the framework's finalize_all().
int test_monad_reduce_empty();

// Monadic reduce on a fanned-out chain producing mixed present/empty Maybes
// (even tids → present, odd → empty). Only the present values get summed.
int test_monad_reduce_fanout_mixed();

// ── Phase 5: edge cases ───────────────────────────────────────────────────

// User-defined monad: Expected<T, E>. Validates that monad_traits is a real
// extension point — Maybe<T> isn't hard-coded into the dispatch.
int test_expected_transform_ok();
int test_expected_transform_error();
int test_expected_reduce_ok();
int test_expected_reduce_error();

// Bind-style transform returning Expected directly (same-family detection).
int test_expected_bind_style();

// Multi-element CudaTuple<U, V> return from a monadic transform. Each
// element should be lifted into the monad, giving CudaTuple<M<U>, M<V>>
// to the downstream chain.
int test_monad_multi_element_tuple_present();
int test_monad_multi_element_tuple_empty();

// wrap_in<Maybe>() followed by unwrap_present() on a present value should
// recover the original.
int test_monad_wrap_unwrap_roundtrip();

// Long chain of monadic transforms — exercises fusion + lift composition.
int test_monad_long_chain();

// ── Perf parity check ───────────────────────────────────────────────────
// Times an equivalent 1M-fanout chain in non-monadic and monadic shape.
// Prints both times so a human can confirm they're within ~2x. If fusion
// broke, the monadic version would queue-hop between every step and be
// drastically slower.
int test_perf_baseline_1M();
int test_perf_monadic_1M();

// Monadic aggregate: fanout produces mixed present/empty Maybes; only the
// present values land in the resulting ConcurrentVector.
int test_monad_aggregate_fanout_mixed();

// Monadic aggregate_by_key: fanout produces mixed Maybes; only the present
// values get bucketed into the hash table.
int test_monad_aggregate_by_key_fanout_mixed();

// Monadic subflow: parent chain has Maybe<int>; on empty the subflow is
// skipped entirely; on present, the inner flow runs against the unwrapped
// int (fresh, non-monadic). Counter accumulates 10*even_tid contributions.
int test_monad_subflow_fanout_mixed();

// Monadic recurse: empty skips the recursive call entirely; present unwraps
// and invokes the lambda with the inner value. Test uses a recurse that
// decrements to 0 (countdown), accumulating a counter at each step.
int test_monad_recurse_fanout_mixed();

// Monadic while_loop: empty exits the loop entirely; present unwraps and
// runs the loop on the raw value. After the first iteration the chain
// operates on T naturally (no monadic dispatch on iter 2+).
int test_monad_while_loop_present_and_empty();

// Monadic wave: empty skips the wave kernel; present unwraps and launches
// the wave on the raw value. Downstream chain runs on T (default-init on
// empty path matches the unwrapped pack type the skip-task forwards).
int test_monad_wave_present_and_empty();

// Monadic frontier: empty skips the frontier kernel entirely; present
// unwraps and runs the BFS-style traversal on the raw value.
int test_monad_frontier_present_and_empty();

// Monadic carry: empty short-circuits the entire downstream chain
// (no carry stored, no readd, no continuation); present unwraps the
// inner value, lambda returns CudaTuple<carried, passthrough>, the
// downstream chain operates on raw passthrough types.
int test_monad_carry_present_and_empty();

// Monadic close fan-in: a mix of present/empty Maybe-producing tasks
// feeds into .close(); empty tasks bail before try_finalize so the
// winner is always a present task. Stored value stays Maybe<T>.
int test_monad_close_fanout_mixed();

// Monadic device_subflow: empty short-circuits (no inner flow, no
// future, no continuation); present unwraps the inner value before
// invoking the user functor, whose DeviceFuture<U>* drives the
// downstream chain.
int test_monad_device_subflow_present_and_empty();

#endif  // MONAD_FLOW_WRAPPER_H
