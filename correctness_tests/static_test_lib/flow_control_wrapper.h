#ifndef FLOW_CONTROL_WRAPPER_H
#define FLOW_CONTROL_WRAPPER_H

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

// Frontier buffers grow past the capacity functor's value (binary tree, capacity 16).
int test_fc_frontier_grows();
// Capacity 8: a 60000-slot reserve, then 3x fan-out in the next round.
int test_fc_frontier_grows_reserve_write();
// try_reserve: oversized request fails without reserving; a fitting one succeeds.
int test_fc_frontier_try_reserve();
// block<32> frontier entries: reserve_team / try_reserve_team.
int test_fc_frontier_team_reserve();
// ctx.request_stop() inside a frontier stops an unbounded tree.
int test_fc_cancel_frontier();
// stop_token deadline stops an endless frontier chain; reset() reuses the token.
int test_fc_deadline_frontier();
// stop_token stops a wave whose selector never returns 0.
int test_fc_cancel_wave();
// ctx.request_stop() inside a recurse stops unbounded recursion.
int test_fc_cancel_recurse();
// Host-side request_stop() of a running flow.
int test_fc_host_cancel();
// stop_source tree: a child stops itself, a sibling stops through the group deadline.
int test_fc_stop_tree();
// A subflow inherits the launching flow's stop scope.
int test_fc_stop_subflow();
// ctx.yield with andes::time_slice in frontier entries (exact work; no rescheduling after a stop).
int test_fc_frontier_yield();
// ctx.yield in recurse: yielded tasks are killed, the resumed task contributes.
int test_fc_recurse_yield();
// Heartbeat promotion of folded recursion keeps results exact and splits.
int test_fc_recurse_heartbeat();
int test_fc_recurse_heartbeat_close();
// .saturate() with a legacy (atomic, no static combine) reducer stays exact.
int test_fc_saturate_legacy_reducer();
// Stackless coroutine in a frontier: three phases resume where they yielded.
int test_fc_coro_frontier();
// Stackless coroutine in recurse (ANDES_CORO_YIELD_AS).
int test_fc_coro_recurse();
// A stop ends every coroutine cleanly mid-phase.
int test_fc_coro_stop();
// Coroutines in block<N> stages (cg and light teams; team-collective macros).
int test_fc_coro_team_yield();
int test_fc_coro_team_fork();
int test_fc_coro_team_join();
int test_fc_coro_team_race_await();
int test_fc_coro_full_block_team();
int test_fc_coro_team_checkpoint();
int test_fc_coro_team_recurse();
// The full macro set in recurse (with and without .saturate() folding).
int test_fc_coro_recurse_fork();
int test_fc_coro_recurse_join();
int test_fc_coro_recurse_await_checkpoint();
int test_fc_coro_recurse_team_join();
// A folded recurse node that called kill_task() contributes only its children.
int test_fc_fold_respects_kill();
// andes::deadline device helper.
int test_fc_deadline_helper();
// andes::warp utilities.
int test_fc_warp_utils();
// owned_span ownership in frontier entries.
int test_fc_owned_span();

#endif
