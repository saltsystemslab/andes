#ifndef LAMBDA_COVERAGE_WRAPPER_H
#define LAMBDA_COVERAGE_WRAPPER_H

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// ─── for_each (4) ──────────────────────────────────────────────────
int test_lc_for_each_dims1();
int test_lc_for_each_dims2();
int test_lc_for_each_dims3();
int test_lc_for_each_may_be_empty();

// ─── transform (4) ─────────────────────────────────────────────────
int test_lc_transform_scalar_autowrap();
int test_lc_transform_explicit_wrap();
int test_lc_transform_multi_arg_passthrough();
int test_lc_transform_block_tuned();

// ─── filter (3) ────────────────────────────────────────────────────
int test_lc_filter_pass_all();
int test_lc_filter_mod_two();
int test_lc_filter_chained_two();

// ─── reduce (3) ────────────────────────────────────────────────────
int test_lc_reduce_sum_with_lambda_upstream();
int test_lc_reduce_min_with_lambda_upstream();
int test_lc_reduce_max_with_lambda_upstream();

// ─── aggregate (3) ─────────────────────────────────────────────────
int test_lc_aggregate_ints();
int test_lc_aggregate_pairs();
int test_lc_aggregate_large();

// ─── subflow (3) ───────────────────────────────────────────────────
int test_lc_subflow_basic();
int test_lc_subflow_nested();
int test_lc_subflow_followed_by_transform();

// ─── recurse (3) ───────────────────────────────────────────────────
int test_lc_recurse_basic();
int test_lc_recurse_tree_depth();
int test_lc_recurse_with_filter();

// ─── frontier (3) ──────────────────────────────────────────────────
int test_lc_frontier_spawn();
int test_lc_frontier_reserve_write();
int test_lc_frontier_with_reduce();

// ─── while_loop (1) ────────────────────────────────────────────────
int test_lc_while_loop_decrement();

// ─── close (1) ─────────────────────────────────────────────────────
int test_lc_close_forwarding();

// ─── multi-op chains (2) ───────────────────────────────────────────
int test_lc_chain_foreach_transform_filter_reduce();
int test_lc_chain_pipe_syntax();

#endif // LAMBDA_COVERAGE_WRAPPER_H
