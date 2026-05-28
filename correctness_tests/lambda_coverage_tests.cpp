#include <gtest/gtest.h>
#include "static_test_lib/lambda_coverage_wrapper.h"

// Broad coverage that lambdas work as drop-in replacements for struct
// functors across every Flow operator. Each test in this file mirrors a
// case from the per-operator test suite but uses a lambda where the
// original used a named struct. Failures here surface either:
//   - a regression in the lambda diagnostic that false-positives on
//     legitimate code, or
//   - a runtime bug in how lambdas are captured / called through the
//     executor (vs. the well-tested struct path).

// ─── for_each ─────────────────────────────────────────────────────
TEST(LambdaCoverage, ForEachDims1)        { EXPECT_EQ(test_lc_for_each_dims1(),        TEST_SUCCESS); }
TEST(LambdaCoverage, ForEachDims2)        { EXPECT_EQ(test_lc_for_each_dims2(),        TEST_SUCCESS); }
TEST(LambdaCoverage, ForEachDims3)        { EXPECT_EQ(test_lc_for_each_dims3(),        TEST_SUCCESS); }
TEST(LambdaCoverage, ForEachMayBeEmpty)   { EXPECT_EQ(test_lc_for_each_may_be_empty(), TEST_SUCCESS); }

// ─── transform ────────────────────────────────────────────────────
TEST(LambdaCoverage, TransformScalarAutowrap)      { EXPECT_EQ(test_lc_transform_scalar_autowrap(),     TEST_SUCCESS); }
TEST(LambdaCoverage, TransformExplicitWrap)        { EXPECT_EQ(test_lc_transform_explicit_wrap(),       TEST_SUCCESS); }
TEST(LambdaCoverage, TransformMultiArgPassthrough) { EXPECT_EQ(test_lc_transform_multi_arg_passthrough(), TEST_SUCCESS); }
TEST(LambdaCoverage, TransformBlockTuned)          { EXPECT_EQ(test_lc_transform_block_tuned(),         TEST_SUCCESS); }

// ─── filter ───────────────────────────────────────────────────────
TEST(LambdaCoverage, FilterPassAll)     { EXPECT_EQ(test_lc_filter_pass_all(),     TEST_SUCCESS); }
TEST(LambdaCoverage, FilterModTwo)      { EXPECT_EQ(test_lc_filter_mod_two(),      TEST_SUCCESS); }
TEST(LambdaCoverage, FilterChainedTwo)  { EXPECT_EQ(test_lc_filter_chained_two(),  TEST_SUCCESS); }

// ─── reduce (built-in reducers, lambda upstream) ──────────────────
TEST(LambdaCoverage, ReduceSum)  { EXPECT_EQ(test_lc_reduce_sum_with_lambda_upstream(), TEST_SUCCESS); }
TEST(LambdaCoverage, ReduceMin)  { EXPECT_EQ(test_lc_reduce_min_with_lambda_upstream(), TEST_SUCCESS); }
TEST(LambdaCoverage, ReduceMax)  { EXPECT_EQ(test_lc_reduce_max_with_lambda_upstream(), TEST_SUCCESS); }

// ─── aggregate ────────────────────────────────────────────────────
TEST(LambdaCoverage, AggregateInts)  { EXPECT_EQ(test_lc_aggregate_ints(),  TEST_SUCCESS); }
TEST(LambdaCoverage, AggregatePairs) { EXPECT_EQ(test_lc_aggregate_pairs(), TEST_SUCCESS); }
TEST(LambdaCoverage, AggregateLarge) { EXPECT_EQ(test_lc_aggregate_large(), TEST_SUCCESS); }

// ─── subflow ──────────────────────────────────────────────────────
TEST(LambdaCoverage, SubflowBasic)                { EXPECT_EQ(test_lc_subflow_basic(),                TEST_SUCCESS); }
TEST(LambdaCoverage, SubflowNested)               { EXPECT_EQ(test_lc_subflow_nested(),               TEST_SUCCESS); }
TEST(LambdaCoverage, SubflowFollowedByTransform)  { EXPECT_EQ(test_lc_subflow_followed_by_transform(), TEST_SUCCESS); }

// ─── recurse ──────────────────────────────────────────────────────
TEST(LambdaCoverage, RecurseBasic)       { EXPECT_EQ(test_lc_recurse_basic(),       TEST_SUCCESS); }
TEST(LambdaCoverage, RecurseTreeDepth)   { EXPECT_EQ(test_lc_recurse_tree_depth(),   TEST_SUCCESS); }
TEST(LambdaCoverage, RecurseWithFilter)  { EXPECT_EQ(test_lc_recurse_with_filter(),  TEST_SUCCESS); }

// ─── frontier ─────────────────────────────────────────────────────
TEST(LambdaCoverage, FrontierSpawn)        { EXPECT_EQ(test_lc_frontier_spawn(),        TEST_SUCCESS); }
TEST(LambdaCoverage, FrontierReserveWrite) { EXPECT_EQ(test_lc_frontier_reserve_write(), TEST_SUCCESS); }
TEST(LambdaCoverage, FrontierWithReduce)   { EXPECT_EQ(test_lc_frontier_with_reduce(),   TEST_SUCCESS); }

// ─── while_loop ───────────────────────────────────────────────────
TEST(LambdaCoverage, WhileLoopDecrement) { EXPECT_EQ(test_lc_while_loop_decrement(), TEST_SUCCESS); }

// ─── close ────────────────────────────────────────────────────────
TEST(LambdaCoverage, CloseForwarding) { EXPECT_EQ(test_lc_close_forwarding(), TEST_SUCCESS); }

// ─── multi-op chains ──────────────────────────────────────────────
TEST(LambdaCoverage, ChainForeachTransformFilterReduce) {
    EXPECT_EQ(test_lc_chain_foreach_transform_filter_reduce(), TEST_SUCCESS);
}
TEST(LambdaCoverage, ChainPipeSyntax) { EXPECT_EQ(test_lc_chain_pipe_syntax(), TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
