#include <gtest/gtest.h>
#include "static_test_lib/deterministic_aggregate_wrapper.h"
#include "leak_guard.h"

TEST(DeterministicAggregateTest, ForEachDoubled)              { EXPECT_EQ(test_det_agg_for_each_doubled(),              TEST_SUCCESS); }
TEST(DeterministicAggregateTest, FloatBitwiseStable)          { EXPECT_EQ(test_det_agg_float_bitwise_stable(),          TEST_SUCCESS); }
TEST(DeterministicAggregateTest, ConstantCountPerLeaf)        { EXPECT_EQ(test_det_agg_constant_count_per_leaf(),        TEST_SUCCESS); }
TEST(DeterministicAggregateTest, VariableCountPerLeaf)        { EXPECT_EQ(test_det_agg_variable_count_per_leaf(),        TEST_SUCCESS); }
TEST(DeterministicAggregateTest, SomeEmptyLeaves)             { EXPECT_EQ(test_det_agg_some_empty_leaves(),              TEST_SUCCESS); }
TEST(DeterministicAggregateTest, VariableFloatBitwiseStable)  { EXPECT_EQ(test_det_agg_variable_float_bitwise_stable(),  TEST_SUCCESS); }
TEST(DeterministicAggregateTest, RecurseSingleDepth)          { EXPECT_EQ(test_det_agg_recurse_single_depth(),           TEST_SUCCESS); }
TEST(DeterministicAggregateTest, RecurseBinaryDepth)          { EXPECT_EQ(test_det_agg_recurse_binary_depth(),           TEST_SUCCESS); }
TEST(DeterministicAggregateTest, NestedForEach)               { EXPECT_EQ(test_det_agg_nested_for_each(),                TEST_SUCCESS); }
TEST(DeterministicAggregateTest, Subflow)                     { EXPECT_EQ(test_det_agg_subflow(),                        TEST_SUCCESS); }
TEST(DeterministicAggregateTest, WhileLoop)                   { EXPECT_EQ(test_det_agg_while_loop(),                     TEST_SUCCESS); }
TEST(DeterministicAggregateTest, LargeScaleRecurse)           { EXPECT_EQ(test_det_agg_large_scale_recurse(),            TEST_SUCCESS); }
TEST(DeterministicAggregateTest, FilterPhase1)                { EXPECT_EQ(test_det_agg_filter_phase1(),                  TEST_SUCCESS); }
TEST(DeterministicAggregateTest, FilterPhase2Vec)             { EXPECT_EQ(test_det_agg_filter_phase2_vec(),              TEST_SUCCESS); }
TEST(DeterministicAggregateTest, RecurseFilterNested)         { EXPECT_EQ(test_det_agg_recurse_filter_nested(),          TEST_SUCCESS); }
TEST(DeterministicAggregateTest, TwoFiltersAroundRecurse)     { EXPECT_EQ(test_det_agg_two_filters_around_recurse(),     TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    andes::install_leak_guard_listener();
    return RUN_ALL_TESTS();
}
