#include <gtest/gtest.h>
#include "static_test_lib/deterministic_reduce_wrapper.h"

TEST(DeterministicReduceTest, SumInt)              { EXPECT_EQ(test_det_reduce_sum_int(),                 TEST_SUCCESS); }
TEST(DeterministicReduceTest, FloatBitwiseStable)  { EXPECT_EQ(test_det_reduce_float_bitwise_stable(),    TEST_SUCCESS); }
TEST(DeterministicReduceTest, NoncommutativeAffine){ EXPECT_EQ(test_det_reduce_noncommutative_affine(),   TEST_SUCCESS); }
TEST(DeterministicReduceTest, LargeN)              { EXPECT_EQ(test_det_reduce_large_n(),                 TEST_SUCCESS); }
TEST(DeterministicReduceTest, RecurseDepthSum)         { EXPECT_EQ(test_det_reduce_recurse_depth_sum(),            TEST_SUCCESS); }
TEST(DeterministicReduceTest, NestedForEach)           { EXPECT_EQ(test_det_reduce_nested_for_each(),              TEST_SUCCESS); }
TEST(DeterministicReduceTest, RecurseTwoSubtaskCalls)  { EXPECT_EQ(test_det_reduce_recurse_two_subtask_calls(),    TEST_SUCCESS); }
TEST(DeterministicReduceTest, TreeTidSum)              { EXPECT_EQ(test_det_reduce_tree_tid_sum(),                 TEST_SUCCESS); }
TEST(DeterministicReduceTest, RecurseMultiArgTidSum)   { EXPECT_EQ(test_det_reduce_recurse_multi_arg_tid_sum(),    TEST_SUCCESS); }
TEST(DeterministicReduceTest, RecurseWideFanout)       { EXPECT_EQ(test_det_reduce_recurse_wide_fanout(),          TEST_SUCCESS); }
TEST(DeterministicReduceTest, TreeDeep)                { EXPECT_EQ(test_det_reduce_tree_deep(),                    TEST_SUCCESS); }
TEST(DeterministicReduceTest, TreeDepth20)             { EXPECT_EQ(test_det_reduce_tree_depth_20(),                TEST_SUCCESS); }
TEST(DeterministicReduceTest, ForEachThenRecurse)      { EXPECT_EQ(test_det_reduce_for_each_then_recurse(),        TEST_SUCCESS); }
TEST(DeterministicReduceTest, ForEachTransformRecurse) { EXPECT_EQ(test_det_reduce_for_each_transform_recurse(),   TEST_SUCCESS); }
TEST(DeterministicReduceTest, MinMaxSumCountStruct)    { EXPECT_EQ(test_det_reduce_minmax_sum_count_struct(),      TEST_SUCCESS); }
TEST(DeterministicReduceTest, EmptyForEach)            { EXPECT_EQ(test_det_reduce_empty_for_each(),               TEST_SUCCESS); }
TEST(DeterministicReduceTest, FilterBeforeReduce)      { EXPECT_EQ(test_det_reduce_filter_before_reduce(),         TEST_SUCCESS); }
TEST(DeterministicReduceTest, CarryReaddAround)        { EXPECT_EQ(test_det_reduce_carry_readd_around(),           TEST_SUCCESS); }
TEST(DeterministicReduceTest, SubflowValueProducer)    { EXPECT_EQ(test_det_reduce_subflow_value_producer(),       TEST_SUCCESS); }
TEST(DeterministicReduceTest, WhileLoopMiddle)         { EXPECT_EQ(test_det_reduce_while_loop_middle(),            TEST_SUCCESS); }
TEST(DeterministicReduceTest, RecurseManySubtaskCalls)         { EXPECT_EQ(test_det_reduce_recurse_many_subtask_calls(),           TEST_SUCCESS); }
TEST(DeterministicReduceTest, FilterAfterRecurseWithSubtasks)  { EXPECT_EQ(test_det_reduce_filter_after_recurse_with_subtasks(),   TEST_SUCCESS); }
TEST(DeterministicReduceTest, FilterBeforeRecurseCrossGroup)   { EXPECT_EQ(test_det_reduce_filter_before_recurse_cross_group(),    TEST_SUCCESS); }
TEST(DeterministicReduceTest, NestedDetReduceInSubflow)        { EXPECT_EQ(test_det_reduce_nested_det_reduce_in_subflow(),         TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
