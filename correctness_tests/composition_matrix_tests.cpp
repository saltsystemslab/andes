#include <gtest/gtest.h>
#include "static_test_lib/composition_matrix_wrapper.h"

// Operation-composition matrix. Each test builds a chain that feeds one
// operation's output into another (or places an op in a terminal position)
// and validates it runs memory-clean with the expected result.

TEST(CompositionMatrix, ForEachTransformReduce) { EXPECT_EQ(test_comp_foreach_transform_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, TransformTransformReduce) { EXPECT_EQ(test_comp_transform_transform_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, FilterReduce) { EXPECT_EQ(test_comp_filter_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, FilterAllReduce) { EXPECT_EQ(test_comp_filter_all_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, ReduceTransform) { EXPECT_EQ(test_comp_reduce_transform(), TEST_SUCCESS); }
TEST(CompositionMatrix, AggregateTransform) { EXPECT_EQ(test_comp_aggregate_transform(), TEST_SUCCESS); }
TEST(CompositionMatrix, AggregateForEachReduce) { EXPECT_EQ(test_comp_aggregate_foreach_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, CloseTransform) { EXPECT_EQ(test_comp_close_transform(), TEST_SUCCESS); }
TEST(CompositionMatrix, FilterCloseTransform) { EXPECT_EQ(test_comp_filter_close_transform(), TEST_SUCCESS); }
TEST(CompositionMatrix, CloseReduce) { EXPECT_EQ(test_comp_close_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, CloseTerminal) { EXPECT_EQ(test_comp_close_terminal(), TEST_SUCCESS); }
TEST(CompositionMatrix, ReduceForEachReduce) { EXPECT_EQ(test_comp_reduce_foreach_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, FilterForEachReduce) { EXPECT_EQ(test_comp_filter_foreach_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, AggregateCloseTransform) { EXPECT_EQ(test_comp_aggregate_close_transform(), TEST_SUCCESS); }
TEST(CompositionMatrix, SubflowReduce) { EXPECT_EQ(test_comp_subflow_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, WhileReduce) { EXPECT_EQ(test_comp_while_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, FilterFilterReduce) { EXPECT_EQ(test_comp_filter_filter_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, FilterTransformReduce) { EXPECT_EQ(test_comp_filter_transform_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, ReduceFilterTransform) { EXPECT_EQ(test_comp_reduce_filter_transform(), TEST_SUCCESS); }
TEST(CompositionMatrix, TransformChainReduce) { EXPECT_EQ(test_comp_transform_chain_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, RecurseReduce) { EXPECT_EQ(test_comp_recurse_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, DetReduceTransform) { EXPECT_EQ(test_comp_detreduce_transform(), TEST_SUCCESS); }
TEST(CompositionMatrix, SubflowTransformReduce) { EXPECT_EQ(test_comp_subflow_transform_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, FrontierTransformReduce) { EXPECT_EQ(test_comp_frontier_transform_reduce(), TEST_SUCCESS); }
TEST(CompositionMatrix, WaveReduce) { EXPECT_EQ(test_comp_wave_reduce(), TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
