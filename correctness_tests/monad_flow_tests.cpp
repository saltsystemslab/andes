#include <gtest/gtest.h>
#include "static_test_lib/monad_flow_wrapper.h"

TEST(MonadFlowTest, TransformPresent) {
    EXPECT_EQ(test_monad_transform_present(), TEST_SUCCESS);
}

TEST(MonadFlowTest, TransformEmpty) {
    EXPECT_EQ(test_monad_transform_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, FilterPredTrue) {
    EXPECT_EQ(test_monad_filter_pred_true(), TEST_SUCCESS);
}

TEST(MonadFlowTest, FilterPredFalse) {
    EXPECT_EQ(test_monad_filter_pred_false(), TEST_SUCCESS);
}

TEST(MonadFlowTest, FilterEmpty) {
    EXPECT_EQ(test_monad_filter_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, BindStyleTransformPresent) {
    EXPECT_EQ(test_monad_bind_style_transform_present(), TEST_SUCCESS);
}

TEST(MonadFlowTest, BindStyleTransformDrop) {
    EXPECT_EQ(test_monad_bind_style_transform_drop(), TEST_SUCCESS);
}

TEST(MonadFlowTest, UnwrapOrPresent) {
    EXPECT_EQ(test_monad_unwrap_or_present(), TEST_SUCCESS);
}

TEST(MonadFlowTest, UnwrapOrEmpty) {
    EXPECT_EQ(test_monad_unwrap_or_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, WrapInThenTransform) {
    EXPECT_EQ(test_monad_wrap_in_then_transform(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ForEachPresent) {
    EXPECT_EQ(test_monad_for_each_present(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ForEachEmpty) {
    EXPECT_EQ(test_monad_for_each_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ReducePresent) {
    EXPECT_EQ(test_monad_reduce_present(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ReduceEmpty) {
    EXPECT_EQ(test_monad_reduce_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ReduceFanoutMixed) {
    EXPECT_EQ(test_monad_reduce_fanout_mixed(), TEST_SUCCESS);
}

// Phase 5: edge cases.

TEST(MonadFlowTest, ExpectedTransformOk) {
    EXPECT_EQ(test_expected_transform_ok(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ExpectedTransformError) {
    EXPECT_EQ(test_expected_transform_error(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ExpectedReduceOk) {
    EXPECT_EQ(test_expected_reduce_ok(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ExpectedReduceError) {
    EXPECT_EQ(test_expected_reduce_error(), TEST_SUCCESS);
}

TEST(MonadFlowTest, ExpectedBindStyle) {
    EXPECT_EQ(test_expected_bind_style(), TEST_SUCCESS);
}

TEST(MonadFlowTest, MultiElementTuplePresent) {
    EXPECT_EQ(test_monad_multi_element_tuple_present(), TEST_SUCCESS);
}

TEST(MonadFlowTest, MultiElementTupleEmpty) {
    EXPECT_EQ(test_monad_multi_element_tuple_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, WrapUnwrapRoundtrip) {
    EXPECT_EQ(test_monad_wrap_unwrap_roundtrip(), TEST_SUCCESS);
}

TEST(MonadFlowTest, LongChain) {
    EXPECT_EQ(test_monad_long_chain(), TEST_SUCCESS);
}

// Perf parity. These always pass; the assertion is "result is correct."
// The interesting output is the wall time printed to stdout.
TEST(MonadFlowTest, PerfBaseline1M) {
    EXPECT_EQ(test_perf_baseline_1M(), TEST_SUCCESS);
}

TEST(MonadFlowTest, PerfMonadic1M) {
    EXPECT_EQ(test_perf_monadic_1M(), TEST_SUCCESS);
}

TEST(MonadFlowTest, AggregateFanoutMixed) {
    EXPECT_EQ(test_monad_aggregate_fanout_mixed(), TEST_SUCCESS);
}

TEST(MonadFlowTest, AggregateByKeyFanoutMixed) {
    EXPECT_EQ(test_monad_aggregate_by_key_fanout_mixed(), TEST_SUCCESS);
}

TEST(MonadFlowTest, SubflowFanoutMixed) {
    EXPECT_EQ(test_monad_subflow_fanout_mixed(), TEST_SUCCESS);
}

TEST(MonadFlowTest, RecurseFanoutMixed) {
    EXPECT_EQ(test_monad_recurse_fanout_mixed(), TEST_SUCCESS);
}

TEST(MonadFlowTest, WhileLoopPresentAndEmpty) {
    EXPECT_EQ(test_monad_while_loop_present_and_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, WavePresentAndEmpty) {
    EXPECT_EQ(test_monad_wave_present_and_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, FrontierPresentAndEmpty) {
    EXPECT_EQ(test_monad_frontier_present_and_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, CarryPresentAndEmpty) {
    EXPECT_EQ(test_monad_carry_present_and_empty(), TEST_SUCCESS);
}

TEST(MonadFlowTest, CloseFanoutMixed) {
    EXPECT_EQ(test_monad_close_fanout_mixed(), TEST_SUCCESS);
}

TEST(MonadFlowTest, DeviceSubflowPresentAndEmpty) {
    EXPECT_EQ(test_monad_device_subflow_present_and_empty(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
