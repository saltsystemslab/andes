#include <gtest/gtest.h>
#include "static_test_lib/inline_optimization_wrapper.h"

class InlineOptimizationTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(InlineOptimizationTest, TraitForEachFirst) {
    EXPECT_EQ(test_inline_trait_for_each_first(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, TraitTransformFirst) {
    EXPECT_EQ(test_inline_trait_transform_first(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, TraitBlockSizeGtOne) {
    EXPECT_EQ(test_inline_trait_block_size_gt_one(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, TraitMaySmemAllocOptOut) {
    EXPECT_EQ(test_inline_trait_may_smem_alloc_opt_out(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, MainFlowInlineForEachReduce) {
    EXPECT_EQ(test_main_flow_inline_for_each_reduce(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, SubflowInlineForEachReduce) {
    EXPECT_EQ(test_subflow_inline_for_each_reduce(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, WhileBodyInlineForEach) {
    EXPECT_EQ(test_while_body_inline_for_each(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, FallbackTransformFirst) {
    EXPECT_EQ(test_fallback_transform_first(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, DeviceFlowSubmitInlineForEach) {
    EXPECT_EQ(test_device_flow_submit_inline_for_each(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, DeviceFinalizeInlineForEach) {
    EXPECT_EQ(test_device_finalize_inline_for_each(), TEST_SUCCESS);
}

TEST_F(InlineOptimizationTest, TraitMaySmemAllocFallbackRuns) {
    EXPECT_EQ(test_inline_trait_may_smem_alloc_fallback_runs(), TEST_SUCCESS);
}
