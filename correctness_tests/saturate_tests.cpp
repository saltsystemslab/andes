#include <gtest/gtest.h>
#include "static_test_lib/saturate_wrapper.h"

// The recurse->reduce coarsening lever (.saturate<W>()) must be answer-preserving:
// coarsening changes HOW the tree is traversed (fold inline past width W vs.
// spawn), never WHAT it sums to. Baseline and every width must agree on 2^D.

TEST(SaturateTest, Baseline) {
    EXPECT_EQ(test_saturate_baseline(), TEST_SUCCESS);
}

TEST(SaturateTest, Width8) {
    EXPECT_EQ(test_saturate_w8(), TEST_SUCCESS);
}

TEST(SaturateTest, Width64) {
    EXPECT_EQ(test_saturate_w64(), TEST_SUCCESS);
}

TEST(SaturateTest, Width512) {
    EXPECT_EQ(test_saturate_w512(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseBaseline) {
    EXPECT_EQ(test_saturate_close_baseline(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseW1) {
    EXPECT_EQ(test_saturate_close_w1(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseW8) {
    EXPECT_EQ(test_saturate_close_w8(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseW64) {
    EXPECT_EQ(test_saturate_close_w64(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseW1024) {
    EXPECT_EQ(test_saturate_close_w1024(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseAuto) {
    EXPECT_EQ(test_saturate_close_auto(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseLiveThenStage) {
    EXPECT_EQ(test_saturate_close_live_then_stage(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseSparseArrival) {
    EXPECT_EQ(test_saturate_close_sparse_arrival(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseNoArrival) {
    EXPECT_EQ(test_saturate_close_no_arrival(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseDeepChain) {
    EXPECT_EQ(test_saturate_close_deep_chain(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseMixedTypes) {
    EXPECT_EQ(test_saturate_close_mixed_types(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseForEachRoots) {
    EXPECT_EQ(test_saturate_close_for_each_roots(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseYield) {
    EXPECT_EQ(test_saturate_close_yield(), TEST_SUCCESS);
}

TEST(SaturateTest, CloseStop) {
    EXPECT_EQ(test_saturate_close_stop(), TEST_SUCCESS);
}

TEST(SaturateTest, ReduceFold) {
    EXPECT_EQ(test_saturate_reduce_fold(), TEST_SUCCESS);
}

TEST(SaturateTest, DeepReduce) {
    EXPECT_EQ(test_saturate_deep_reduce(), TEST_SUCCESS);
}

TEST(SaturateTest, DeepClose) {
    EXPECT_EQ(test_saturate_deep_close(), TEST_SUCCESS);
}

TEST(SaturateTest, FrontierTree) {
    EXPECT_EQ(test_saturate_frontier_tree(), TEST_SUCCESS);
}

TEST(SaturateTest, FrontierDeepChain) {
    EXPECT_EQ(test_saturate_frontier_deep_chain(), TEST_SUCCESS);
}

TEST(SaturateTest, FrontierReduce) {
    EXPECT_EQ(test_saturate_frontier_reduce(), TEST_SUCCESS);
}

TEST(SaturateTest, FrontierStop) {
    EXPECT_EQ(test_saturate_frontier_stop(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
