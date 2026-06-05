#include <gtest/gtest.h>
#include "static_test_lib/typed_kernel_chain_wrapper.h"

// Exercises the typed_reduce_kernel / typed_run_kernel fast paths across
// the chain shapes LastHolderIsFastReduce and has_close_ending admit:
// TRANSFORM + FILTER in any order before a terminal REDUCE or CLOSE.

class TypedKernelChainTests : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(TypedKernelChainTests, TransformReduce) {
    int result = 0;
    test_typed_kernel_transform_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, REDUCE] chain produced wrong sum";
}

TEST_F(TypedKernelChainTests, TwoTransformsReduce) {
    int result = 0;
    test_typed_kernel_two_transforms_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, T, REDUCE] chain produced wrong sum — generic transform-chain fast path";
}

TEST_F(TypedKernelChainTests, TransformFilterReduce) {
    int result = 0;
    test_typed_kernel_transform_filter_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, F, REDUCE] chain produced wrong sum — filter at end of middle";
}

TEST_F(TypedKernelChainTests, InterspersedFilterReduce) {
    int result = 0;
    test_typed_kernel_interspersed_filter_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, F, T, T, REDUCE] chain produced wrong sum — filter interspersed";
}

TEST_F(TypedKernelChainTests, TransformCloseReduce) {
    int result = 0;
    test_typed_kernel_transform_close_reduce(&result);
    EXPECT_EQ(result, 1) << "[T, T, CLOSE, T, REDUCE] chain — close-forward should carry thread-0's value";
}

// NOTE: a [T, F, T, CLOSE, T, REDUCE] test was originally part of this
// suite but covers a slow-path interaction (FILTER + CLOSE chains route
// through FlowTask::run because has_close_ending excludes FILTER) whose
// winning-task semantics depend on the slow path's CloseMetadata
// `guaranteed_first` configuration. Coverage for filter-around-close
// lives in close_tests (CloseTests.WithFilter50Percent /
// WithSingleThreadFilter). The typed-kernel surface only owns the
// no-FILTER close case (TransformCloseReduce above).
