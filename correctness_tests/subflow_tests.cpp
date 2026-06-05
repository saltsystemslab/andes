#include <gtest/gtest.h>
#include "static_test_lib/subflow_wrapper.h"

TEST(SubflowTest, BasicSubflow) {
    EXPECT_EQ(test_subflow_basic(), TEST_SUCCESS);
}

TEST(SubflowTest, SubflowWithResult) {
    EXPECT_EQ(test_subflow_with_result(), TEST_SUCCESS);
}

TEST(SubflowTest, NestedSubflows) {
    EXPECT_EQ(test_subflow_nested(), TEST_SUCCESS);
}

TEST(SubflowTest, SubflowWithReduce) {
    EXPECT_EQ(test_subflow_reduce(), TEST_SUCCESS);
}

TEST(SubflowTest, SubflowComplicated) {
    EXPECT_EQ(test_subflow_complicated(), TEST_SUCCESS);
}

// for_each → subflow → reduce, with the reduce consuming subflow results
// directly at the parent level.
TEST(SubflowTest, SubflowThenReduce) {
    EXPECT_EQ(test_subflow_then_reduce(), TEST_SUCCESS);
}

TEST(SubflowTest, SubflowThenReduceNested) {
    EXPECT_EQ(test_subflow_then_reduce_nested(), TEST_SUCCESS);
}

// Fast-path reducer (static identity/combine/commit) directly after a subflow —
// the minimal repro for the typed_reduce_kernel DeviceFuture-unwrap bug.
TEST(SubflowTest, SubflowThenReduceFastPath) {
    EXPECT_EQ(test_subflow_then_reduce_fastpath(), TEST_SUCCESS);
}

// The user's exact reported shape: op().block_range<>() transforms in the
// subflow + explicit .reduce(op(ReducerWrapper<FastSum>{}).block_range<>()).
TEST(SubflowTest, SubflowThenReduceAutotuneShape) {
    EXPECT_EQ(test_subflow_then_reduce_autotune_shape(), TEST_SUCCESS);
}

// Type-coverage matrix for subflow -> fast-path reduce: the DeviceFuture-unwrap
// must work across value_types (u64/float/u32/struct) and reducer forms
// (canned sum/max/min LambdaReducer, struct ReducerWrapper).
TEST(SubflowTest, SubflowReduceU64Sum) {
    EXPECT_EQ(test_subflow_reduce_u64_sum(), TEST_SUCCESS);
}
TEST(SubflowTest, SubflowReduceFloatSum) {
    EXPECT_EQ(test_subflow_reduce_float_sum(), TEST_SUCCESS);
}
TEST(SubflowTest, SubflowReduceMaxInt) {
    EXPECT_EQ(test_subflow_reduce_max_int(), TEST_SUCCESS);
}
TEST(SubflowTest, SubflowReduceMinU32) {
    EXPECT_EQ(test_subflow_reduce_min_u32(), TEST_SUCCESS);
}
TEST(SubflowTest, SubflowReduceStruct) {
    EXPECT_EQ(test_subflow_reduce_struct(), TEST_SUCCESS);
}

// Multi-arg: subflow returns two values, packed reducer value_type =
// CudaTuple<int,int> consumes the whole future result pack.
TEST(SubflowTest, SubflowReduceMultiArg) {
    EXPECT_EQ(test_subflow_reduce_multiarg(), TEST_SUCCESS);
}

// Bug 4 regression — for_each → subflow(transform → filter-all) → aggregate
// → transform. Pre-fix: aborted mid-kernel on the holder-queue drain
// assertion because every aggregate continuation was blocked on a
// subflow_future no one would write.
TEST(SubflowTest, FilterDropsAllIntoAggregate) {
    EXPECT_EQ(test_subflow_filter_drops_all_into_aggregate(), TEST_SUCCESS);
}

// ── Regression: inner subflow transform at block_size > 1 ─────────────────
// Pre-fix, FlowTask::run's end-of-chain decrement of the outer reducer's
// pending_defers fired from every cooperating thread, dropping the count
// by block_size× per logical task. The outer reducer then short-circuited
// to its identity (0) and the user-visible result silently went to 0.
// Fix is a `block_id == 0` gate on both atomicSub sites in task.cuh
// (success branch and was_skipped branch).
TEST(SubflowBlockRegression, SingleInnerBlock2) {
    EXPECT_EQ(test_subflow_block_single_inner_block2(), TEST_SUCCESS);
}
TEST(SubflowBlockRegression, TwoInnerLastBlock2_NonFused) {
    EXPECT_EQ(test_subflow_block_two_inner_last_block2(), TEST_SUCCESS);
}
TEST(SubflowBlockRegression, TwoInnerLastBlock4_NonFused) {
    EXPECT_EQ(test_subflow_block_two_inner_last_block4(), TEST_SUCCESS);
}
TEST(SubflowBlockRegression, TwoInnerFirstBlock4_NonFused) {
    EXPECT_EQ(test_subflow_block_two_inner_first_block4(), TEST_SUCCESS);
}
TEST(SubflowBlockRegression, FusedInnerBlock2) {
    EXPECT_EQ(test_subflow_block_fused_inner_block2(), TEST_SUCCESS);
}
TEST(SubflowBlockRegression, FusedInnerBlock4) {
    EXPECT_EQ(test_subflow_block_fused_inner_block4(), TEST_SUCCESS);
}
TEST(SubflowBlockRegression, FusedInnerBlock8) {
    EXPECT_EQ(test_subflow_block_fused_inner_block8(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
