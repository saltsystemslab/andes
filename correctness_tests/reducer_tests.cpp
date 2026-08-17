#include <gtest/gtest.h>
#include "static_test_lib/reducer_wrapper.h"

TEST(ReducerTest, SimpleSumInt) {
    EXPECT_EQ(test_simple_sum_reducer(), TEST_SUCCESS);
}

TEST(ReducerTest, MinInt) {
    EXPECT_EQ(test_min_reducer_int(), TEST_SUCCESS);
}

TEST(ReducerTest, MaxInt) {
    EXPECT_EQ(test_max_reducer_int(), TEST_SUCCESS);
}

TEST(ReducerTest, SumUint32) {
    EXPECT_EQ(test_sum_reducer_uint32(), TEST_SUCCESS);
}

TEST(ReducerTest, SumUint64) {
    EXPECT_EQ(test_sum_reducer_uint64(), TEST_SUCCESS);
}

// Large-N reduce (100000 elements >> 256) that forces the typed_reduce_kernel
// fast path — the other reduce tests are 10 elements and take the slow path, so
// this is the only CI coverage of the typed kernel.
TEST(ReducerTest, LargeReduceTypedPath) {
    EXPECT_EQ(test_large_reduce_typed_path(), TEST_SUCCESS);
}

// The typed_reduce_kernel path exercised above only covered SUM-of-ones. These
// cover min / max / sum-of-tids / float-sum through the same large-N fast path,
// each with a closed-form expected value, so a reducer-specific regression in
// the typed kernel can't slip through silently.
TEST(ReducerTest, LargeReduceTypedPathMinU64) {
    EXPECT_EQ(test_large_reduce_typed_min_u64(), TEST_SUCCESS);
}

TEST(ReducerTest, LargeReduceTypedPathMaxU64) {
    EXPECT_EQ(test_large_reduce_typed_max_u64(), TEST_SUCCESS);
}

TEST(ReducerTest, LargeReduceTypedPathSumU64Tids) {
    EXPECT_EQ(test_large_reduce_typed_sum_u64_tids(), TEST_SUCCESS);
}

TEST(ReducerTest, LargeReduceTypedPathSumFloat) {
    EXPECT_EQ(test_large_reduce_typed_sum_float(), TEST_SUCCESS);
}

TEST(ReducerTest, MinUint32) {
    EXPECT_EQ(test_min_reducer_uint32(), TEST_SUCCESS);
}

TEST(ReducerTest, MaxUint64) {
    EXPECT_EQ(test_max_reducer_uint64(), TEST_SUCCESS);
}

TEST(ReducerTest, Bug8FanOutTransformFilterReduce) {
    EXPECT_EQ(test_bug8_fanout_transform_filter_reduce(), TEST_SUCCESS);
}

// andes_fuzz bug #11 — racy SIGABRT during executor cleanup observed only
// in the harness using the legacy accumulate/get_default reducer API
// (fast-path commit/combine harness is clean). Stress run mirrors the
// fuzzer's AFL persistent-loop pressure (50k iters of the same legacy
// reducer flow against the same executor). Passes iff no SIGABRT.
TEST(ReducerTest, Bug11LegacyReducerStress) {
    EXPECT_EQ(test_bug11_legacy_reducer_stress(), TEST_SUCCESS);
}

// Same flow shape as SimpleSumInt but built via `|` instead of method
// chaining. Verifies andes::for_each / andes::transform / andes::reduce
// + operator|(flow, builder) compose correctly.
TEST(ReducerTest, PipeSyntaxSumReducer) {
    EXPECT_EQ(test_pipe_syntax_sum_reducer(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
