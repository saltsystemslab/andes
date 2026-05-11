#include <gtest/gtest.h>
#include "static_test_lib/lambda_reducer_wrapper.h"

// Convenience helpers
TEST(LambdaReducerTest, SumReducerInt)    { EXPECT_EQ(test_sum_reducer_int(),    TEST_SUCCESS); }
TEST(LambdaReducerTest, SumReducerUint32) { EXPECT_EQ(test_sum_reducer_uint32(), TEST_SUCCESS); }
TEST(LambdaReducerTest, SumReducerUint64) { EXPECT_EQ(test_sum_reducer_uint64(), TEST_SUCCESS); }
TEST(LambdaReducerTest, SumReducerFloat)  { EXPECT_EQ(test_sum_reducer_float(),  TEST_SUCCESS); }
TEST(LambdaReducerTest, MaxReducerInt)    { EXPECT_EQ(test_max_reducer_int(),    TEST_SUCCESS); }
TEST(LambdaReducerTest, MaxReducerUint32) { EXPECT_EQ(test_max_reducer_uint32(), TEST_SUCCESS); }
TEST(LambdaReducerTest, MinReducerInt)    { EXPECT_EQ(test_min_reducer_int(),    TEST_SUCCESS); }
TEST(LambdaReducerTest, MinReducerUint32) { EXPECT_EQ(test_min_reducer_uint32(), TEST_SUCCESS); }
TEST(LambdaReducerTest, BitwiseOrReducer) { EXPECT_EQ(test_bitwise_or_reducer(), TEST_SUCCESS); }
TEST(LambdaReducerTest, BitwiseAndReducer){ EXPECT_EQ(test_bitwise_and_reducer(),TEST_SUCCESS); }

// Generic make_reducer
TEST(LambdaReducerTest, MakeReducerCustomSum)              { EXPECT_EQ(test_make_reducer_custom_sum(),              TEST_SUCCESS); }
TEST(LambdaReducerTest, MakeReducerSignedMinWithNegatives) { EXPECT_EQ(test_make_reducer_signed_min_with_negatives(),TEST_SUCCESS); }

// Edge cases
TEST(LambdaReducerTest, SingleElement) { EXPECT_EQ(test_lambda_reducer_single_element(), TEST_SUCCESS); }
TEST(LambdaReducerTest, LargeN)        { EXPECT_EQ(test_lambda_reducer_large_n(),        TEST_SUCCESS); }

// Composition / end-to-end
TEST(LambdaReducerTest, WithBlockRange) { EXPECT_EQ(test_lambda_reducer_with_block_range(), TEST_SUCCESS); }
TEST(LambdaReducerTest, FullPipeline)   { EXPECT_EQ(test_lambda_full_pipeline(),            TEST_SUCCESS); }

// Auto-wrap: transforms can return raw scalars without wrap()
TEST(LambdaReducerTest, TransformReturnsRawScalar)               { EXPECT_EQ(test_transform_returns_raw_scalar(),               TEST_SUCCESS); }
TEST(LambdaReducerTest, TransformReturnsExplicitTupleStillWorks) { EXPECT_EQ(test_transform_returns_explicit_tuple_still_works(),TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
