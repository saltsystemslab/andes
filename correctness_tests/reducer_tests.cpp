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

TEST(ReducerTest, MinUint32) {
    EXPECT_EQ(test_min_reducer_uint32(), TEST_SUCCESS);
}

TEST(ReducerTest, MaxUint64) {
    EXPECT_EQ(test_max_reducer_uint64(), TEST_SUCCESS);
}

TEST(ReducerTest, Bug8FanOutTransformFilterReduce) {
    EXPECT_EQ(test_bug8_fanout_transform_filter_reduce(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
