#include <gtest/gtest.h>
#include "static_test_lib/aggregate_wrapper.h"

TEST(AggregateTest, SimpleAggregate) {
    EXPECT_EQ(test_aggregate_simple(), TEST_SUCCESS);
}

TEST(AggregateTest, AggregateExecution) {
    EXPECT_EQ(test_aggregate_execution(), TEST_SUCCESS);
}

TEST(AggregateTest, AggregateTuples) {
    EXPECT_EQ(test_aggregate_tuples(), TEST_SUCCESS);
}


TEST(AggregateTest, QuadFanoutOne) {
    EXPECT_EQ(test_aggregate_tuples_dynamic(1), TEST_SUCCESS);
}

TEST(AggregateTest, QuadFanoutTwo) {
    EXPECT_EQ(test_aggregate_tuples_dynamic(2), TEST_SUCCESS);
}

TEST(AggregateTest, QuadFanoutFive) {
    EXPECT_EQ(test_aggregate_tuples_dynamic(5), TEST_SUCCESS);
}

// Regression: filter fused immediately before .aggregate().
TEST(AggregateTest, WithFilterFanoutFour) {
    EXPECT_EQ(test_aggregate_with_filter(4), TEST_SUCCESS);
}

TEST(AggregateTest, WithFilterFanoutTen) {
    EXPECT_EQ(test_aggregate_with_filter(10), TEST_SUCCESS);
}

TEST(AggregateTest, AggregateBillion) {
    EXPECT_EQ(test_aggregate_billion(), TEST_SUCCESS);
}

TEST(AggregateTest, TwoAggregates) {
    EXPECT_EQ(test_aggregate_two_aggregates(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}