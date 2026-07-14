#include <gtest/gtest.h>
#include "static_test_lib/aggregate_by_key_wrapper.h"

TEST(AggregateByKeyTest, Basic10Keys) {
    EXPECT_EQ(test_abk_basic_10_keys(), 0);
}

TEST(AggregateByKeyTest, SingleKey) {
    EXPECT_EQ(test_abk_single_key(), 0);
}

TEST(AggregateByKeyTest, AllSameKey) {
    EXPECT_EQ(test_abk_all_same_key(), 0);
}

TEST(AggregateByKeyTest, LargeTableSparseKeys) {
    EXPECT_EQ(test_abk_large_table_sparse_keys(), 0);
}

TEST(AggregateByKeyTest, MaxCapacityFilled) {
    EXPECT_EQ(test_abk_max_capacity_filled(), 0);
}

TEST(AggregateByKeyTest, DuplicateKeysMultipleValues) {
    EXPECT_EQ(test_abk_duplicate_keys_multiple_values(), 0);
}

TEST(AggregateByKeyTest, WithFilterAndReduce) {
    EXPECT_EQ(test_abk_with_filter_and_reduce(), 0);
}

// Regression: filter fused immediately BEFORE aggregate_by_key (not after).
TEST(AggregateByKeyTest, WithPrecedingFilter) {
    EXPECT_EQ(test_abk_with_preceding_filter(), 0);
}

// aggregate_by_key as the terminal operation (nothing consumes the table).
TEST(AggregateByKeyTest, TerminalWithResult) {
    EXPECT_EQ(test_abk_terminal_with_result(), 0);
}

TEST(AggregateByKeyTest, TerminalFinalize) {
    EXPECT_EQ(test_abk_terminal_finalize(), 0);
}

TEST(AggregateByKeyTest, HighCollision) {
    EXPECT_EQ(test_abk_high_collision(), 0);
}

TEST(AggregateByKeyTest, WithArgs) {
    EXPECT_EQ(test_abk_with_args(), 0);
}

TEST(AggregateByKeyTest, Uint64Keys) {
    EXPECT_EQ(test_abk_uint64_keys(), 0);
}

TEST(AggregateByKeyTest, FloatValues) {
    EXPECT_EQ(test_abk_float_values(), 0);
}

TEST(AggregateByKeyTest, WithMultiArgs) {
    EXPECT_EQ(test_abk_with_multi_args(), 0);
}

TEST(AggregateByKeyTest, Uint64KeyWithArgs) {
    EXPECT_EQ(test_abk_uint64_key_with_args(), 0);
}

TEST(AggregateByKeyTest, TupleValueType) {
    EXPECT_EQ(test_abk_tuple_value_type(), 0);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
