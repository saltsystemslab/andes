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

TEST(AggregateByKeyTest, HighCollision) {
    EXPECT_EQ(test_abk_high_collision(), 0);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
