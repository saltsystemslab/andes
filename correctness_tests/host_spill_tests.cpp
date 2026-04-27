#include <gtest/gtest.h>
#include "static_test_lib/host_spill_wrapper.h"

TEST(HostSpillTest, SimpleTransform) {
    EXPECT_EQ(test_host_spill_simple_transform(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, ReduceSum) {
    EXPECT_EQ(test_host_spill_reduce_sum(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, ForEachTransform) {
    EXPECT_EQ(test_host_spill_for_each_transform(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, Subflow) {
    EXPECT_EQ(test_host_spill_subflow(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, WhileLoop) {
    EXPECT_EQ(test_host_spill_while_loop(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, Recurse) {
    EXPECT_EQ(test_host_spill_recurse(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, Filter) {
    EXPECT_EQ(test_host_spill_filter(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, Aggregate) {
    EXPECT_EQ(test_host_spill_aggregate(), HOST_TEST_SUCCESS);
}

TEST(HostSpillTest, ForcedSpill) {
    EXPECT_EQ(test_host_spill_forced(), HOST_TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
