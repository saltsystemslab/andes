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

// Bug 4 regression — for_each → subflow(transform → filter-all) → aggregate
// → transform. Pre-fix: aborted mid-kernel on the holder-queue drain
// assertion because every aggregate continuation was blocked on a
// subflow_future no one would write.
TEST(SubflowTest, FilterDropsAllIntoAggregate) {
    EXPECT_EQ(test_subflow_filter_drops_all_into_aggregate(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
