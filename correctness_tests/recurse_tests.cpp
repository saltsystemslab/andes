#include <gtest/gtest.h>
#include "static_test_lib/recurse_wrapper.h"

class RecurseTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(RecurseTest, BasicWithReduce) {
    EXPECT_EQ(test_recurse_basic_with_reduce(), TEST_SUCCESS);
}

TEST_F(RecurseTest, TreeDepth3) {
    EXPECT_EQ(test_recurse_tree_depth3(), TEST_SUCCESS);
}

TEST_F(RecurseTest, ZeroSubtasks) {
    EXPECT_EQ(test_recurse_zero_subtasks(), TEST_SUCCESS);
}

TEST_F(RecurseTest, WithClose) {
    EXPECT_EQ(test_recurse_with_close(), TEST_SUCCESS);
}

TEST_F(RecurseTest, WithFilterAndReduce) {
    EXPECT_EQ(test_recurse_with_filter_and_reduce(), TEST_SUCCESS);
}

TEST_F(RecurseTest, LargeFanout) {
    EXPECT_EQ(test_recurse_large_fanout(), TEST_SUCCESS);
}

TEST_F(RecurseTest, KillTask) {
    EXPECT_EQ(test_recurse_kill_task(), TEST_SUCCESS);
}

TEST_F(RecurseTest, DimsSubtask) {
    EXPECT_EQ(test_recurse_dims_subtask(), TEST_SUCCESS);
}

TEST_F(RecurseTest, Block) {
    EXPECT_EQ(test_recurse_block(), TEST_SUCCESS);
}

// Bug 5 regression — recurse → filter (always-false) → transform → reduce.
// Pre-fix: aborted with "Future not ready" because no task wrote the future.
TEST_F(RecurseTest, FilterDropsAllToReduce) {
    EXPECT_EQ(test_recurse_filter_drops_all_to_reduce(), TEST_SUCCESS);
}
