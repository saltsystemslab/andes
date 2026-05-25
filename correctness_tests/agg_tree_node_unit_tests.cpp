#include <gtest/gtest.h>
#include "static_test_lib/agg_tree_node_unit_wrapper.h"

// Standalone unit tests for AggTreeNode<E, D> — the depth-D lock-free
// tree primitive for deterministic_aggregate (static-fanout case). Each
// test exercises one aspect of the data structure in isolation without
// touching the full executor / cascade pipeline.

TEST(AggTreeNodeUnitTest, Depth1)           { EXPECT_EQ(test_agg_tree_node_depth1(),            TEST_TREE_SUCCESS); }
TEST(AggTreeNodeUnitTest, Depth2)           { EXPECT_EQ(test_agg_tree_node_depth2(),            TEST_TREE_SUCCESS); }
TEST(AggTreeNodeUnitTest, Depth3)           { EXPECT_EQ(test_agg_tree_node_depth3(),            TEST_TREE_SUCCESS); }
TEST(AggTreeNodeUnitTest, ZeroInit)         { EXPECT_EQ(test_agg_tree_node_zero_init(),         TEST_TREE_SUCCESS); }
TEST(AggTreeNodeUnitTest, ConcurrentWrites) { EXPECT_EQ(test_agg_tree_node_concurrent_writes(), TEST_TREE_SUCCESS); }
TEST(AggTreeNodeUnitTest, TaggedPointer)    { EXPECT_EQ(test_agg_view_tagged_pointer(),         TEST_TREE_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
