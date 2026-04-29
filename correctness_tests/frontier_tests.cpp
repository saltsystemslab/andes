#include <gtest/gtest.h>
#include "static_test_lib/frontier_wrapper.h"

class FrontierTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(FrontierTest, BasicSum) {
    EXPECT_EQ(test_frontier_basic_sum(), TEST_SUCCESS);
}

TEST_F(FrontierTest, NoChildren) {
    EXPECT_EQ(test_frontier_no_children(), TEST_SUCCESS);
}

TEST_F(FrontierTest, SingleChain) {
    EXPECT_EQ(test_frontier_single_chain(), TEST_SUCCESS);
}

TEST_F(FrontierTest, LargeFanout) {
    EXPECT_EQ(test_frontier_large_fanout(), TEST_SUCCESS);
}

TEST_F(FrontierTest, MultiRound) {
    EXPECT_EQ(test_frontier_multi_round(), TEST_SUCCESS);
}

TEST_F(FrontierTest, GraphInArgs) {
    EXPECT_EQ(test_frontier_graph_in_args(), TEST_SUCCESS);
}

TEST_F(FrontierTest, ReserveWrite) {
    EXPECT_EQ(test_frontier_reserve_write(), TEST_SUCCESS);
}

TEST_F(FrontierTest, WithReduce) {
    EXPECT_EQ(test_frontier_with_reduce(), TEST_SUCCESS);
}

TEST_F(FrontierTest, Block) {
    EXPECT_EQ(test_frontier_block(), TEST_SUCCESS);
}

TEST_F(FrontierTest, ContinuationReduce) {
    EXPECT_EQ(test_frontier_continuation_reduce(), TEST_SUCCESS);
}
