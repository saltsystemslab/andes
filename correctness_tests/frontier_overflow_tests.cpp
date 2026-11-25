#include <gtest/gtest.h>
#include "static_test_lib/frontier_overflow_wrapper.h"

// A frontier entry the next buffer cannot hold (no in-round growth room here)
// is spilled and appended to the next round: no entry is dropped.

TEST(FrontierOverflow, Wide) { EXPECT_EQ(test_frontier_overflow_wide(), FO_SUCCESS); }
TEST(FrontierOverflow, Team) { EXPECT_EQ(test_frontier_overflow_team(), FO_SUCCESS); }
TEST(FrontierOverflow, DimsWrite) { EXPECT_EQ(test_frontier_overflow_dims_write(), FO_SUCCESS); }
TEST(FrontierOverflow, Unbalanced) { EXPECT_EQ(test_frontier_overflow_unbalanced(), FO_SUCCESS); }
TEST(FrontierOverflow, Continuation) { EXPECT_EQ(test_frontier_overflow_continuation(), FO_SUCCESS); }
TEST(FrontierOverflow, Yield) { EXPECT_EQ(test_frontier_overflow_yield(), FO_SUCCESS); }
TEST(FrontierOverflow, Stop) { EXPECT_EQ(test_frontier_overflow_stop(), FO_SUCCESS); }

TEST(FrontierTiny, GrowEveryRound) { EXPECT_EQ(test_frontier_tiny_grow_every_round(), FO_SUCCESS); }
TEST(FrontierTiny, Wide) { EXPECT_EQ(test_frontier_tiny_wide(), FO_SUCCESS); }
TEST(FrontierTiny, Burst) { EXPECT_EQ(test_frontier_tiny_burst(), FO_SUCCESS); }
TEST(FrontierTiny, Accordion) { EXPECT_EQ(test_frontier_tiny_accordion(), FO_SUCCESS); }
TEST(FrontierTiny, Reduce) { EXPECT_EQ(test_frontier_tiny_reduce(), FO_SUCCESS); }
TEST(FrontierTiny, GrowWarning) { EXPECT_EQ(test_frontier_tiny_grow_warning(), FO_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
