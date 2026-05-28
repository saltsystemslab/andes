#include <gtest/gtest.h>
#include "static_test_lib/agg_phase3_unit_wrapper.h"

// Standalone unit tests for the new Phase 3 data structures
// (AggOp / AggNode / AggSlot / AggChain). Each test exercises one piece
// of functionality without touching the full deterministic_aggregate
// executor / cascade pipeline.

TEST(AggPhase3UnitTest, SlotTagging)        { EXPECT_EQ(test_agg_phase3_slot_tagging(),        TEST_SUCCESS); }
TEST(AggPhase3UnitTest, NodeAlloc)          { EXPECT_EQ(test_agg_phase3_node_alloc(),          TEST_SUCCESS); }
TEST(AggPhase3UnitTest, OpInit)             { EXPECT_EQ(test_agg_phase3_op_init(),             TEST_SUCCESS); }
TEST(AggPhase3UnitTest, RegisterBasic)      { EXPECT_EQ(test_agg_phase3_register_basic(),      TEST_SUCCESS); }
TEST(AggPhase3UnitTest, RegisterGrow)       { EXPECT_EQ(test_agg_phase3_register_grow(),       TEST_SUCCESS); }
TEST(AggPhase3UnitTest, ChainReserve)       { EXPECT_EQ(test_agg_phase3_chain_reserve(),       TEST_SUCCESS); }
TEST(AggPhase3UnitTest, ChainTotal)         { EXPECT_EQ(test_agg_phase3_chain_total(),         TEST_SUCCESS); }
TEST(AggPhase3UnitTest, RegisterConcurrent) { EXPECT_EQ(test_agg_phase3_register_concurrent(), TEST_SUCCESS); }
TEST(AggPhase3UnitTest, RegisterCrossChunks) { EXPECT_EQ(test_agg_phase3_register_cross_chunks(), TEST_SUCCESS); }
TEST(AggPhase3UnitTest, RegisterMultiDepth)  { EXPECT_EQ(test_agg_phase3_register_multi_depth(),  TEST_SUCCESS); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
