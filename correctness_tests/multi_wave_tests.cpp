#include <gtest/gtest.h>
#include "static_test_lib/multi_wave_wrapper.h"

class MultiWaveTest : public ::testing::Test {
protected:
    void SetUp() override { ensure_allocator_multi_wave(); }
};

TEST_F(MultiWaveTest, CycleOrder)                 { EXPECT_EQ(test_multi_wave_cycle_order(), 1); }
TEST_F(MultiWaveTest, ThreeFunctionCycle)         { EXPECT_EQ(test_multi_wave_three_function_cycle(), 1); }
TEST_F(MultiWaveTest, SchedulePicks)              { EXPECT_EQ(test_multi_wave_schedule_picks(), 1); }
TEST_F(MultiWaveTest, SyncReadsPhaseOutput)       { EXPECT_EQ(test_multi_wave_sync_reads_phase_output(), 1); }
TEST_F(MultiWaveTest, ContinuationGetsFinalArgs)  { EXPECT_EQ(test_multi_wave_continuation_gets_final_args(), 1); }
