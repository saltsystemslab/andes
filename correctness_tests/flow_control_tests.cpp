#include <gtest/gtest.h>
#include "static_test_lib/flow_control_wrapper.h"

TEST(FlowControl, FrontierGrows)              { EXPECT_EQ(test_fc_frontier_grows(), TEST_SUCCESS); }
TEST(FlowControl, FrontierGrowsReserveWrite)  { EXPECT_EQ(test_fc_frontier_grows_reserve_write(), TEST_SUCCESS); }
TEST(FlowControl, FrontierTryReserve)         { EXPECT_EQ(test_fc_frontier_try_reserve(), TEST_SUCCESS); }
TEST(FlowControl, FrontierTeamReserve)        { EXPECT_EQ(test_fc_frontier_team_reserve(), TEST_SUCCESS); }
TEST(FlowControl, CancelFrontier)             { EXPECT_EQ(test_fc_cancel_frontier(), TEST_SUCCESS); }
TEST(FlowControl, DeadlineFrontier)           { EXPECT_EQ(test_fc_deadline_frontier(), TEST_SUCCESS); }
TEST(FlowControl, CancelWave)                 { EXPECT_EQ(test_fc_cancel_wave(), TEST_SUCCESS); }
TEST(FlowControl, CancelRecurse)              { EXPECT_EQ(test_fc_cancel_recurse(), TEST_SUCCESS); }
TEST(FlowControl, HostCancel)                 { EXPECT_EQ(test_fc_host_cancel(), TEST_SUCCESS); }
TEST(FlowControl, StopTree)                   { EXPECT_EQ(test_fc_stop_tree(), TEST_SUCCESS); }
TEST(FlowControl, StopSubflow)                { EXPECT_EQ(test_fc_stop_subflow(), TEST_SUCCESS); }
TEST(FlowControl, FrontierYield)              { EXPECT_EQ(test_fc_frontier_yield(), TEST_SUCCESS); }
TEST(FlowControl, RecurseYield)               { EXPECT_EQ(test_fc_recurse_yield(), TEST_SUCCESS); }
TEST(FlowControl, RecurseHeartbeat)           { EXPECT_EQ(test_fc_recurse_heartbeat(), TEST_SUCCESS); }
TEST(FlowControl, RecurseHeartbeatClose)      { EXPECT_EQ(test_fc_recurse_heartbeat_close(), TEST_SUCCESS); }
TEST(FlowControl, SaturateLegacyReducer)      { EXPECT_EQ(test_fc_saturate_legacy_reducer(), TEST_SUCCESS); }
TEST(FlowControl, CoroFrontier)               { EXPECT_EQ(test_fc_coro_frontier(), TEST_SUCCESS); }
TEST(FlowControl, CoroRecurse)                { EXPECT_EQ(test_fc_coro_recurse(), TEST_SUCCESS); }
TEST(FlowControl, CoroStop)                   { EXPECT_EQ(test_fc_coro_stop(), TEST_SUCCESS); }
TEST(FlowControl, CoroTeamYield) { EXPECT_EQ(test_fc_coro_team_yield(), TEST_SUCCESS); }
TEST(FlowControl, CoroTeamFork) { EXPECT_EQ(test_fc_coro_team_fork(), TEST_SUCCESS); }
TEST(FlowControl, CoroTeamJoin) { EXPECT_EQ(test_fc_coro_team_join(), TEST_SUCCESS); }
TEST(FlowControl, CoroTeamRaceAwait) { EXPECT_EQ(test_fc_coro_team_race_await(), TEST_SUCCESS); }
TEST(FlowControl, CoroFullBlockTeam) { EXPECT_EQ(test_fc_coro_full_block_team(), TEST_SUCCESS); }
TEST(FlowControl, CoroTeamCheckpoint) { EXPECT_EQ(test_fc_coro_team_checkpoint(), TEST_SUCCESS); }
TEST(FlowControl, CoroTeamRecurse) { EXPECT_EQ(test_fc_coro_team_recurse(), TEST_SUCCESS); }
TEST(FlowControl, CoroRecurseFork) { EXPECT_EQ(test_fc_coro_recurse_fork(), TEST_SUCCESS); }
TEST(FlowControl, CoroRecurseJoin) { EXPECT_EQ(test_fc_coro_recurse_join(), TEST_SUCCESS); }
TEST(FlowControl, CoroRecurseAwaitCheckpoint) { EXPECT_EQ(test_fc_coro_recurse_await_checkpoint(), TEST_SUCCESS); }
TEST(FlowControl, CoroRecurseTeamJoin) { EXPECT_EQ(test_fc_coro_recurse_team_join(), TEST_SUCCESS); }
TEST(FlowControl, FoldRespectsKill) { EXPECT_EQ(test_fc_fold_respects_kill(), TEST_SUCCESS); }
TEST(FlowControl, DeadlineHelper)             { EXPECT_EQ(test_fc_deadline_helper(), TEST_SUCCESS); }
TEST(FlowControl, WarpUtils)                  { EXPECT_EQ(test_fc_warp_utils(), TEST_SUCCESS); }
TEST(FlowControl, OwnedSpan)                 { EXPECT_EQ(test_fc_owned_span(), TEST_SUCCESS); }
