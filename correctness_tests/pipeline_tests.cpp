#include <gtest/gtest.h>
#include "static_test_lib/pipeline_wrapper.h"

// Device-resident staged pipeline (while_loop-of-subflows), one host launch.
TEST(PipelineTest, TwoStageValue) { EXPECT_EQ(test_pipeline_two_stage_value(), 1); }
TEST(PipelineTest, SingleStage)   { EXPECT_EQ(test_pipeline_single_stage(), 1); }
TEST(PipelineTest, SharedState)   { EXPECT_EQ(test_pipeline_shared_state(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
