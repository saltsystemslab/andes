#include <gtest/gtest.h>
#include "static_test_lib/wave_in_while_loop_wrapper.h"

class WaveInWhileLoopTest : public ::testing::Test {
protected:
    void SetUp() override {
        ensure_allocator_wave_in_while_loop();
    }
};

TEST_F(WaveInWhileLoopTest, TransformThenWaveBody) {
    EXPECT_EQ(test_transform_then_wave_body(), 1);
}

TEST_F(WaveInWhileLoopTest, WaveMultipleRelaunchesBody) {
    EXPECT_EQ(test_wave_multiple_relaunches_body(), 1);
}

TEST_F(WaveInWhileLoopTest, LightSelectorWaveBody) {
    EXPECT_EQ(test_light_selector_wave_body(), 1);
}

TEST_F(WaveInWhileLoopTest, StaticSelectorWaveBody) {
    EXPECT_EQ(test_static_selector_wave_body(), 1);
}
