#include <gtest/gtest.h>
#include "static_test_lib/device_buffer_wrapper.h"

// device_buffer<T>: RAII host<->device data plane.
TEST(DeviceBufferTest, Roundtrip)      { EXPECT_EQ(test_device_buffer_roundtrip(), 1); }
TEST(DeviceBufferTest, MoveOwnership)  { EXPECT_EQ(test_device_buffer_move(), 1); }
TEST(DeviceBufferTest, FillZeroResize) { EXPECT_EQ(test_device_buffer_fill_zero_resize(), 1); }

// flow(...).run(): submit + launch_tasks + get in one call.
TEST(FlowRunTest, WithResult)     { EXPECT_EQ(test_run_with_result(), 1); }
TEST(FlowRunTest, FireAndForget)  { EXPECT_EQ(test_run_fire_and_forget(), 1); }

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
