#include <gtest/gtest.h>
#include "static_test_lib/device_flow_wrapper.h"

TEST(DeviceFlowTest, SimpleTransform) {
    EXPECT_EQ(test_device_flow_simple_transform(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, WithReduce) {
    EXPECT_EQ(test_device_flow_with_reduce(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, SubmitFireAndForget) {
    EXPECT_EQ(test_device_flow_submit_fire_and_forget(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceFinalizeWithFuture) {
    EXPECT_EQ(test_device_finalize_with_future(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, ChainTwoFlowsViaFuture) {
    EXPECT_EQ(test_device_flow_chain_two_flows_via_future(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflow) {
    EXPECT_EQ(test_device_flow_subflow(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowHostFlow) {
    EXPECT_EQ(test_device_subflow_host_flow(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowWithReduce) {
    EXPECT_EQ(test_device_subflow_with_reduce(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowNestedInSubflow) {
    EXPECT_EQ(test_device_subflow_nested_in_subflow(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowSequential) {
    EXPECT_EQ(test_device_subflow_sequential(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowThenForEach) {
    EXPECT_EQ(test_device_subflow_then_for_each(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowLargeFanout) {
    EXPECT_EQ(test_device_subflow_large_fanout(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowMultiValue) {
    EXPECT_EQ(test_device_subflow_multi_value(), TEST_SUCCESS);
}

TEST(DeviceFlowTest, DeviceSubflowNoContinuation) {
    EXPECT_EQ(test_device_subflow_no_continuation(), TEST_SUCCESS);
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
