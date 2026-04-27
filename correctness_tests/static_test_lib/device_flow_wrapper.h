#ifndef DEVICE_FLOW_WRAPPER_H
#define DEVICE_FLOW_WRAPPER_H

#include <cstdint>

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Device-side flow construction tests
int test_device_flow_simple_transform();
int test_device_flow_with_reduce();
int test_device_flow_submit_fire_and_forget();
int test_device_finalize_with_future();
int test_device_flow_chain_two_flows_via_future();
int test_device_flow_subflow();
int test_device_subflow_host_flow();
int test_device_subflow_with_reduce();
int test_device_subflow_nested_in_subflow();
int test_device_subflow_sequential();
int test_device_subflow_then_for_each();
int test_device_subflow_large_fanout();
int test_device_subflow_multi_value();
int test_device_subflow_no_continuation();

#endif // DEVICE_FLOW_WRAPPER_H
