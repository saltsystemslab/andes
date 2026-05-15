#ifndef SUBFLOW_WRAPPER_H
#define SUBFLOW_WRAPPER_H

#include <cstdint>

// Test result codes
constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Test functions
int test_subflow_basic();
int test_subflow_with_result();
int test_subflow_nested();
int test_subflow_reduce();
int test_subflow_complicated();
int test_subflow_filter_drops_all_into_aggregate();

#endif // SUBFLOW_WRAPPER_H
