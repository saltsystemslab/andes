#ifndef HOST_SPILL_WRAPPER_H
#define HOST_SPILL_WRAPPER_H

#include <cstdint>

constexpr int HOST_TEST_SUCCESS = 0;
constexpr int HOST_TEST_FAILURE = 1;

int test_host_spill_simple_transform();
int test_host_spill_reduce_sum();
int test_host_spill_for_each_transform();
int test_host_spill_subflow();
int test_host_spill_while_loop();
int test_host_spill_recurse();
int test_host_spill_filter();
int test_host_spill_aggregate();
int test_host_spill_forced();

#endif // HOST_SPILL_WRAPPER_H
