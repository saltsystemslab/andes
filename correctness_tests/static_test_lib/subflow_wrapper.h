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
int test_subflow_then_reduce();
int test_subflow_then_reduce_nested();
int test_subflow_then_reduce_fastpath();
int test_subflow_then_reduce_autotune_shape();
int test_subflow_reduce_u64_sum();
int test_subflow_reduce_float_sum();
int test_subflow_reduce_max_int();
int test_subflow_reduce_min_u32();
int test_subflow_reduce_struct();
int test_subflow_reduce_multiarg();
int test_subflow_filter_drops_all_into_aggregate();

// Regression — block_size > 1 on the last inner subflow holder must not
// over-decrement the parent reducer's pending_defers count (one decrement
// per LOGICAL task, not per cooperating thread). See task.cuh ~line 1356.
int test_subflow_block_single_inner_block2();
int test_subflow_block_two_inner_last_block2();
int test_subflow_block_fused_inner_block2();
int test_subflow_block_fused_inner_block4();
int test_subflow_block_fused_inner_block8();
int test_subflow_block_two_inner_last_block4();
int test_subflow_block_two_inner_first_block4();

#endif // SUBFLOW_WRAPPER_H
