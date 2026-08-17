#ifndef REDUCER_WRAPPER_H
#define REDUCER_WRAPPER_H

#include <cstdint>

// Test result codes
constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Test functions
int test_simple_sum_reducer();
int test_min_reducer_int();
int test_max_reducer_int();
int test_sum_reducer_uint32();
int test_sum_reducer_uint64();
int test_min_reducer_uint32();
int test_max_reducer_uint64();
int test_bug8_fanout_transform_filter_reduce();
int test_bug11_legacy_reducer_stress();
int test_pipe_syntax_sum_reducer();
int test_large_reduce_typed_path();
// Large-N (> ExecutorBlockSize) coverage of the typed_reduce_kernel fast path
// across reducer kinds — the SUM-of-ones case above only checks one reducer.
int test_large_reduce_typed_min_u64();
int test_large_reduce_typed_max_u64();
int test_large_reduce_typed_sum_u64_tids();
int test_large_reduce_typed_sum_float();

#endif // REDUCER_WRAPPER_H
