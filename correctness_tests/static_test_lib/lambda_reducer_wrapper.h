#ifndef LAMBDA_REDUCER_WRAPPER_H
#define LAMBDA_REDUCER_WRAPPER_H

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Convenience helpers
int test_sum_reducer_int();
int test_sum_reducer_uint32();
int test_sum_reducer_uint64();
int test_sum_reducer_float();
int test_max_reducer_int();
int test_max_reducer_uint32();
int test_min_reducer_int();
int test_min_reducer_uint32();
int test_bitwise_or_reducer();
int test_bitwise_and_reducer();

// Generic make_reducer
int test_make_reducer_custom_sum();
int test_make_reducer_signed_min_with_negatives();

// Edge cases
int test_lambda_reducer_single_element();
int test_lambda_reducer_large_n();

// Composition with op().block_range()
int test_lambda_reducer_with_block_range();

// Mix lambda reducer with lambda transforms — proves end-to-end pipeline
int test_lambda_full_pipeline();

// Auto-wrap: transforms can return raw scalars without wrap()
int test_transform_returns_raw_scalar();
int test_transform_returns_explicit_tuple_still_works();

#endif // LAMBDA_REDUCER_WRAPPER_H
