#ifndef AGGREGATE_WRAPPER_H
#define AGGREGATE_WRAPPER_H

#include <cstdint>

// Test result codes
constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Test functions
int test_aggregate_simple();
int test_aggregate_execution();
int test_aggregate_tuples();
int test_aggregate_tuples_dynamic(int for_each_fanout);
int test_aggregate_with_filter(int for_each_fanout);
int test_aggregate_billion();
int test_aggregate_two_aggregates();
// Content verification (not just execution/size): aggregate [0,N) and check the
// summed multiset; and the empty-input (filter-drops-all) edge.
int test_aggregate_element_identity();
int test_aggregate_empty_input();

#endif // AGGREGATE_WRAPPER_H
