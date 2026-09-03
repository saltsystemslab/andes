#ifndef COMPOSITION_MATRIX_WRAPPER_H
#define COMPOSITION_MATRIX_WRAPPER_H

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

int test_comp_foreach_transform_reduce();
int test_comp_transform_transform_reduce();
int test_comp_filter_reduce();
int test_comp_filter_all_reduce();
int test_comp_reduce_transform();
int test_comp_aggregate_transform();
int test_comp_aggregate_foreach_reduce();
int test_comp_close_transform();
int test_comp_filter_close_transform();
int test_comp_close_reduce();
int test_comp_close_terminal();
int test_comp_reduce_foreach_reduce();
int test_comp_filter_foreach_reduce();
int test_comp_aggregate_close_transform();
int test_comp_subflow_reduce();
int test_comp_while_reduce();
int test_comp_filter_filter_reduce();
int test_comp_filter_transform_reduce();
int test_comp_reduce_filter_transform();
int test_comp_transform_chain_reduce();
int test_comp_recurse_reduce();
int test_comp_detreduce_transform();
int test_comp_subflow_transform_reduce();
int test_comp_frontier_transform_reduce();
int test_comp_wave_reduce();

#endif // COMPOSITION_MATRIX_WRAPPER_H
