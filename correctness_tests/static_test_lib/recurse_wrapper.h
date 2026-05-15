#ifndef RECURSE_WRAPPER_H
#define RECURSE_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

int test_recurse_basic_with_reduce();
int test_recurse_tree_depth3();
int test_recurse_zero_subtasks();
int test_recurse_with_close();
int test_recurse_with_filter_and_reduce();
int test_recurse_large_fanout();
int test_recurse_kill_task();
int test_recurse_dims_subtask();
int test_recurse_block();
int test_recurse_filter_drops_all_to_reduce();

#endif
