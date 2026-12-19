#ifndef FOR_EACH_WRAPPER_H
#define FOR_EACH_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

int test_dims_get_size_2x2();
int test_dims_get_dims_from_tid_2x2();
int test_dims_get_size_3x4x5();
int test_dims_get_dims_from_tid_3x4x5();
int test_foreach_metadata_creation();
int test_foreach_metadata_get_coords();
int test_foreach_basic_flow();
int test_foreach_with_transform();
int test_foreach_with_reduce();
int test_foreach_with_reduce_u64();
int test_foreach_with_filter_and_reduce();
int test_foreach_nested_million();
int test_foreach_nested_billion();
int test_foreach_billion_block4();
int test_foreach_dynamic_fanout();
int test_foreach_small_fanout();
int test_foreach_million_fanout();
int test_foreach_zero_dims_no_close();
int test_foreach_2d_coords_typed_reduce();
int test_foreach_3d_coords_typed_reduce();
int test_foreach_2d_coords_in_subflow();
int test_foreach_no_fuse_runtime();
int test_foreach_partition_by();
int test_coords_2d_sort();
int test_coords_3d_scan();
int test_coords_2d_reduce_by_key();

#endif
