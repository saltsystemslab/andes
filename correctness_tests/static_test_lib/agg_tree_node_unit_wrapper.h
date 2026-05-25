/**
 * @file agg_tree_node_unit_wrapper.h
 * @brief Standalone unit tests for AggTreeNode<E, D>.
 *
 * Exercises the depth-D scalar tree primitive in isolation, without the
 * full deterministic_aggregate pipeline. Each test launches one small
 * kernel that builds + checks one piece of functionality and writes a
 * result code into managed memory.
 */

#pragma once

constexpr int TEST_TREE_SUCCESS = 0;
constexpr int TEST_TREE_FAILURE = 1;

// Depth-1 degenerate: strides == {1}, total_size == fanout[0],
// leaf_offset(i) == i. The Phase 1 zero-copy baseline.
int test_agg_tree_node_depth1();

// Depth-2: strides == {F_1, 1}, leaf_offset((i,j)) == i*F_1 + j.
int test_agg_tree_node_depth2();

// Depth-3: strides == {F_1*F_2, F_2, 1}.
int test_agg_tree_node_depth3();

// allocate() correctly zero-inits the data buffer (so unwritten leaves
// read as the zero T).
int test_agg_tree_node_zero_init();

// Concurrent leaf writes from many threads — each leaf has a unique
// offset by construction, so the final buffer must match the expected
// linear pattern bit-for-bit. Runs a depth-2 case with a few hundred
// leaves and verifies the full output array.
int test_agg_tree_node_concurrent_writes();

// Tagged-pointer round-trip: tag/untag preserves the original gallatin
// pointer; is_tree distinguishes tagged vs untagged.
int test_agg_view_tagged_pointer();
