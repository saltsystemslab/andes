#ifndef FRONTIER_WRAPPER_H
#define FRONTIER_WRAPPER_H

#include <cstdint>

#define TEST_SUCCESS 1
#define TEST_FAILURE 0

// Basic: single seed, fan-out, verify sum
int test_frontier_basic_sum();

// All threads kill, no children — frontier drains immediately
int test_frontier_no_children();

// Single chain: each entry spawns exactly one child, N rounds deep
int test_frontier_single_chain();

// Large fan-out: one seed spawns many children
int test_frontier_large_fanout();

// Multi-round: binary tree expansion over multiple rounds
int test_frontier_multi_round();

// Graph-in-args: pass large struct per entry (tests larger ArgPack)
int test_frontier_graph_in_args();

// Reserve + write: batched atomic pattern
int test_frontier_reserve_write();

// Frontier with continuation: frontier drains, then reduce runs
int test_frontier_with_reduce();

// Frontier with block<32>: cooperative threads within entries
int test_frontier_block();

// Frontier with reduce continuation: entries that don't kill flow into reduce
int test_frontier_continuation_reduce();

#endif
