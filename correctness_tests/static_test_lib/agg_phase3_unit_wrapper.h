/**
 * @file agg_phase3_unit_wrapper.h
 * @brief Standalone unit tests for the new Phase 3 data structures.
 *
 * Exercises AggOp / AggNode / AggSlot / AggChain in isolation, without
 * the full deterministic_aggregate pipeline. Each test launches a small
 * kernel that builds + checks one piece of functionality and writes a
 * result code into managed memory.
 */

#pragma once

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Slot tagging round-trip: pack/unpack inline + ptr kinds.
int test_agg_phase3_slot_tagging();

// Node allocation: fields set, slots zero-initialised.
int test_agg_phase3_node_alloc();

// Op init: registry is empty after init.
int test_agg_phase3_op_init();

// Register one node at depth=0, then one at depth=1.
int test_agg_phase3_register_basic();

// Register many nodes at the same depth, force capacity growth.
int test_agg_phase3_register_grow();

// Chain reserve_slot returns distinct slot ptrs; crosses chunk boundary.
int test_agg_phase3_chain_reserve();

// Chain total sums chunk slot counts correctly.
int test_agg_phase3_chain_total();

// Stress: register many nodes concurrently across many threads.
int test_agg_phase3_register_concurrent();

// Stress: register enough nodes to require multiple chunks per depth.
int test_agg_phase3_register_cross_chunks();

// Stress: register concurrently at multiple depths.
int test_agg_phase3_register_multi_depth();
