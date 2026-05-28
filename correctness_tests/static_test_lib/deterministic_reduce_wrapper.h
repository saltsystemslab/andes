#ifndef DETERMINISTIC_REDUCE_WRAPPER_H
#define DETERMINISTIC_REDUCE_WRAPPER_H

#include <cstdint>

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Phase 1 surface: for_each(N) -> transform -> deterministic_reduce(r).
// Each test returns TEST_SUCCESS / TEST_FAILURE; rich diagnostics print to stderr
// inside the wrapper so a failing assertion is easy to triage from the GTest log.

// Sanity: sum 1..10 with deterministic_reduce. Should equal the plain reduce.
int test_det_reduce_sum_int();

// Reproducibility: run the same float-sum 32 times; assert bitwise-identical
// across all runs. Demonstrates run-to-run determinism even for non-associative
// float addition (a property the plain atomic-commit reduce does not guarantee
// when block scheduling shifts).
int test_det_reduce_float_bitwise_stable();

// Serial-equivalence: pick an associative, non-commutative combine — affine
// linear-map composition (a, b): map x -> a*x + b. Composition is matrix mul
// in 2x2 triangular form, so it is associative but not commutative. Verify the
// device result equals a host-computed serial left-fold over the input sequence.
int test_det_reduce_noncommutative_affine();

// Large-N: deterministic sum of N ones, expect N. Exercises the per-slot store
// + sequential fold path at scale.
int test_det_reduce_large_n();

// Recurse: a binary-tree recurse body that sums all node depths. Exercises
// the Phase 2 path — sub-DetView allocation in ctx.subtask, cascade up
// through parent_slot/parent_pending, multi-level fold.
int test_det_reduce_recurse_depth_sum();

// Nested for_each: for_each(10).for_each(10).for_each(10).reduce(sum_int).
// Exercises FOR_EACH-spawning threads correctly claiming their body slot
// in the parent DetView; result must be 1000 (the leaf count).
int test_det_reduce_nested_for_each();

// Multi-call ctx.subtask per body: a binary-tree recurse that spawns two
// children with separate ctx.subtask calls (the canonical pattern). Verifies
// that each call gets its own subtree slot in the parent DetView.
int test_det_reduce_recurse_two_subtask_calls();

// Larger tree (depth 16, 2^16 ≈ 65K leaves) where each leaf contributes its
// global TID. Verifies serial-equivalent ordering at depth + scale.
int test_det_reduce_tree_tid_sum();

// Multi-arg recurse: body takes (depth, base_tid), spawns two children with
// halved depth and doubled base_tid. Leaves return their unique TID. Verifies
// that the RECURSE type-tracing fix correctly forwards the body's return
// type to deterministic_reduce.
int test_det_reduce_recurse_multi_arg_tid_sum();

// Wider fanout: body calls ctx.subtask 8 times per recursion. Verifies the
// dynamic SubtreeChain path beyond the old fixed 4-call limit.
int test_det_reduce_recurse_wide_fanout();

// Deep tree (depth 18, 262144 leaves): stress test for the chain + view
// allocation pathways under pressure.
int test_det_reduce_tree_deep();

// Even deeper tree (depth 20, ~1M leaves). Requires larger executor pool.
int test_det_reduce_tree_depth_20();

// Mixed pattern: top-level for_each spawns N independent recurse subtrees;
// the deterministic reduce sees all leaves across all subtrees.
int test_det_reduce_for_each_then_recurse();

// Full mixed pipeline: for_each → transform → recurse → deterministic_reduce.
int test_det_reduce_for_each_transform_recurse();

// Multi-field struct reducer: per-leaf contributes (v, v, v, 1) into a
// (min, max, sum, count) record. Verifies non-scalar value-type support
// through the entire chain (FOR_EACH, transform, DetView slots, JoinTask,
// chain merge, cascade, EXTRACT_REDUCER_RESULT).
int test_det_reduce_minmax_sum_count_struct();

// Edge case: empty for_each (DIMS<1>(0) with may_be_empty). Result should
// be the reducer identity. Verifies that the executor properly handles a
// zero-fanout spawn site in the deterministic_reduce chain.
int test_det_reduce_empty_for_each();

// Edge case: filter rejects half of the for_each children before they reach
// DETERMINISTIC_REDUCE. Surviving children's values sum correctly; rejected
// children must claim their DetView slots so pending drains and the join
// still fires.
int test_det_reduce_filter_before_reduce();

// carry → for_each → transform → deterministic_reduce → readd → verify.
// Mirrors the existing carry+reduce test but with deterministic_reduce.
// Verifies the carry_ptr propagation survives the det_reduce + JoinTask +
// EXTRACT_REDUCER_RESULT path.
int test_det_reduce_carry_readd_around();

// Subflow that produces a single value-per-invocation feeding an outer
// deterministic_reduce. Each subflow body does an inner reduce internally.
int test_det_reduce_subflow_value_producer();

// for_each child runs a while_loop that accumulates a few iterations and
// produces a value; deterministic_reduce sums across children. Verifies
// while_loop in the middle of a det_reduce pipeline.
int test_det_reduce_while_loop_middle();

// Body calls ctx.subtask 24 times — forces SubtreeChain to allocate 3
// chunks (since CAPACITY=8). Verifies chunk overflow path.
int test_det_reduce_recurse_many_subtask_calls();

// Filter rejecting a recurse body that *did* spawn subtasks. The body's
// direct contribution is dropped (identity), but the subtree fold still
// flows through. Exercises the chain-merge cleanup in the filter-reject
// path.
int test_det_reduce_filter_after_recurse_with_subtasks();

// Cross-group filter regression: for_each.transform.filter.recurse.det_reduce.
// Filter sits in a DIFFERENT fused group than det_reduce — recurse breaks
// the group, so filter ends up in the group right after the for_each, and
// det_reduce ends up in a later group. The FILTER cleanup must dispatch
// JoinTask with ContinuationIndex = det_reduce's group + 1, NOT
// TaskIndex + 1 (which would be the recurse group). Catches the
// cross-group analogue of the bug fixed in det_aggregate.
int test_det_reduce_filter_before_recurse_cross_group();

// Inner det_reduce inside a subflow + outer det_reduce. Stacks two
// independent deterministic_reduce operations; verifies metadata isolation.
int test_det_reduce_nested_det_reduce_in_subflow();

// ─── Stability tests ─────────────────────────────────────────────────────
// Each runs the same pipeline N=16 times and asserts the result is
// bitwise-identical across all runs. For float pipelines this is a strong
// determinism check — non-associative float addition would diverge if any
// combination order shifted from one run to the next.

// Float values across a 10x10x10 nested for_each (1000 leaves).
int test_det_reduce_stability_float_nested_for_each();
// for_each(16) → subflow(value-producer with floats) → det_reduce.
int test_det_reduce_stability_float_subflow();
// for_each(N) → transform → filter(keep half) → det_reduce.
int test_det_reduce_stability_float_filter();
// (carry_readd, for_each_then_recurse, struct, and affine stability
// variants are omitted — their pipeline shapes pushed this TU past
// nvlink's 48 KiB static-shared limit. Main wrapper TU covers correctness
// for those paths.)

// ─── Performance benchmarks ───────────────────────────────────────────────
// Print average wall-clock ms for N runs of `.deterministic_reduce(...)`
// vs `.reduce(...)` on the same pipeline. Informational — always returns
// TEST_SUCCESS — but the PERF: line is captured in test logs for tracking.

// 1M-element flat for_each sum: det_reduce vs reduce.
int test_det_reduce_perf_for_each_1m();
// D=18 binary tree (262144 leaves): det_reduce vs reduce.
int test_det_reduce_perf_tree_d18();

#endif // DETERMINISTIC_REDUCE_WRAPPER_H
