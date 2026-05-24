#ifndef DETERMINISTIC_AGGREGATE_WRAPPER_H
#define DETERMINISTIC_AGGREGATE_WRAPPER_H

#include <cstdint>

constexpr int TEST_SUCCESS = 0;
constexpr int TEST_FAILURE = 1;

// Phase 1 surface: for_each(N) -> transform -> deterministic_aggregate(F).
// Each test returns TEST_SUCCESS / TEST_FAILURE; rich diagnostics print to
// stderr inside the wrapper so a failing assertion is easy to triage from
// the GTest log.

// Sanity: for_each(N).transform(passthrough).deterministic_aggregate(*2).
// The output vector should contain [0, 2, 4, ..., 2*(N-1)] in slot order.
int test_det_agg_for_each_doubled();

// Float bitwise stability: run a flow producing a mixed-magnitude float per
// leaf 16 times; assert the resulting vector's element bytes are identical
// across every run. Any non-determinism in slot ordering would surface here.
int test_det_agg_float_bitwise_stable();

// Phase 2: leaf returns a LocalVector<int>* with 3 elements each.
// for_each(N).deterministic_aggregate(lambda emits [k, k*10, k*100]).
// Output: 3N elements; element 3*k + j == (k * 10^j) i.e. leaf-then-per-leaf order.
int test_det_agg_constant_count_per_leaf();

// Phase 2: leaf k pushes k elements (0..k-1). Total = N*(N-1)/2. Verify
// that the output packs them in order: vec = [0; 0,1; 0,1,2; 0,1,2,3; ...].
int test_det_agg_variable_count_per_leaf();

// Phase 2: some leaves emit zero elements, others emit many. Verify the
// output simply skips the empty leaves (no holes).
int test_det_agg_some_empty_leaves();

// Phase 2: bitwise stability across runs for a variable-count float pipeline.
int test_det_agg_variable_float_bitwise_stable();

// Phase 3b: for_each(N).recurse(single-subtask body).deterministic_aggregate(F).
// Each tree node contributes its `depth` value. Per tree of depth D, the
// concatenated contribution in slot order is [D, D-1, ..., 0]. Output vector
// should be the N-fold concat of that per-tree pattern.
int test_det_agg_recurse_single_depth();

// Phase 3b: for_each(N).recurse(two-subtask body).deterministic_aggregate(F).
// Binary-tree recurse where each internal node spawns two ctx.subtask calls.
// Each node contributes its `depth`. Exercises the AggregateSubtreeChain
// machinery (two chunks per body).
int test_det_agg_recurse_binary_depth();

// Phase 3c: for_each(N).for_each(M).deterministic_aggregate(F).
// Each inner leaf returns its inner tid. Per outer child the cascade
// concatenates inner [0, 1, ..., M-1]; N-fold concat gives the expected
// length-N*M output. Outer body slots are unused (FOR_EACH-spawning
// threads have no body value) and pre-claimed at the spawn site.
int test_det_agg_nested_for_each();

// Phase 3d: for_each(N).subflow(inner producing K).deterministic_aggregate(F).
// Each outer child runs an inner subflow that produces a constant value;
// the outer aggregate collects them in slot order — N copies of K.
int test_det_agg_subflow();

// Phase 3d: for_each(N).transform(tid+1).while_loop(decrement-to-zero)
//          .deterministic_aggregate(F). Each child counts down to 0;
// the aggregate gets N copies of 0.
int test_det_agg_while_loop();

// Large-scale recurse chain — for_each(N=1024).transform(D=1).recurse
// (single-subtask).det_aggregate. Per-tree concat: [1, 0]; root view holds
// 2048 stride-2 slots. Exercises the parallel AggregateFinalizeTask path
// at the root.
int test_det_agg_large_scale_recurse();

// ─── Performance benchmarks (separate TU). Print PERF: lines to stderr. ───
int test_det_agg_perf_for_each_1m();   ///< 1M-element Phase 1 stride-1 fast path
int test_det_agg_perf_for_each_24m();  ///< 24M-element Phase 1: raw Andes per-task throughput at scale
int test_det_agg_perf_for_each_24m_nondet(); ///< 24M-element via non-det .aggregate(...): baseline comparison
int test_det_agg_perf_for_each_24m_nested(); ///< Same 24M total via NESTED for_each (per-parent batched spawn) - non-det
int test_det_agg_perf_for_each_24m_det_nested(); ///< Same 24M total NESTED but routed through deterministic_aggregate
int test_det_agg_perf_for_each_24m_vec();        ///< 24M-element Phase 2 (LocalVector<int>* return), constant K per leaf
int test_det_agg_perf_billion();                 ///< 1024×1024×1024 = ~1.07B-element Phase 3 feasibility test
int test_det_agg_perf_flat_billion();            ///< 1.07B-element FLAT for_each → Phase 1 stride-1 at scale
int test_det_agg_perf_tree_d8();       ///< 8 × depth-8 binary recurse trees (Phase 3 cascade)
int test_det_agg_perf_large_root();    ///< 13K-element root concat (Phase 3 parallel finalize)

// Bisection variants of LargeRoot covering the (N, D) space that previously
// stressed the cascade race. Now exercises the deferred-flatten finalize at
// various scales; only N and D vary.
int test_det_agg_perf_bisect_smallN_deepD();      ///< N=128 D=12 total=1664
int test_det_agg_perf_bisect_largeN_shallowD();   ///< N=1024 D=4 total=5120
int test_det_agg_perf_bisect_largeN_midD();       ///< N=1024 D=8 total=9216
int test_det_agg_perf_bisect_largeN_d2();         ///< N=1024 D=2 total=3072
int test_det_agg_perf_bisect_largeN_d10();        ///< N=1024 D=10 total=11264
int test_det_agg_perf_bisect_largeN_d11();        ///< N=1024 D=11 total=12288
int test_det_agg_perf_bisect_n512_d12();          ///< N=512 D=12 total=6656
int test_det_agg_perf_bisect_repeat_largeroot();  ///< LargeRoot × 5 runs (determinism check)

#endif // DETERMINISTIC_AGGREGATE_WRAPPER_H
