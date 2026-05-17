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

#endif // DETERMINISTIC_AGGREGATE_WRAPPER_H
