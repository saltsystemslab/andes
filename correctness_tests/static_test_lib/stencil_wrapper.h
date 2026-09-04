#pragma once
// Anti-diagonal wavefront traversal (for_each_antidiagonal) test entry points.
#ifdef __cplusplus
extern "C" {
#endif

// Pascal DP on a square grid: cell = N + W, boundary = 1. Returns 1 if the full
// grid matches C(i+j, i) (validates cross-diagonal reads + per-diagonal barrier).
int test_stencil_pascal_square();

// Same recurrence on a non-square grid (validates the diagonal->(i,j) mapping).
int test_stencil_pascal_rect();

#ifdef __cplusplus
}
#endif
