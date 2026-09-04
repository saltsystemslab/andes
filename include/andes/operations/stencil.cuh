// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file stencil.cuh
 * @brief Anti-diagonal wavefront traversal of a 2D grid: for_each_antidiagonal.
 *
 * Tiled DP and stencil kernels (Smith-Waterman, x-drop, wavefront alignment)
 * hand-roll the same anti-diagonal traversal: sweep diagonals d = 0 .. R+C-2,
 * processing every cell (i, j) with i+j == d in parallel, with a barrier between
 * diagonals so a cell can read its already-computed N/W/NW neighbors. This gives
 * that traversal as one call: for every cell in wavefront order it invokes
 * body(ctx, i, j); cells on the same diagonal run concurrently, diagonals run in
 * order, and the whole sweep is device-resident under one launch_tasks().
 *
 *   // score is a device R*C buffer; body fills score[i*C+j] from neighbors.
 *   andes::for_each_antidiagonal(exec, R, C,
 *       [] __device__ (auto& ctx, int i, int j) {
 *           score[i*C+j] = (i==0||j==0) ? 0
 *               : max3(score[(i-1)*C+j]-gap, score[i*C+j-1]-gap,
 *                      score[(i-1)*C+j-1] + sub(a[i],b[j]));
 *       });
 *
 * Lowering (no new executor machinery): a while_loop over the diagonal index d,
 * whose body is for_each(cells of diagonal d) -> body -> close (the per-diagonal
 * barrier) -> increment d. body's writes are __threadfence()d so the next
 * diagonal sees them. Include explicitly (or via <andes/andes.cuh>). Size the
 * executor for the widest diagonal (min(R, C) cells).
 */

#ifndef ANDES_OPERATIONS_STENCIL_CUH
#define ANDES_OPERATIONS_STENCIL_CUH

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>

namespace andes {

// Loop-carried state for the anti-diagonal sweep (POD threaded through the flow).
struct antidiag_state {
    int rows;
    int cols;
    int d;      // current diagonal index
};

namespace stencil_detail {

// First row index present on diagonal d of an R x C grid.
__host__ __device__ inline int diag_i_min(int d, int cols) {
    int m = d - (cols - 1);
    return m > 0 ? m : 0;
}
// Number of cells on diagonal d.
__host__ __device__ inline int diag_count(int d, int rows, int cols) {
    int i_max = d < (rows - 1) ? d : (rows - 1);
    return i_max - diag_i_min(d, cols) + 1;
}

// while_loop condition: keep going while there are diagonals left.
struct DiagCond {
    template<typename Ctx>
    __device__ bool operator()(Ctx&, antidiag_state s) const {
        return s.d < s.rows + s.cols - 1;
    }
};

// for_each: one logical task per cell of the current diagonal.
struct DiagFanout {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, antidiag_state s) const {
        return DIMS<1>((uint32_t)diag_count(s.d, s.rows, s.cols));
    }
};

// Coordinate stage right after the diagonal for_each: k = the cell index within
// the diagonal; map to (i, j), run the user's body, fence the write, carry state.
template<typename Body>
struct DiagBody {
    Body body;
    template<typename Ctx>
    __device__ CudaTuple<antidiag_state> operator()(Ctx& ctx, antidiag_state s) const {
        int k = (int)ctx.get_task_id();
        int i = diag_i_min(s.d, s.cols) + k;
        int j = s.d - i;
        body(ctx, i, j);
        __threadfence();   // make this cell's writes visible to the next diagonal
        return wrap(s);
    }
};

// Post-close (diagonal barrier passed): advance to the next diagonal.
struct IncD {
    template<typename Ctx>
    __device__ CudaTuple<antidiag_state> operator()(Ctx&, antidiag_state s) const {
        return wrap(antidiag_state{s.rows, s.cols, s.d + 1});
    }
};

}  // namespace stencil_detail

/**
 * @brief Sweep an R x C grid in anti-diagonal wavefront order, invoking
 *        body(ctx, i, j) for every cell, device-resident under one launch_tasks().
 *        Cells on a diagonal run concurrently; diagonals run in order with a
 *        barrier between them (so a cell may read its N/W/NW neighbors).
 *
 * @param exec  executor (size it for the widest diagonal, min(rows, cols) cells)
 * @param rows  grid rows
 * @param cols  grid cols
 * @param body  __device__ callable (Ctx&, int i, int j)
 */
template<typename ExecutorType, typename Body>
inline void for_each_antidiagonal(ExecutorType* exec, int rows, int cols, Body body) {
    if (rows <= 0 || cols <= 0) return;
    auto body_flow = flow(exec)
        .for_each(stencil_detail::DiagFanout{})
        .transform(stencil_detail::DiagBody<Body>{body})
        .close()
        .transform(stencil_detail::IncD{});
    flow(exec)
        .while_loop(stencil_detail::DiagCond{}, body_flow)
        .finalize()
        .submit(antidiag_state{rows, cols, 0});
    exec->launch_tasks();
}

}  // namespace andes

#endif  // ANDES_OPERATIONS_STENCIL_CUH
