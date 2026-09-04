// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file csr_neighbor.cuh
 * @brief Edge-parallel CSR neighbor iteration: for_each_csr_neighbor(...).
 *
 * 16 graph benchmarks hand-roll the same CSR-neighbor inner loop (PageRank
 * gather, MST min-edge, SSSP relax, triangle enumeration), each duplicating the
 * row-offset indexing and bounds, several with one-thread-per-vertex load
 * imbalance on hub vertices. This gives a single, correct edge-parallel neighbor
 * iterator: for every edge (u, v) it calls body(ctx, u, v) on the GPU, spreading
 * work per-edge (not per-vertex) so high-degree vertices don't serialize.
 *
 *   // row_off/col_idx are device pointers (CSR); nv = number of vertices.
 *   andes::for_each_csr_neighbor(exec, row_off, col_idx, nv,
 *       [] __device__ (auto& ctx, int u, int v) {
 *           atomicAdd(&contrib[v], rank[u] / degree[u]);   // e.g. PageRank pull
 *       });
 *
 * It lowers to a nested for_each -- vertices, then that vertex's neighbors -- so
 * the whole traversal runs under one launch_tasks() with no per-vertex
 * serialization. The vertex id u is captured at its coordinate stage (right
 * after the outer for_each) and threaded to the body; v is read from col_idx.
 *
 * Include explicitly (or via <andes/andes.cuh>). The executor must be sized for
 * the edge count (the inner for_each fans out per neighbor).
 */

#ifndef ANDES_OPERATIONS_CSR_NEIGHBOR_CUH
#define ANDES_OPERATIONS_CSR_NEIGHBOR_CUH

#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/utils/dims.cuh>
#include <andes/utils/tuple.cuh>

namespace andes {

namespace csr_detail {

// Outer for_each: one logical task per vertex.
struct VertexFanout {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, const int* row_off, const int* col_idx,
                                  int num_vertices) const {
        return DIMS<1>((uint32_t)num_vertices);
    }
};

// Coordinate stage right after the vertex for_each: u = the fan-out coordinate.
// Emit (col_idx, u, row_start, degree) for the neighbor fan-out + body.
struct CaptureVertex {
    template<typename Ctx>
    __device__ CudaTuple<const int*, int, int, int> operator()(
            Ctx& ctx, const int* row_off, const int* col_idx, int /*num_vertices*/) const {
        int u = (int)ctx.get_task_id();
        int row_start = row_off[u];
        int degree = row_off[u + 1] - row_start;
        return wrap(col_idx, u, row_start, degree);
    }
};

// Inner for_each: one logical task per neighbor of u.
struct NeighborFanout {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, const int* /*col_idx*/, int /*u*/,
                                  int /*row_start*/, int degree) const {
        return DIMS<1>((uint32_t)degree);
    }
};

// Coordinate stage right after the neighbor for_each: j = the neighbor index;
// resolve v = col_idx[row_start + j] and invoke the user's body(ctx, u, v).
template<typename Body>
struct EdgeCall {
    Body body;
    template<typename Ctx>
    __device__ CudaTuple<int> operator()(Ctx& ctx, const int* col_idx, int u,
                                         int row_start, int /*degree*/) const {
        int j = (int)ctx.get_task_id();
        int v = col_idx[row_start + j];
        body(ctx, u, v);
        return wrap(0);   // side-effecting terminal; value discarded
    }
};

}  // namespace csr_detail

/**
 * @brief For every edge (u, v) of a CSR graph, call body(ctx, u, v) on-device,
 *        edge-parallel, under a single launch_tasks().
 *
 * @param exec         executor (size it for the edge count)
 * @param row_off      device CSR row offsets (num_vertices + 1 entries)
 * @param col_idx      device CSR column indices (num_edges entries)
 * @param num_vertices number of vertices
 * @param body         __device__ callable (Ctx&, int u, int v)
 */
template<typename ExecutorType, typename Body>
inline void for_each_csr_neighbor(ExecutorType* exec, const int* row_off,
                                  const int* col_idx, int num_vertices, Body body) {
    // The neighbor fan-out is .may_be_empty(): a zero-degree vertex legitimately
    // expands to 0 neighbor tasks (common in real graphs), which would otherwise
    // trip the empty-for_each guard.
    flow(exec)
        .for_each(csr_detail::VertexFanout{})
        .transform(csr_detail::CaptureVertex{})
        .for_each(for_each_builder(csr_detail::NeighborFanout{}).may_be_empty())
        .transform(csr_detail::EdgeCall<Body>{body})
        .finalize()
        .submit(row_off, col_idx, num_vertices);
    exec->launch_tasks();
}

}  // namespace andes

#endif  // ANDES_OPERATIONS_CSR_NEIGHBOR_CUH
