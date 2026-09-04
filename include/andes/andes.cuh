// SPDX-License-Identifier: BSD-3-Clause
#pragma once

// Core Andes Framework
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
// pipeline(exec).stage(..).until(..) — device-resident multi-stage iteration
// (sugar over while_loop + subflow). Depends on flow + finalized_flow above.
#include <andes/core/pipeline.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/core/task.cuh>
#include <andes/core/task_base.cuh>
#include <andes/core/task_path.cuh>

// Utilities
#include <andes/utils/scoped_runtime.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/utils/tuple.cuh>
#include <andes/utils/andes_assert.cuh>
// device_buffer<T>: RAII host-managed device data plane (upload/download without
// hand-rolling cudaMalloc/cudaMemcpy/cudaFree). Pairs with flow(...).run().
#include <andes/utils/device_buffer.cuh>

// Operations
#include <andes/operations/reducer_wrapper.cuh>
// Canned reducers (sum_reducer/min_reducer/max_reducer) and make_reducer(),
// which the .reduce() error messages and README recommend by name. Included
// here so `#include <andes/andes.cuh>` alone resolves them.
#include <andes/operations/lambda_reducer.cuh>
#include <andes/utils/local_vector.cuh>
// flow<...>::load() is declared in flow.cuh but defined out-of-line here (it
// depends on finalized_flow/submission_handle, which include flow.cuh, so it
// can't be pulled in from flow.cuh itself). Include it from the umbrella so
// `#include <andes/andes.cuh>` + `.load()` resolves without a link error.
#include <andes/operations/load.cuh>
// for_each_csr_neighbor(exec, row_off, col_idx, nv, body) -- edge-parallel CSR
// neighbor iteration (nested for_each). Flow-based helper; lightweight.
#include <andes/operations/csr_neighbor.cuh>
// for_each_antidiagonal(exec, rows, cols, body) -- anti-diagonal wavefront over a
// 2D grid (Smith-Waterman / wavefront DP). Flow-based helper; lightweight.
#include <andes/operations/stencil.cuh>
