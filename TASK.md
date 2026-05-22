# Large-Task Devirtualization via CDP2 Recursive Dispatcher

## Feature Summary

For queues whose `threads_per_task >= ANDES_LARGE_TASK_THRESHOLD` (128 M), the old
`executor_main_kernel` could only handle them through the existing `ANDES_ONE_TASK_KERNEL`
path (n_tasks == 1 only) or would pack all tasks into one massive `process_tasks_kernel`
launch that grows proportionally to `n_tasks * threads_per_task` — both wrong for
n_tasks > 1.  This feature routes every large queue through a CDP2 recursive dispatcher
that serialises batches of task-kernel launches via `cudaStreamTailLaunch`, keeping the
CUDA hardware launch queue bounded regardless of how many large tasks exist.

---

## Done

### Core implementation (`include/andes/core/task_executor.cuh`)

- **`ANDES_LARGE_TASK_THRESHOLD`** (`128 * 1024 * 1024`, overridable): compile-time
  threshold above which a queue uses the new dispatcher.
- **`ANDES_LARGE_TASK_DISPATCH_BATCH`** (`16`, overridable): max task-kernel launches
  per single dispatcher invocation before it tail-launches itself for the next batch.
- **`process_tasks_kernel_single`**: virtual-dispatch kernel for one task at an explicit
  `task_id` offset.  Uses a grid-stride loop + smem allocator reset (matching
  `process_single_task_kernel`) so the caller can cap the grid at `max_blocks()` and
  still cover all logical threads.  The task pointer is read once outside the loop.
- **`dispatch_large_tasks_kernel`**: single-thread CDP2 kernel.  Iterates over
  `min(ANDES_LARGE_TASK_DISPATCH_BATCH, remaining)` tasks per invocation:
  - devirt path (`run_direct != nullptr`, `ANDES_ONE_TASK_KERNEL=1`): mirrors the
    existing `ANDES_ONE_TASK_KERNEL` logic, including the `fast_reduce` branch.
  - fallback path: caps at `max_blocks()` and calls `process_tasks_kernel_single`.
  - null-guards task pointer before dispatch (asserts eagerly regardless of
    `ANDES_ONE_TASK_KERNEL`).
  - tail-launches itself for the remaining tasks, so pending hardware-queue depth stays
    at most `ANDES_LARGE_TASK_DISPATCH_BATCH + 1` at any point.
- **New branch in `executor_main_kernel`** (between the existing `ANDES_ONE_TASK_KERNEL`
  block and the regular `process_tasks_kernel` block):
  - fires when `n_tasks_in_round > 0 && threads_per_task >= ANDES_LARGE_TASK_THRESHOLD`
    AND the first branch did not fire (i.e. n_tasks > 1, or ANDES_ONE_TASK_KERNEL=0).
  - launches `dispatch_large_tasks_kernel` as `FireAndForget`.

### Correctness test

- **`correctness_tests/static_test_lib/task_executor_wrapper_4.cu`**: double fan-out test.
  - `FanOutTask` (256 threads): each thread allocates and submits one `LargeChildTask`.
  - `LargeChildTask` (128 M threads, virtual dispatch only, `run_direct` unset): each
    thread does `atomicAdd(result, 1ULL)`.
  - After execution, checks `result == 256 * 128M = 34,359,738,368`.
  - Exercises: 256 tasks in queue_id=27 dispatched via `dispatch_large_tasks_kernel` in
    16 batches of 16 via tail-launched recursion.
- **`correctness_tests/static_test_lib/task_executor_wrapper.h`**: declaration added.
- **`correctness_tests/task_executor_tests.cpp`**: `DoubleFanoutLargeDispatch` test case.
- **`correctness_tests/CMakeLists.txt`**: `task_executor_wrapper_4.cu` added to the
  `task_executor_tests` target.

---

## Done in follow-up pass on this branch

### Verified on H200 (DoubleFanoutLargeDispatch + 37 other TaskExecutorTest cases pass)

- `correctness_tests/task_executor_tests` builds and runs cleanly under a Debug
  build configured with `-DGPU_ARCHS=90 -DGTEST_GPU_ARCHS=90`; the new test passes
  with `result == expected == 34,359,738,368`.

### Test coverage for the other two dispatcher paths

- **`DoubleFanoutLargeDispatchDevirt`** (`run_direct != nullptr`, `fast_reduce == false`)
  — adds `LargeChildTaskDevirt` which sets `run_direct` to a static trampoline,
  routing the dispatcher through `process_single_task_kernel`.
- **`DoubleFanoutLargeDispatchFastReduce`** (`run_direct != nullptr`,
  `fast_reduce == true`) — adds `LargeChildTaskFastReduce` which overrides
  `launch_custom_kernel` to CDP2-launch a work kernel directly, exercising the
  `task->fast_reduce` branch.
- The fan-out harness was refactored into a `FanOutTaskT<ChildT>` template so the
  same shape exercises all three paths.

### Semantic fix: block_size grouping in `process_tasks_kernel_single`

- The kernel now mirrors `process_single_task_kernel`'s
  `(tasks_per_block, local_task, block_rank)` decomposition. For `block_size > 1`
  all `bs` threads of one logical task are co-located in a single CUDA block,
  preserving `__syncthreads()` and shared-memory semantics. Was a pure grid-stride
  layout that broke intra-task sync for `bs > 1`.

### Pre-existing adjacent issue fixed

- The `ANDES_ONE_TASK_KERNEL=1` + `n_tasks==1` + large queue + `run_direct==nullptr`
  fallback in `executor_main_kernel` no longer launches uncapped
  `process_tasks_kernel` (which would burn ~500K blocks on a 128M-thread task).
  It now routes to `process_tasks_kernel_single` with the grid capped at
  `max_blocks()`, matching the dispatcher's devirt fallback.

---

## Remaining TODO

### Lower priority

1. **No test for `ANDES_ONE_TASK_KERNEL=0` compile path.**  With that define set to 0
   the dispatcher always falls back to `process_tasks_kernel_single`.  A build-and-run
   with `ANDES_ONE_TASK_KERNEL=0` should be added to CI.

### Performance / tuning

2. **`ANDES_LARGE_TASK_DISPATCH_BATCH=16` has not been benchmarked.**  The value was
   chosen conservatively to keep the hardware launch queue well below its limit.  Profile
   the dispatcher overhead vs. concurrency tradeoff on the target GPU and tune if needed.

3. **No performance regression test.**  The new branch adds a runtime comparison
   (`>= ANDES_LARGE_TASK_THRESHOLD`) for every queue in every round.  Verify this is
   negligible relative to task execution time in workloads that never hit the threshold.
