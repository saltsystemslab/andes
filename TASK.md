# Host queue scale-out (UNFINISHED)

Branch: `unfinished_host_overflow_queue`

Adds an opt-in host-gallatin-backed overflow queue. When the per-queue device pool fills (block index would exceed `memory_pool->size`), new task pointers spill to the overflow instead of OOB-clobbering `block_state[]`/`block_base[]`. The executor drains the overflow before draining the holder queue.

Builds on the prior `host gallatin` work (singleton counter, `global_malloc`/`global_free` host fallback, host-pool init/free wired into `AndesSystem`/`AndesParams`).

---

## Done

### Foundational (host gallatin allocator)
- `gpu_singleton<T, counter>`: added `counter` template parameter so two singletons of the same `T` get distinct device-side statics. (`gpu_error/include/gpu_error/gpu_singleton.cuh`)
- `global_malloc`/`global_free` (Gallatin path): host fallback when device returns nullptr; `global_free` dispatches via `owns_allocation`. (`include/andes/utils/global_allocator.cuh`)
- `init_global_allocator_combined`: host pool initialized first so `cudaSetDeviceFlags(cudaDeviceMapHost)` fires before the CUDA context is created.
- `global_malloc_fused` / `global_free_fused`: collapsed to delegate to `global_malloc` / `global_free` (the previous variants were redundant after the fallback was added, and the old `_fused` would crash if the host pool was unconfigured).
- `AndesSystem`: new `gallatin_host_bytes` field on `AndesParams`; constructor opt-in initializes the host pool first; destructor tears it down.

### Host overflow queue
- New `HostOverflowQueue<Task>` (`include/andes/core/host_overflow_queue.cuh`):
  - Block buffers allocated lazily via `global_malloc_host`. Independent of `andesMemPool`, persists across executor rounds.
  - `block_base[]`/`block_state[]`/counters live in device memory for fast atomics.
  - Double-buffered (active/passive) — the executor switches active before draining so re-spills landing during a drain can't race readers.
  - Lazy block allocation mirrors `InternalTaskQueue::add_task` (slot-0 thread races to allocate, others spin until READY).
- `InternalTaskQueue::add_task` (`include/andes/core/task_queue.cuh`):
  - Optional `HostOverflowQueue<Task>* overflow = nullptr` parameter.
  - Spills when `pos / slots_per_block >= memory_pool->size`. Pre-existing behavior was a silent OOB read/write of `block_state[block]` — now asserts when no overflow is configured.
- `get_n_tasks`, `reset_queue`, `count_allocated_blocks`: clamp the returned count to `memory_pool->size * slots_per_block` so the executor's dispatch / cleanup paths never iterate over phantom slots that belong to spilled tasks.
- `MultiQueue::enqueue` and `Executor::submit`: forward the overflow pointer through the call chain.
- `Executor`:
  - New `HostOverflowQueueType * host_overflow` member, `get_host_overflow_count()` helper.
  - `generate_on_device(... , host_overflow_blocks, host_overflow_slots_per_block)` allocates the queue when both are non-zero; `free_on_device` tears it down.
  - New kernels `drain_host_overflow` (reads passive, calls `submit`) and `swap_and_drain_host_overflow` (frees passive blocks, resets passive counter).
  - `executor_main_kernel`: when `live_kernel_launches == 0`, drains the host overflow **before** the holder queue. Switches active before launching drain so re-spills land safely.
- `AndesParams`: new `host_overflow_blocks` and `host_overflow_slots_per_block` fields; plumbed through `AndesSystem`.

### Test
- `correctness_tests/host_fallback_tests.cpp` + `static_test_lib/host_fallback_wrapper.{h,cu}`: depth-25 binary recursion (~67M total tasks). Device pool intentionally undersized (`blocks_in_pool=1024`) to force spill into a 256M-slot host overflow queue. Wired into `correctness_tests/CMakeLists.txt`.

---

## TODO / unfinished

### Blocking
- **Not yet compiled.** No CUDA toolchain in the dev environment. Expect first-pass fixups (likely candidates: `gpu_error::get_device_version` template deduction against `volatile Task**`; if it doesn't deduce, supply `<Task*>` explicitly inside `HostOverflowQueue::generate_on_device`). Build is the next step before any runtime validation.
- **Not yet run.** End-to-end correctness of the spill→drain→re-submit loop is unverified. The depth-25 wrapper is set up to exercise it; expected result is `(1ULL << 26) - 1 = 67,108,863`.

### Known design gaps (deliberate, but flag before merging)
- **Bulk paths not handled.** `InternalTaskQueue::add_bulk_tasks` and `add_bulk_tasks_parallel` still OOB silently if they run past `memory_pool->size`. Per scope decision they were treated as discontinued; if they're ever re-enabled, plumb the overflow pointer through them or assert in-bounds.
- **Holder queue overflow not handled.** `HolderQueue::enqueue_to_active_queue`/`enqueue_to_passive_queue` call `add_task` with the default `overflow=nullptr`. If the holder queue ever fills past `memory_pool->size`, the new assert ("Device queue exhausted but no host overflow queue is configured") fires. Same plumbing extends naturally if needed.
- **Free queue overflow not handled.** Same shape — `Executor::defer_free` writes through `free_queue` (a `HolderQueue<Task, true>`) without an overflow pointer.
- **Precondition not enforced in code.** If a user sets `host_overflow_blocks > 0` but never calls `init_global_allocator_host` (i.e. `gallatin_host_bytes == 0` on `AndesParams`), the first spill calls `global_malloc_host` against a null singleton and crashes. `AndesSystem` should check this combination at construction; `Executor::generate_on_device` could also assert `is_global_host_allocator_init()` when overflow params are non-zero. Currently only documented in the comment on `AndesParams::host_overflow_blocks`.

### Performance considerations
- **Drain only fires when device queues go quiet** (`live_kernel_launches == 0`). For wide recursive workloads, spills can accumulate over many rounds before the first drain. The drain is iterative — each pass moves what fits into device queues and leaves the rest for the next quiet point. For very deep recursion this could mean many drain↔dispatch cycles. Consider a "drain mid-round" trigger if profiling shows this hurts.
- **Single overflow queue is an atomic bottleneck.** All spills funnel through `n_tasks[active]`. Per scope decision, kept simple. If contended, sharding into per-`MultiQueue` overflow queues is a natural follow-up.
- **Re-submission re-routes by `n_threads_in_task`.** A task's queue affinity is recomputed on re-submit (same as today, since the routing is deterministic from the task). Not a correctness issue, but worth noting if any future scheduling logic depends on queue stickiness.

### Cleanup follow-ups
- `count_allocated_blocks` was clamped for safety, but I didn't trace all its callers. If unused in the active code paths, consider removing it.
- The `HostOverflowQueue::free_on_device` comment notes that block buffers are reclaimed by host-gallatin teardown rather than walked individually. That's fine for the common case but means a partial-drain shutdown leaks until pool teardown — acceptable.

---

## File map

New:
- `include/andes/core/host_overflow_queue.cuh`
- `correctness_tests/host_fallback_tests.cpp`
- `correctness_tests/static_test_lib/host_fallback_wrapper.{h,cu}`

Modified:
- `gpu_error/include/gpu_error/gpu_singleton.cuh` — counter template param
- `include/andes/utils/global_allocator.cuh` — host fallback in `global_malloc`/`global_free`; `_fused` collapsed; `init_global_allocator_combined` host-first; `is_global_host_allocator_init` exposed
- `include/andes/core/andes_system.cuh` — `gallatin_host_bytes`, `host_overflow_blocks`, `host_overflow_slots_per_block`; init order corrected
- `include/andes/core/task_queue.cuh` — overflow param on `add_task`, clamped accessors, include `host_overflow_queue.cuh`
- `include/andes/core/multi_queue.cuh` — overflow param on `enqueue`
- `include/andes/core/task_executor.cuh` — `host_overflow` member, drain kernels, drain phase, `submit`/`generate_on_device`/`free_on_device` updates
- `correctness_tests/CMakeLists.txt` — wire `host_fallback_tests`
- `correctness_tests/static_test_lib/gallatin_allocator_inst.{h,cu}` — host-allocator init/free wrappers
