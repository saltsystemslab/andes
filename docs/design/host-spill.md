# Host spill for frontiers (design)

Status: proposal, 2026-11-24. Nothing here is implemented. It builds on the
frontier overflow rework on `feat/saturate-no-reduce` (`c57271f`, `18a96b2`, and
the uncommitted "reserve + pause / grow / resume" change in that worktree).

Goal: a `.frontier()` whose levels are bigger than GPU memory, and possibly
bigger than host RAM, runs to completion. No entry is lost and every entry runs
exactly once. When nothing spills, the frontier costs what it costs today.

The work has two parts:

1. **Host Gallatin made production-ready.** Executor task objects (recurse
   tasks, continuations) can overflow into a pinned host pool when the device
   pool is full.
2. **A host holding pool for frontiers.** When the frontier cannot grow on the
   device, the controller moves part of the next-round buffer to pinned host
   memory (and, as a last tier, to disk) and feeds it back later.

---

## 1. Where things run today

Everything in a frontier runs on the device. `launch_frontier` is `__device__`
(CDP). Round kernels tail-launch either the next round (the in-kernel fast
relaunch) or the 1-thread `frontier_controller`. On the host,
`launch_tasks()` is `launch_tasks_async()` (one `executor_main_kernel`) and then
`wait()` (`cudaDeviceSynchronize`), `task_executor.cuh:1990-2050`. No host
thread is running while a frontier runs.

This drives the design:

- The **host-RAM tier needs no host thread.** Pinned, mapped memory can be read
  and written by device kernels. The controller tail-launches copy kernels
  between the device buffers and host chunks, and a device-side
  `cudaMemcpyAsync` into mapped memory also works (measured below). The host
  CPU does nothing.
- The **disk tier needs a host thread**, because device code cannot do file
  I/O. (`cudaHostRegister` of a file mapping fails; see §3.) It is the only
  part that needs host cooperation.
- **No host-tier code goes into `frontier_kernel`.** The executor-task overflow
  attempt went from 62 to 166 registers once Gallatin entered the kernel's call
  graph. All eviction and refill logic lives in `frontier_controller` (one
  thread; it already calls `andes::global_malloc` in `ensure_growth`) and in
  separate copy kernels templated only on `ArgPackType`. The work kernel gets
  at most one extra load in its last-block fast-relaunch test.

---

## 2. Part 1: audit of host-side Gallatin

Files: `include/andes/utils/global_allocator.cuh` (GA below), Gallatin
`f65a085` (`gallatin/include/gallatin/allocators/{gallatin,memory_table}.cuh`),
`gpu_error/include/gpu_error/gpu_singleton.cuh`.

### 2.1 What exists

| Piece | Where | What it does |
|---|---|---|
| `init_global_allocator_host(bytes, seed, print)` | GA:647-653 | `Gallatin::generate_on_device_host`, writes `global_host_gallatin_singleton` |
| `global_malloc_host` / `global_free_host` | GA:661-691 | host instance; poison and track aware |
| `init_global_allocator_combined(dev, host, …)` | GA:698-711 | boots both, registry, tracker sized dev+host |
| `global_malloc_fused` | GA:742-747 | device first; on `nullptr` tries the host pool |
| `global_free_fused` | GA:749-755 | `owns_allocation(ptr)` on the device instance picks the pool |
| `print_global_stats_combined` | GA:757-762 | prints both |
| Gallatin host boot | gallatin.cuh:420-680, memory_table.cuh:367-386 | `cudaSetDeviceFlags(cudaDeviceMapHost)`, `cudaHostAlloc(…, cudaHostAllocMapped)`, **host `memset` of the whole pool**, `cudaHostGetDevicePointer`. Only the user bytes are on the host. Blocks, queues, counters and vEB trees stay in device memory (16 B per 64 KiB block, about 0.03% of the pool). |
| `owns_allocation` | memory_table.cuh:937-943 | one subtract and compare against `memory` / `num_segments` |
| Users of `global_malloc_fused` | task_path.cuh:978, 1013 (RecurseTask), 1607, 1653 (FlowTask continuations) | the only callers |

### 2.2 Gaps (most severe first)

1. **The host singleton is the device singleton (blocker).** GA:275-276 (and
   GA:51-52 for buddy) define both as
   `gpu_error::gpu_singleton<global_allocator_type*>`. That is one type, so
   there is one `static T s` (gpu_singleton.cuh:33-36). Measured on d4067
   (`alias_test`): after `init_global_allocator` and then
   `init_global_allocator_host`, the device singleton holds the host instance.
   `global_malloc_fused(1 KiB)` returned a pointer with
   `cudaPointerAttributes.type == host`, and the "device" instance claimed it.
   Consequences:
   - `init_global_allocator_combined` (GA:703-706) silently makes every
     `global_malloc` go to pinned host memory. The device pool leaks.
   - `free_global_allocator_combined` (GA:720-725) calls `free_on_device` on
     the same instance twice.
   - `global_malloc_fused`'s fallback retries the same pool, so the
     "host overflow" has never worked.
   - `print_global_stats_combined` prints the same instance twice.

   Fix: give each pool its own singleton type, e.g.
   `gpu_singleton<tagged<global_allocator_type*, host_pool_tag>>`, or one
   struct `{dev, host}` in a single singleton.
2. **Task free paths ignore the host pool.** Fused-allocated tasks are freed
   with `andes::global_free`: task_executor.cuh:211 (`clean_tasks_kernel`),
   flow.cuh:3958, finalized_flow.cuh:984. Today this "works" only because of
   gap 1. Once gap 1 is fixed, freeing a host task into the device Gallatin
   corrupts it. Fix: route inside `_andes_raw_free` (GA:360, `__noinline__`)
   using `owns_allocation`, behind a `__device__ bool andes_host_pool_live`.
   `owns_allocation` costs nothing measurable (1.3e12 checks/s), so every
   `global_free` becomes safe, including user frees of fused memory.
3. **No owner for the host pool.** Nothing calls `init_global_allocator_host`
   except the combined helper, and nothing calls that. `scoped_runtime`
   (scoped_runtime.cuh:98-114) and `basic_runtime` / `runtime_config`
   (runtime.cuh:45-118) have no host-pool option, and teardown
   (`free_global_allocator`, GA:558-573) never frees a host pool.
   `init_global_allocator_host` has no idempotency guard (compare GA:309), no
   capacity check, and does not initialize the tracker or the registry.
4. **Host boot is slow and blocks.** Gallatin pins with `cudaHostAlloc` and
   then `memset`s the whole pool on one host thread (memory_table.cuh:381-383).
   Measured: a 16 GiB host instance took **9.96 s** (1.7 GB/s). A 100 GiB pool
   would add about a minute to start-up. The `memset` is not needed by the
   allocator: its metadata is on the device, so user bytes need no zeroing.
5. **Failure handling.**
   - A failed `cudaHostAlloc` is only printed by `GPUErrorCheck`. The next line
     `memset`s `nullptr` and segfaults.
   - When both pools are exhausted, `global_malloc_fused` returns `nullptr` and
     `andes_assert` traps (task_path.cuh:979, 1609). That is acceptable, but
     the message does not say that the host pool is full too.
6. **Wrong arguments to Gallatin.** GA:334, 651, 703 and 705 call
   `generate_on_device(bytes, print_info)` against the 3-argument signature
   `(bytes, seed, print_info = true)` (gallatin.cuh:683-699). So the seed is
   `print_info` and printing is always on ("Booted Gallatin…" is printed even
   with `print_info = false`). This is cosmetic, but the comment "upstream
   dropped the seed" is stale.
7. **Buddy backend.** GA:111-114: under `ANDES_USE_BUDDY_ALLOCATOR`, the "host"
   pool is a second device pool.
8. **Debug modes.**
   - `ANDES_POISON` on host memory works, but every red-zone fill and check is
     uncoalesced PCIe traffic.
   - `ANDES_TRACK_ALLOCS` sizes its table from the device pool only when the
     host pool is booted separately (GA:338 vs 709).
   - Both are correct. They are just slow on host allocations.
9. **No tests.** No correctness test touches `*_host`, `*_fused` or `*_combined`
   (grep of `correctness_tests/`).
10. **Host-resident tasks are correct but slow.**
    - The device can address them: UVA, `cudaHostGetDevicePointer` returns the
      host pointer. `GpuTaskBase` (task_base.cuh:212-245) has no atomics on
      task objects, and queues hold pointers in device memory.
    - Every executor access to a host task is an uncoalesced PCIe transaction.
      Measured per-thread object stores into host memory: about 8 GB/s, against
      about 52 GB/s coalesced.
    - Atomics on mapped host memory are correct but 365× slower
      (`hostNativeAtomic = 0`). Anything that becomes an atomic target, such as
      reducer metadata or TaskPath counters, must stay on the device.
      `global_malloc_fused` is right to be used only for task objects.
    - So host tasks are an overflow path, not a fast path. That is fine for
      their purpose.
11. **Upstream nit.** memory_table.cuh:447-470 `free_on_device` leaks `queues`,
    `active_counts` and the queue counters (device memory, small).

Thread safety: device-side host-pool malloc and free use the same lock-free
device metadata as the device pool, and the measured rates are equal (table
below). Host-side init and teardown are single-threaded like the device pool's.

### 2.3 Part 1 deliverable (no frontier dependency)

- Separate singleton storage (gap 1). Free routing in `_andes_raw_free`
  (gap 2).
- `runtime_config::host_memory(bytes)` and
  `scoped_runtime(dev_bytes, host_bytes)`: boot, idempotency, capacity check
  against `MemAvailable` and the cgroup limit, registry and tracker sizing, and
  teardown in the destructor.
- A host boot without the user-memory `memset` (an upstream Gallatin patch, or
  an andes-side `generate_on_device_host_nozero`). Pin with `malloc` + `cudaHostRegister` (6.4 GB/s, against 0.3-3.5 GB/s for
  `cudaHostAlloc`), optionally on a background host thread during executor
  build (§3).
- `print_global_stats_combined` and an `ANDES_STATS` line: host-pool bytes in
  use and peak, plus the number of fused fallbacks (one counter, incremented
  only on the fallback branch).
- Tests: boot and teardown, repeated in one process; fused fallback with a
  512 MiB device pool (every allocation succeeds and frees route correctly);
  a recursion with a tiny device pool where tasks overflow to host (exact
  result); `ANDES_POISON` and `ANDES_TRACK_ALLOCS` builds of the same tests.

---

## 3. Measurements (d4067)

All runs on d4067: RTX PRO 6000 Blackwell Server, 188 SMs, 95 GiB, PCIe Gen5
x16 (idles at Gen1), driver 580.105.08 open module, CUDA 12.8. The node has
1007 GiB RAM, about 738 GiB available, 3.5 TB local NVMe on `/tmp` (xfs, 652 GB
free). Probe sources are in `/Users/hunter/work/projects/andes_hostspill_probe/`
(`probe.cu`, `probe2.cu`, `alias_test.cu`). Built with direct nvcc
(`-O3 -arch=sm_120 -rdc`) against Gallatin `f65a085`. Jobs 12101608 and
12101658. Another user job and one of ours (`sat59ab`) shared the node, so
numbers are indicative.

**Gallatin malloc/free from device threads (4M threads, one allocation each)**

| request | dev malloc/s | host malloc/s | dev free/s | host free/s | write own allocation: dev | host |
|---|---|---|---|---|---|---|
| 16 B | 1.18e10 | 9.7e9 | 5.1e10 | 4.9e10 | 1191 GB/s | 52 GB/s |
| 64 B | 2.8e9 | 2.6e9 | 4.9e10 | 4.7e10 | 1346 | 8.0 |
| 256 B | 1.6e9 | 1.5e9 | 4.8e10 | 4.9e10 | 431 | 8.0 |
| 1 KiB | 6.3e8 | 7.1e8 | 4.9e10 | 4.3e10 | 221 | 8.0 |
| 4 KiB | 1.8e8 | 2.0e8 | 4.4e10 | 2.9e10 | 211 | 8.0 |

The host pool allocates as fast as the device pool, because its metadata is on
the device. What differs is touching the bytes: when each thread writes its own
object, it reaches only about 8 GB/s over PCIe.

**Fused fallback, gaps, boot**

| measurement | result |
|---|---|
| fused malloc, 2M × 1 KiB, device pool 512 MiB, host 8 GiB | 10.2 ms (2.1e8/s); 1,966,080 on host; 0 failures |
| failed device malloc (pool full) | 3.9e8 failures/s (failing is cheap) |
| fused free (`owns_allocation` routing) | 2.2e10/s |
| `owns_allocation` | 1.3e12 checks/s (free) |
| Gallatin boot, 16 GiB device | 0.04 s |
| Gallatin boot, 16 GiB host | 9.96 s (pin + `memset`) |
| `cudaSetDeviceFlags(MapHost)` on a live context | succeeds |

**Bandwidth (4 GiB buffers)**

| path | GB/s |
|---|---|
| kernel coalesced 16 B write to mapped pinned host | 52.8 |
| kernel coalesced read from mapped pinned host | 51.5 |
| kernel copy device to mapped host / mapped host to device | 52.8 / 51.5 |
| `cudaMemcpyAsync` D2H pinned, chunk 1 MiB / 16 MiB / ≥256 MiB | 53.9 / 57.2 / 57.3 |
| `cudaMemcpyAsync` H2D pinned, chunk 1 MiB / 16 MiB / ≥256 MiB | 51.9 / 56.2 / 56.5 |
| bidirectional D2H + H2D, two streams | 102 aggregate |
| pageable 1 GiB D2H / H2D | 14.7 / 9.3 |
| device-side (CDP) `cudaMemcpyAsync`, device to mapped host / mapped host to device | 51.3 / 51.2 (works) |
| kernel copy device to device | 726 |

**Pinned capacity and pin cost** (`cudaHostAlloc(Mapped)` in 16 GiB steps, then first-touch `memset`)

| held | `cudaHostAlloc` 16 GiB | `memset` 16 GiB |
|---|---|---|
| 16 GiB | 7.4 s (2.3 GB/s) | 4.4 s |
| 32-128 GiB | 10-20 s per step (0.9-1.7 GB/s) | 4-11 s |
| 144 GiB | 66.6 s (0.3 GB/s) | 3.8 s |

144 GiB held with no failure (cgroup `--mem=170G`, `ulimit -l` unlimited).
Pinning is slow: 0.3-2.3 GB/s, likely while the kernel reclaims the 624 GiB
page cache. So a large host tier must be pinned **once, ahead of time or in the
background**, never on the critical path.

**Disk tier feasibility**

| measurement | result |
|---|---|
| `cudaHostRegister` of a `MAP_SHARED` file mapping (2 GiB) | **`invalid argument`**: not possible |
| `pwrite` + `fsync` 2 GiB from a pinned staging buffer, local NVMe `/tmp` | 1.22 GB/s |
| `pread` 2 GiB, `/tmp` | 2.98 GB/s (may be partly page cache) |
| `pwrite` + `fsync` / `pread`, `/projects` (VAST NFS, 100% full) | 0.81 / 0.90 GB/s |

**Access patterns, atomics, HMM** (probe2, 2 GiB)

| measurement | result |
|---|---|
| attributes | `pageableMemoryAccess = 1`, `usesHostPageTables = 0`, `hostNativeAtomic = 0`, `concurrentManaged = 1` |
| entry-per-thread stores into pinned host, entry of 32 / 64 / 128 / 256 B | 8.0 GB/s for every size (uncoalesced; coalesced is 52.8) |
| the same into device memory, 64 / 256 B | 1550 / 312 GB/s |
| 3.1M `atomicAdd`s, device vs mapped host | 0.05 ms vs 18.6 ms (correct, **365× slower**) |
| HMM `malloc` memory: first touch, then write / read | 2.3 GB/s, then 1443 / 1463 GB/s (**pages migrate to VRAM**, so it is not a host tier) |
| HMM `MAP_SHARED` file on `/tmp`: first touch, then write / read | 1.83 GB/s, then 52.8 / 51.5 GB/s (stays in host page cache) |
| `msync` of the dirty 2 GiB file mapping | 0.63 GB/s |
| `cudaHostAlloc` 16 GiB, then `memset` (second run) | 4.96 s (3.5 GB/s), then 9.6 GB/s |
| `aligned_alloc` + `cudaHostRegister(Mapped)` 16 GiB, untouched | **2.70 s (6.4 GB/s)**, the fastest way to pin |

Takeaways:

- Every device-to-host move must be a **coalesced bulk copy**. Per-thread entry
  stores reach only about 8 GB/s.
- Host-resident objects must not be atomic targets.
- Pin with `malloc` + `cudaHostRegister`, in slabs, off the critical path.
- HMM gives a working no-thread disk tier through a file mapping. Faults cost
  about 1.8 GB/s, which is close to NVMe speed anyway.

---

## 4. Design: the frontier host holding pool

### 4.1 Tiers and ownership

```
 device next buffer (segments)  --evict-->  host chunk queues  --write-->  disk chunk files
        ^                                     |  (pinned, mapped)            (host writer thread)
        +--------------- refill (H2D) --------+  <------- read-ahead --------+
```

- **Host chunks.** Fixed-size chunks (`ANDES_SPILL_CHUNK_BYTES`, default
  64 MiB, about 1.2 ms of PCIe) live in a pinned, mapped **chunk arena**. The
  arena is not Gallatin:
  - The frontier only ever moves whole chunks, and one controller thread does
    it.
  - Gallatin's host boot `memset`s the pool; the arena only needs pinning.
  - The arena can be extended by the host thread in 1 GiB slabs while the run
    goes on, without re-booting an allocator (`malloc` + `cudaHostRegister`: 6.4 GB/s measured).

  A chunk's header (entry count, level, next pointer, tier) is in device memory
  and its payload is on the host. A free-chunk stack in device memory, popped
  and pushed with atomics, is shared by every frontier in the run.
- **Level queues.** Each frontier's control block gets `hostq[2]`, two FIFO
  lists of chunks indexed by level parity: `hostq[r & 1]` holds evicted entries
  of the level being run (`r`), and `hostq[(r + 1) & 1]` holds entries of the
  level being produced (`r + 1`). Each queue keeps a 64-bit entry count.
  Ordered mode never needs a third level (§4.4).
- **Ownership invariant.** At any moment an entry lives in exactly one place:
  1. the unstarted range of the current buffer,
  2. the stored prefix of the next buffer,
  3. the spill list,
  4. a host chunk in `hostq[*]`, or
  5. a disk chunk.

  Only the controller moves entries between places. It runs while no
  `frontier_kernel` of this frontier runs, because the round is paused or
  finished. A move is copy, then commit:
  1. the controller tail-launches the copy kernel;
  2. in the same step it updates the source and destination counts;
  3. every later reader is a later tail launch, and tail launches from one grid
     run in order (the current spill-append path already relies on this).

  A host chunk that was copied back is freed at the **next** controller step,
  after its copy kernel has certainly finished.

### 4.2 Detection: when the frontier is at its limit

Detection is in the controller, driven by what the work kernel already does.
The work kernel does not change.

1. **Hard limit: device memory is exhausted.**
   - Today `ensure_growth`'s `global_malloc(cap)` fails, segment carving fails,
     `limit[b]` drops, stores go to `spill_store`, the pause bit is set and the
     controller runs `append_spill`.
   - The final "cannot grow, trap" in `append_spill` becomes **evict to host**.
     This is exactly the "grow, or if device memory is exhausted, evict" step.
2. **Soft limit: a per-frontier device budget (recommended default).**
   - Waiting for Gallatin to fail starves everything else that allocates: the
     executor's continuation tasks, Madison's `TraceNode`s, user
     `global_malloc`.
   - So `ensure_growth` refuses to carve past
     `control->dev_budget_bytes`, the total of the primary buffers plus pools.
   - The default budget is a fraction (proposed 50%) of the Gallatin pool,
     taken at `launch_frontier`. It can be set per frontier or in the runtime
     config.
   - A refused growth looks exactly like a failed one to the kernel (the limit
     drops and the round pauses), so the kernel path is shared.
3. **A Gallatin low-water mark is not used.** Gallatin has no cheap free-bytes
   query on the device (`print_info` walks the trees). The budget covers the
   same need.

Small grids (≤ `ANDES_FRONTIER_PAUSE_MIN_BLOCKS` blocks) do not pause. Their
whole overflow goes to the spill list on the CUDA device heap (256 MiB), and
the controller evicts it from there. That heap is reserved when the executor
is built, so device exhaustion does not affect it. The spill list's own limit
stays: in-flight entries × fan-out. Phase 4 (§7) removes it.

### 4.3 What to evict, and how much

The controller acts at a pause, or at the end of a round whose
`append_spill` cannot fit.

- The next buffer `nb` holds `stored` entries in `[0, stored)`.
- The spill list holds `n_spill` entries.
- The current round still has `rem = n_cur - resume_at` unstarted entries.

Policy:

- **Keep** `keep = min(stored, backed(nb) * ANDES_SPILL_KEEP_FRAC)` on the
  device, with `KEEP_FRAC = 1/2` by default. The rest of the round has room to
  write its children before the next pause.
- **Evict** the tail `[keep, stored)` and the whole spill list into chunks of
  `hostq[(r + 1) & 1]`:
  - The tail is contiguous in index space, so it is one copy kernel through
    `control->at()`, coalesced over segment boundaries.
  - The spill list goes straight to host and never into the buffer, so it
    needs no device growth.
  - Then `counts[nb] = keep`, and the controller resumes the same round from
    `resume_at` exactly as pause/grow/resume does today.
- **Amortized cost.** Each eviction moves at least half the buffer, so pauses
  are rare. At 57 GB/s a 2 GiB eviction takes about 37 ms, against a 10-20 µs
  controller hop.
- **Why the tail of the next buffer?**
  - It is the region that needs growth, so evicting it frees exactly the
    memory the round is short of.
  - It is contiguous, so one bulk copy suffices.
  - Its entries belong to the next level, so ordered mode runs them later
    anyway.
  - Evicting the unstarted part of the current round frees nothing new (it is
    already backed), and would force ordered mode to keep a third level.
- **The in-flight reserve.** With the rework's reserve, the blocks that were
  running when the round paused finish into the reserve area of `nb`. That
  area is part of `[0, stored)`, so eviction covers it with no special case.

### 4.4 Refill and ordering

**Ordered mode (default): BFS levels exact.**

- Round `r` is one or more passes, all with `ctx.round() == r`:
  - Pass 0 runs the device-resident entries.
  - When a pass ends and `hostq[r & 1]` is not empty, the controller refills
    the current buffer (just consumed, so free, backed up to
    `backed(active)`) from host chunks and launches another pass of the same
    round.
  - The next buffer keeps accumulating level `r + 1` across passes and keeps
    evicting into `hostq[(r + 1) & 1]`.
- Round `r` ends when the device buffer **and** `hostq[r & 1]` are both empty.
  Then the buffers swap and the queue parity flips. If the new current buffer
  is short, it is topped up from `hostq` before the first pass.
- **Refill amount.** Up to `backed(active)` entries, but no more than
  `dev_budget - footprint(nb) - headroom`. The refill amount only affects
  speed: an over-refill just pauses and evicts again.
- **Context values.**
  - `frontier_width()` reports the whole level, device plus host, clamped to
    `2^32 - 1`, so `saturated()` and the `.saturate` fold react to the real
    width (§4.6).
  - `get_task_id()` is the index within the pass. It is unique within a pass,
    not across the level. Today's spill-append already relocates next-round
    entries, so this is no weaker than now (but see Q4).

**Relaxed mode (opt-in, `.unordered()`): any order.**

- There is one queue, `hostq[0]`, used as a **LIFO** stack.
- At every controller step, if the next buffer is below a low watermark, the
  controller appends the newest chunks to it. Rounds mix levels, and
  `ctx.round()` means the execution round, not depth.
- LIFO refill tends to finish the newest subtrees first, so host and disk
  occupancy stays near `depth × width` instead of the full BFS width. For
  "larger than host RAM" this matters more than PCIe speed.
- It fits reachability searches that do not need level order. Madison's state
  count and invariant checks are order-independent; only shortest
  counterexamples need BFS.

**Termination.** The frontier drains (parent-reducer decrement, cleanup) only
when the next buffer, the spill list, both `hostq`, the disk queue and the
in-flight disk I/O are all empty. `next_n == 0` alone is no longer enough.

### 4.5 How this composes with pause / grow / resume

Controller step, after the rework, with the new parts in **bold**:

1. **Paused** (ticket pause bit set, resume point inside the round):
   - `append_spill(nb, more = rem)`. This grows `nb` to hold `stored + n_spill`
     plus headroom.
   - **If growth is refused (budget) or fails (Gallatin): `evict_to_host(nb,
     keep)`. This copies `[keep, stored)` and the spill list into
     `hostq[next]` and sets `counts[nb] = keep`.**
   - Resume the same round from `resume_at`, unchanged.
2. **Round's device part finished:**
   - Append the spill as today; if it does not fit, **evict as in step 1**.
   - **If `hostq[cur]` is not empty: refill `active` from it, then launch a
     pass of the same round (same `round_info`; `resume_base = 0`,
     `cur_n = refilled`). Do not swap.**
   - Otherwise swap as today. **The queue parity flips, and if the new round's
     device part is below the refill watermark, top it up from `hostq[cur]`.**
3. **Drained:** only when everything in §4.4 is empty.
4. **Fast relaunch** (in the work kernel's last block) also requires
   `control->host_entries == 0`. That is one load in one thread per round, and
   zero per entry. Otherwise the round goes through the controller.

In short, grow is still tried first. Eviction is the fallback when grow cannot
happen, and refill is a new kind of controller decision. The ticket, reserve,
resume and spill-list logic is used as is. Eviction only needs the pause to
leave a well-defined resume point, which the rework already guarantees.

**If the rework keeps the spill list only as a last resort** (pausing every
round instead), nothing changes here: whatever is past `keep` gets evicted.
The one requirement is that the controller sees an exact `stored` prefix with
no holes. Reserved-but-unwritten slots past the limit must stay impossible, as
in the current `append_spill`.

### 4.6 Semantics of the other features

| Feature | Behaviour with host spill |
|---|---|
| Exactly once | The ownership invariant in §4.1. Entries move bitwise: copy, then count commit, with no retain or release. Copies run before any reader, by tail-launch order. Chunks are freed one controller step later. |
| `owned_span` entries | A move carries the reference. On stop, host chunks are released by a release-only kernel that reads the mapped chunk directly (zero-copy). Disk chunks with spans are read back first, so `pack_spans` plus the disk tier is allowed but slow on stop. |
| Stop scopes | The controller checks stop at every step. On stop it calls `note_skipped(stop, sum of hostq + disk counts)`, frees all chunks (after the span release above) and deletes the disk files. The current round still finishes or skips as today. |
| `yield()` | Writes into the next buffer like a spawn, so it is evictable like any entry. |
| Coroutine entries (`pack_is_coro`) | The frame is inside the entry and is already relocated bitwise by today's spill-append copy, so it can be evicted. |
| `spawn(DIMS<M>)` | Each child is a separate entry. Children of one spawn can be split across the keep/evict boundary, or across chunks, and run in different passes. A child's `get_task_id()` already changes when it is spilled today (see Q4). |
| Continuations after the frontier | Unchanged: each non-killed entry submits its continuation as it runs. Continuation tasks come from `global_malloc_fused`, so with Part 1 they overflow to host Gallatin when the frontier has taken the device pool. The frontier's own drain waits for the host tiers (§4.4). |
| `.saturate` fold | Works better with spill: `frontier_width()` includes host entries, so saturated rounds fold children in-thread and fewer entries reach the next buffer or host. The fold stack is per thread and never spills. |
| Growable buffers | Pools stay until drain, as today. Growth beyond the budget is refused, which turns into eviction. Optional later: give back pools when a level shrinks below 1/4 of the budget. |
| Multiple concurrent frontiers | They share the chunk arena, via an atomic free stack. Each frontier has its own queues and budget. |

### 4.7 Disk tier

- **Mechanism.** `cudaHostRegister` of a file mapping is impossible
  (measured `invalid argument`), and pinned pages could not be paged out
  anyway. So the disk tier is a **host service thread**:
  - It is started by `basic_runtime` when `spill_directory()` is set, polls a
    pinned mailbox ring with backoff (sleeping 50 µs when idle), and is joined
    in the destructor.
  - The device controller posts `WRITE(chunk, file offset)` and
    `READ(file offset, into free chunk)`.
  - The host thread does `pwrite` / `pread` (`O_DIRECT` is possible: chunks
    are pinned and aligned) and sets a completion word.
- **Eviction to disk.** When arena occupancy passes a high watermark
  (default 75%), the controller sends chunks to disk:
  - ordered mode: chunks of `hostq[next]`, which are consumed last;
  - relaxed mode: the oldest chunks, the bottom of the LIFO.

  A chunk returns to the free stack once its write completes.
- **Read-ahead.** When fewer than N chunks of `hostq[cur]` remain on the host,
  the controller issues READs for the next disk chunks, so disk I/O overlaps
  device passes.
- **Waiting on the disk.** Device code cannot block on the host. If a pass
  needs a chunk that is not ready yet, the controller tail-launches a 1-thread
  `spill_wait` kernel. It spins with `__nanosleep` for up to about 100 µs, then
  tail-launches itself again, and re-enters the controller when the chunk is
  ready. The other flows in the executor keep running.
- **HMM alternative (measured to work on d4067).** With
  `pageableMemoryAccess = 1` (open module 580), the device can write a
  `MAP_SHARED` file mapping directly, with no registration:
  - The first touch faults at about 1.8 GB/s. After that, access runs at
    PCIe speed (52.8 GB/s), and the kernel writes the pages back (0.63 GB/s
    `msync`).
  - That gives a disk tier with no service thread: the "disk arena" is a big
    file mapping, the copy kernels write it like a host chunk, and the page
    cache plus writeback act as the RAM-to-disk pager.
  - Caveats:
    - It needs HMM (open kernel module, x86 Linux 6.1+ or a backport);
      proprietary-module nodes do not have it.
    - Fault throughput is per-page and driver-dependent.
    - Dirty page-cache pages count against the job's cgroup.
    - Anonymous `malloc` memory is **migrated to VRAM** on access (measured),
      so only file-backed mappings act as a host tier.
  - Decision Q7: the service thread is portable. HMM is simpler where it
    exists.
- **Throughput.** Local NVMe does about 1.2 GB/s write and up to 3 GB/s read,
  roughly 45× below PCIe. The disk tier gives capacity, not speed. Relaxed
  LIFO mode is the main defence against needing it.

### 4.8 API, configuration, statistics

```cpp
andes::runtime rt(andes::runtime_config{}
    .memory(80ull << 30)                 // device budget (unchanged)
    .host_memory(256ull << 30)           // NEW: pinned host budget (0 = no host tier, default)
    .host_object_memory(8ull << 30)      //   of which: host Gallatin for task / object overflow (Part 1)
    .spill_directory("/tmp/andes_spill", 2ull << 40));   // NEW: disk tier (optional)

flow(rt).frontier(F{}, Cap{})
        .spill_budget(16ull << 30)       // optional per-frontier device budget (default: 50% of pool)
        .unordered()                     // optional: relaxed LIFO refill (default: ordered levels)
        .close();
```

- **Automatic once a host tier exists.** Every frontier spills when it would
  otherwise trap. With no host tier, behaviour is today's (pause / grow /
  resume, and trap if growth is impossible). `.no_spill()` keeps today's
  behaviour even when a host tier exists.
- **Why the host tier is opt-in at the runtime level.** Pinning hundreds of
  GiB takes minutes (§3) and takes memory from other processes. A
  zero-configuration default could pin, say, 25% of `MemAvailable` in the
  background (Q1).
- **Macros:** `ANDES_SPILL_CHUNK_BYTES` (64 MiB), `ANDES_SPILL_KEEP_FRAC`
  (1/2), `ANDES_SPILL_DISK_HIGH_WATER` (75%).
- **Statistics:**
  - Host counters, read like `frontier_resumes()`:
    `andes::frontier_spill_stats()` returns entries and bytes evicted, entries
    and bytes refilled, peak host bytes, disk bytes written and read, eviction
    count, refill passes, and seconds stalled on disk.
  - Under `ANDES_STATS`, one summary line per run.
  - Counters are updated in the controller only, never in `frontier_kernel`.

### 4.9 Performance model

**No spill.** `frontier_kernel` is unchanged: no new code on the entry path, so
the same registers (check with cuobjdump against the base). The last-block fast
relaunch gets one more load (`host_entries`). The controller gets a few
branches on fields it already loads. Eviction and refill are out-of-line
functions, and their copy kernels are separate templates on `ArgPackType`. The
expected cost is within noise; the benchmark-before-push A/B (§5) confirms it.

**Spilling.** Let `S` be the entry size and `f` the fraction of each level that
goes through host:

- Each spilled entry crosses PCIe twice: 52.8 GB/s out (kernel copy into mapped
  memory, or 57 GB/s with a memcpy) and about 51-56 GB/s back.
- In v1 the copies are serial with compute (tail launches), so the cost is
  about `2·S / 54 GB/s` per spilled entry:

| `S` | ns per spilled entry (out + in) | spilled entries/s if PCIe-bound |
|---|---|---|
| 16 B | 0.6 | 1.7e9 |
| 64 B | 2.4 | 4.2e8 |
| 256 B | 9.5 | 1.05e8 |

- Slowdown ≈ `1 + f · P · 2S / 54 GB/s`, where `P` is the device frontier rate
  in entries/s.
  - Example: `P = 5e8/s`, `S = 64 B`, `f = 0.5` gives about 1.6×.
- With overlap (phase 2): eviction runs on a fire-and-forget launch while the
  round continues, using the bidirectional 102 GB/s. This hides up to about
  half of the cost.
- Disk adds `S / 1.2 GB/s` per entry written: about 53 ns for 64 B, which
  dominates. Hence LIFO in relaxed mode, plus read-ahead.
- Fixed costs: a controller hop per eviction or refill (about 10-20 µs), and
  64 MiB chunks (about 1.2 ms each), so per-chunk overhead stays below 2%.
- Pinning costs 0.3-3.5 GB/s with `cudaHostAlloc` and 6.4 GB/s with
  `malloc` + `cudaHostRegister`. It is paid once at runtime construction, in
  1 GiB slabs on a background host thread, and the arena grows as slabs become
  ready.
- In-kernel emergency spill to host (phase 4) is per-thread entry stores, so it
  runs at about 8 GB/s. That is acceptable for a path that only takes the
  in-flight overflow of small grids.

---

## 5. Validation plan

**Correctness tests (new suite `frontier_spill_tests`).** Each test runs with a
tiny `spill_budget`, so it works with an 8 GiB device pool.

1. **Wide.** Level widths up to 50M against a 1M-entry budget.
   - Each entry carries a unique id and its depth.
   - A device bitmap with `atomicOr` traps on any duplicate. The final popcount
     must equal the expected total.
   - Ordered mode asserts `ctx.round() == depth` for every entry.
2. **Deep.** 10k levels of width 1 to 1k: nothing spills. Assert that the
   eviction counter is 0.
3. **Unbalanced.** The overflow suite's unbalanced tree against a host DFS
   reference, with the budget set below the peak width.
4. **Stop.** Stop at the K-th entry. Check executed + skipped == total, no
   duplicates, and every `owned_span` refcount back to 0.
5. **Continuation.** Per-entry continuations sum to the expected total, with
   the device pool small enough that continuation tasks overflow to host
   Gallatin (covers Part 1).
6. **Yield and coroutine entries** under spill.
7. **`.saturate` fold** under spill: same counts.
8. **Relaxed mode:** counts only. Also check that the host peak stays below the
   ordered-mode peak on a tree workload.
9. **Disk tier** with `host_memory` of a few chunks: exact counts. Check that
   the files are deleted at drain and on stop.
10. **Multiple frontiers in one run** sharing the arena.

**Performance gates (d4067).**

- `cuobjdump` registers of every `frontier_kernel` instantiation in the
  benchmarks: identical to base.
- A/B of the frontier, wave and recurse benchmarks (sssp, fibonacci, n_queens,
  karatsuba frontier, prime_sieve), per the benchmark-before-push rule.
- Spill throughput: a 64 B-entry synthetic with `f` swept from 0 to 1; compare
  against the §4.9 model.

**Madison.** `madison --frontier` (codegen.cc:4733-4760; entries are
`ExploreTask{State, TraceNode*}`):

1. Run MESI (`models/mesi_n2x.m`) with `MAD_FRONTIER_CAP` and `spill_budget`
   forced small. The states found must match the unspilled run exactly, and
   ordered mode must give the same per-level counts.
2. Then a model whose levels exceed device memory: `mesi_n24`, or the largest
   MESI or MOESI variant whose visited set still fits.
3. Caveat: the **visited hash table** (`g_visited`, codegen.cc:2122-2280) is
   device-resident and usually bigger than any one level. Frontier spill alone
   makes Madison out-of-core only if the visited set fits (Q6).

---

## 6. Open questions and decisions for the user

1. **Default host tier.** Opt-in only (`host_memory(0)` default, as proposed),
   or auto-pin a fraction of `MemAvailable` in the background? Pinning runs at
   1-2 GB/s and takes memory from other jobs on shared nodes.
2. **Default ordering.** Ordered (exact BFS levels) as default, with
   `.unordered()` opt-in, as proposed? Or relaxed by default for frontiers
   that never read `ctx.round()`? That cannot be detected at compile time.
3. **Default device budget per frontier** (50% of the Gallatin pool?), or
   spill only on actual Gallatin failure?
4. **`spawn(DIMS<M>)` identity.** Children told apart by slot index lose
   adjacency when spilled. This is already true for today's spill-append.
   Should DIMS children get an explicit `child_index()` stored in the entry?
   Or should the controller keep each DIMS group together at the keep/evict
   boundary? (It cannot see group boundaries today.)
5. **Arena vs host Gallatin for frontier chunks.** The proposal is a separate
   pinned chunk arena: no `memset` at boot, growable by the host thread, and
   whole-chunk moves only. The alternative is 16 MiB segments from host
   Gallatin, with one host allocator to configure but a slow boot and a fixed
   size.
6. **Madison's visited set** must also leave device memory for truly
   out-of-core model checking: a host-resident second-level table, or a
   delayed-duplicate-detection design where spilled levels are deduplicated
   against a sorted host or disk visited file. Is that in scope?
7. **Disk tier mechanism.** A host service thread (proposed) versus the HMM
   file mapping. HMM works on d4067: 1.8 GB/s first touch, then 52.8 GB/s; it
   needs open-module drivers.
8. **The u32 entry index.** One device pass stays below 2^32 entries. Host
   queue counts are 64-bit, so a level can exceed 2^32 overall, but
   `frontier_width()` clamps. Is that acceptable, or should `frontier_width()`
   become 64-bit?

---

## 7. Phased implementation plan

| Phase | Content | Depends on |
|---|---|---|
| **0: Part 1, host Gallatin** | Separate singletons; free routing in `_andes_raw_free`; `runtime_config::host_memory` / `scoped_runtime` host pool with checks, teardown and stats; host boot without `memset`; fix the seed / `print_info` arguments; tests (fused fallback, host-task overflow, poison, track) | Nothing. Can land now on main. Touches only `global_allocator.cuh`, `runtime.cuh`, `scoped_runtime.cuh` and three free sites. |
| **1: Ordered host tier** | Chunk arena (pinned at runtime init) and free stack; `hostq[2]`, `evict_to_host` in `append_spill`'s failure branch and on budget refusal; refill passes; termination; stop and span release; fast-relaunch guard; `frontier_spill_stats`; tests 1-7 and 10; register and A/B gates | The overflow rework (reserve + pause / grow / resume) landed, with an exact `stored` prefix and resume point; Phase 0 for continuation overflow |
| **2: Relaxed mode and overlap** | `.unordered()` LIFO refill; asynchronous eviction (fire-and-forget copy, completion flag checked at the next controller step); Madison codegen flag (`--frontier-spill`, budget macro) and the MESI validation | Phase 1 |
| **3: Disk tier** | Host service thread and mailbox; watermarks; read-ahead; `spill_wait` kernel; test 9; optional HMM experiment | Phase 1 (2 recommended) |
| **4: Small-grid spill to host** | `spill_chunk()` (already `__noinline__`) takes chunks from the pinned arena by atomic bump once the device heap is exhausted. No allocator call, so registers stay the same. Removes the in-flight × fan-out limit for small grids. | Phase 1 |
