# Occupancy & Shared Memory

When an Andes flow underperforms, the usual cause is that its kernels only land
a couple of blocks on each SM. The `ANDES_STATS` build turns the CUDA occupancy
API — plus a device-side probe for the one thing that API *can't* see — into an
actionable report: for every kernel that ran, it prints the **achieved** and
**possible** resident blocks/SM, flags the binding limiter, and tells you what
to change.

## The CDP shared-memory occupancy penalty

Andes launches its per-step kernels from the device (CUDA Dynamic Parallelism /
CDP2 — see [task-execution](task-execution.md)). On **Hopper (sm_90)** a
device-launched grid that reserves *any* dynamic shared memory — even shared
memory it never touches — is capped **below** full occupancy: reserving as
little as 128 B drops an 8-blocks/SM kernel to 7, and the executor's default
`smem_bytes` (4096) caps it at **6 of 8 (75%)**. Launching with **zero** dynamic
smem is the only way to reach 8/8.

This penalty is invisible to `cudaOccupancyMaxActiveBlocksPerMultiprocessor`
(which reports the *static* ceiling, 8) and it is arch-specific — **Blackwell
(sm_120) has no such penalty**, so everything below is a safe no-op there.

## `.smem<N>()` — the lever

`.smem<N>()` declares a flow's per-launch dynamic-smem size for the typed
fast-path kernels (a `transform`/`filter` chain ending in `close`). It is a
**terminal modifier** — call it after all operators, right before `.finalize()`:

```cpp
// smem-free map -> launch with 0 dynamic smem -> full occupancy on Hopper:
flow(exec)
    .for_each(SpawnN{})
    .transform(op(body).block<256>())
    .close<256>()
    .smem<0>()                 // <-- the lever
    .finalize()
    .submit(n);
```

- `N == 0` launches the typed kernel with **zero** dynamic smem. Valid only if
  no functor in the group calls `ctx.allocate()` / `ctx.smem_scratch()` /
  `ctx.smem_alloc_block()`. If one does, the allocator has capacity 0 and the
  call **traps** (`smem_allocate_failed`) — a loud failure, never silent
  corruption.
- `N > 0` sizes the launch reservation *and* the allocator capacity to exactly
  `N` — useful to raise capacity above the executor default without enlarging
  the whole executor (`.smem<8192>()`).
- Not declaring `.smem<N>()` keeps the conservative `smem_bytes` (default).
  The lever is strictly opt-in; existing flows are unchanged.
- Inside a template (dependent flow type) it needs the disambiguator, like
  `.block`/`.close`: `.template smem<0>()`.
- Only the close/transform/filter typed path honors it. `reduce` needs its tree
  smem; the generic `process_tasks_kernel` path (for_each producers, subflow,
  aggregate) uses the executor's `smem_bytes`.

### Does it actually make things faster?

Recovering occupancy only converts to wall-clock speedup when the kernel is
**latency/occupancy-bound** — dependent global loads, long-latency ops, low ILP —
where more resident warps hide latency. Measured on H200, `.smem<0>()` (6→8
blocks/SM):

| kernel body | speedup from 6→8 |
|---|---|
| latency-bound (dependent, cache-missing loads) | **~1.31×** (near the 1.33× ceiling) |
| ALU/issue-bound (already saturated at 6 blocks) | ~neutral |

So `.smem<0>()` grants the *capability* (full occupancy); realizing it is
workload-dependent. Use the report below to see whether occupancy is even your
bottleneck before reaching for it.

## Reading the occupancy report

Built with `-DANDES_STATS=ON`, `launch_tasks()` prints an occupancy table and a
per-flow-group breakdown. Example (H200):

```
  kernel                       regs  spill  smem(st+dyn) blk/SM a/p    occ  limiter/note
  process_tasks_kernel          196     0       0+4096       1/1   12.5%  registers
      ⚠ 12.5% occupancy: heavy generic dispatch kernel (196 regs -> 1 blk/SM).
        transform/filter/close chains use the lighter typed fast path; ...
  typed_run_close_blockwise       8     0       0+4096       6/8   75.0%  x1, 60% cyc
      ⚠ occupancy 6/8 blk/SM: reserved 4096 B dynamic smem but NEVER touched it
        — .smem<0>() before .finalize() recovers 2 blk/SM (verified safe here).
  ⚠ occupancy summary: 2 warning(s) across 5 kernels; worst 12.5% (process_tasks_kernel).
```

Columns and lines:

- **blk/SM a/p** — `achieved / possible`. *Achieved* is the real resident
  blocks/SM, measured on-device by a cached, median-of-3 CDP probe (the only way
  to see the penalty above). *Possible* is the register/block-size ceiling at
  zero dynamic smem — what a smem-free launch could reach.
- **occ** — achieved warps / hardware warp slots.
- **limiter** — the binding resource (registers / dynamic shared memory / warp
  slots), for the static analysis.
- **note** — launch count and, for typed kernels, that config's share of typed
  GPU-cycles (`60% cyc`) — a work proxy for *which stage costs the most*.
- **⚠ advice** — emitted per limiter, each with a concrete fix:
  - *dynamic-smem cap* — with `ANDES_STATS` the report checks (via the
    allocator's `was_used()`) whether the smem was actually touched, so the
    verdict is **definitive**: "reserved N B but NEVER touched → `.smem<0>()`
    recovers M blk/SM (verified safe)" vs "N B in use → capped, unavoidable
    without a host-launched executor."
  - *register spill* — "N B register spill to local memory — simplify the
    functor."
  - *register/low occupancy* — for the generic path, "restructure as a fusable
    transform/filter/close chain to hit the typed fast path"; for a typed
    kernel, "reduce the functor's live state or block size."
- **summary** — a one-line verdict: `✓ all N kernels healthy` or the worst
  offender + warning count.

The controller kernel (`executor_main_kernel`) is exempt from the low-occupancy
note — its low occupancy is by design.

### A note on the generic path

The report makes visible that the generic `process_tasks_kernel` runs at high
register pressure (≈196 regs → 1 block/SM → 12.5%). For a plain transform/filter
chain this means it fell off the typed fast path; restructuring to a fusable
`transform`/`filter`/`close` chain uses the lighter typed kernel. For
`for_each`/`subflow`/`aggregate` stages, running here is expected.

## See also

- [Performance Stats](stats.md) — the wider `ANDES_STATS` report.
- [Task Execution](task-execution.md) — the CDP round-based executor.
- `andes_database/TYPED_RUN_KERNEL_OPT.md` — the full mechanism/measurement log.
- `debug/smem_lever_occupancy_demo.cu` — a runnable demo (achieved blocks/SM +
  ALU-vs-latency wall-clock with and without `.smem<0>()`).
