# Performance Cost Model

Andes gives you several ways to express the *same* algorithm, and they do **not**
cost the same. The difference is usually not in your functor — it's in how many
**executor rounds** and **synchronization barriers** the flow shape implies. This
page is the mental model that lets you predict, and measure, that cost up front.

> **TL;DR.** If your algorithm is *rounds of bulk-parallel work* (iterate until
> converged, level-synchronous BFS, tiled DP, any "do a parallel pass, sync,
> repeat"), reach for [`wave`](wave-frontier.md) — its barrier is a single
> device-side tail-launch. Building the same loop out of
> `while_loop + for_each + close` pays a fixed per-iteration tax of several
> executor rounds that is invisible until you measure it.

## The round model

The executor runs in **rounds**. Each round launches one
`process_tasks_kernel` for every queue that currently has work, waits for them to
drain, then starts the next round. So:

- **One round ≈ one (set of) kernel launch(es) + the host/device dispatch to get
  there.** Rounds are the unit of fixed overhead.
- A **linear chain of fused ops is cheap** — fusion collapses adjacent
  transforms/filters into a single kernel, so they cost *one* round, not one per
  op. (See [Flow System](flow-system.md) for fusion rules.)
- A **queue hop costs a round.** Any operator that is *not* fusable with its
  neighbor (`for_each`, `reduce`, `aggregate`, `close`, `subflow`, …) forces the
  work into a new queue, which the executor picks up in a later round.

You can see the exact round count for any run by building with `-DANDES_STATS=ON`
— it prints per-round task counts and timings after `launch_tasks()`. **Measure
first.** The round count, not the functor body, is what usually moves iterative
workloads.

For finer, *inside-the-functor* profiling — which NSight Compute can't give you,
since all wave/frontier/executor work is CDP tail-launched and invisible to it —
build with `-DANDES_PHASE_PROFILE=ON` and wrap regions in `ANDES_PHASE_SCOPE(id)`;
`andes::phase_profile_report()` prints the per-phase device-cycle breakdown after
`launch_tasks()`. Both flags compile to nothing when off.

## Barrier cost table

A "barrier" here is any point where downstream work must wait for all upstream
work to finish. Andes offers several, with very different costs:

| Mechanism | How it synchronizes | Approx. cost | Use when |
|---|---|---|---|
| **Fused chain** (`transform`/`filter` back to back) | none — same kernel | ~free | adjacent map/filter stages |
| **`wave`** (sync selector) | one on-device tail-launch of the next wave | ~microseconds per barrier | rounds of bulk-synchronous parallel work |
| **`reduce` / `aggregate` join** | terminal fan-in writes a future/vector | a few rounds, once | you need a single result at the end |
| **`close`** | multi-round queue drain + `try_finalize` | ~3 rounds per `close` | consolidating a fan-out back to one task |
| **`while_loop` body** | carry / readd / set_table_size / cond / close per iteration | ~8–10 bookkeeping rounds *per iteration* | genuinely data-dependent control flow that `wave` can't express |

The two rows to internalize are the last two. `close` and `while_loop` are
correct and general, but they drain through the executor's round machinery, and
that machinery has a fixed per-round dispatch cost. In a tight iterative loop
those rounds dominate.

## Worked example: the same loop, two ways

Consider a bulk-synchronous algorithm: *do a parallel pass over N items, sync,
repeat K times.*

**Shape A — `while_loop` + `for_each` + `close`:**

```cpp
flow(exec)
    .while_loop(/* cond */)
        .for_each(Pass{})        // parallel pass
        .transform(Update{})
        .close()                 // barrier before next iteration
    .end_while()
    ...
```

Every iteration pays for the `while_loop` bookkeeping (carry/readd/condition) plus
the `close` drain — on the order of ~8–10 executor rounds *per iteration*. Across
hundreds of iterations that fixed cost can exceed the actual compute.

**Shape B — `wave` (sync selector):**

```cpp
flow(exec)
    .wave(Pass{}, /* sync selector: continue while not converged */)
    ...
```

The wave re-launches itself on the device between passes with a single
tail-launch. The barrier is ~microseconds; there is no executor round per
iteration. For a rounds-of-parallel-work algorithm this is typically the
difference-maker — in one measured port (JASPER ANNS index build, H200) switching
the iteration driver from `while_loop`/`close` to a sync `wave` moved end-to-end
time from **3.14 s → 1.92 s**, with no change to the per-item functor.

> The absolute figures above are from one workload on one GPU; treat them as
> *shape guidance*, not constants. Use `ANDES_STATS` to see your own round counts.

## Choosing a barrier — decision guide

1. **Adjacent map/filter stages?** Just chain them. Fusion makes them free; don't
   insert a `close` "to be safe" — it adds rounds for nothing.
2. **Rounds of bulk-parallel work / iterate-until-converged / level-sync BFS /
   tiled DP?** Use [`wave`](wave-frontier.md) with a sync selector. This is the
   single highest-leverage performance choice in Andes for iterative code.
3. **Need one aggregate result at the end?** End the flow in `reduce` /
   `aggregate` — the join *is* your barrier; you don't also need `close`.
4. **Consolidating a fan-out back to a single task mid-flow?** `close` is the
   right tool — just know each one is ~3 rounds, so don't sprinkle them.
5. **Genuinely data-dependent control flow that can't be a wave?** `while_loop`
   is there for you; budget for its per-iteration bookkeeping rounds and keep the
   iteration count in mind.

## Other fixed costs worth knowing

- **Executor-wide shared-memory budget.** One `smem_bytes` sizes every kernel in
  the flow, so a single shared-memory-hungry stage raises the reservation (and
  can lower occupancy) for *all* stages in the same wave/round. Keep per-stage
  shared-memory use lean, or isolate the hungry stage. See
  [Occupancy & Shared Memory](occupancy.md).
- **Per-task dynamic allocation.** `ctx.allocate()` / `LocalVector` inside a hot
  fan-out shows up as deferred frees each cleanup round (visible in
  `ANDES_STATS`). For fixed-size per-task scratch, prefer a host-allocated,
  coordinate-indexed arena passed through the tuple as a POD span.
- **Team width and cooperation.** Multi-warp teams (`block<64>` and up) make
  `team.sync()` a named block barrier and lose warp `shfl`; for shuffle/sync-heavy
  cooperative kernels the efficient ceiling is a single warp (`block<32>`). See
  [Writing Functors](writing-functors.md).

## See also

- [Wave & Frontier](wave-frontier.md) — the low-overhead iteration primitives.
- [Performance Stats](stats.md) — `ANDES_STATS` round/timing counters.
- [Occupancy & Shared Memory](occupancy.md) — the shared-memory budget and its
  occupancy impact.
