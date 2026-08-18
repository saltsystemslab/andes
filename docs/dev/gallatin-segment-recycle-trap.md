# Det_aggregate Phase 3e: parallel-cascade race at high concurrency × deep cascade

**Status:** Open. Currently worked around by gating the `AggregateConcatTask`
spawn off (`AGG_INLINE_CONCAT_THRESHOLD = ~uint64_t{0}` in
`include/andes/core/det_aggregate_join.cuh`).

**Repro repo:** `/Users/hunter/work/projects/andes_extensions/det_aggregate/andes`
**Gallatin source:** `/Users/hunter/work/projects/gallatin` (branch `inlined_commands`)
**Branch:** `deterministic-aggregate`
**Cluster:** `d4067` / `SaltSystemsLab` / sm_120 / CUDA 12.8

---

## History

This was originally filed as a gallatin allocator trap
(`tree_id > num_trees` in `gallatin::free()`) at LargeRoot scale. The
trap was **fixed** in upstream `origin/inlined_commands`. We re-pulled
gallatin and re-enabled the spawn path; the build is clean and 12/12
correctness tests + 23/23 det_reduce regression tests pass under
Debug+sanitizer.

The fix exposed a **second, deeper** bug: a non-deterministic correctness
race in the cascade path at high concurrency × deep cascade. This doc
covers that race; it has nothing to do with gallatin's segment lifecycle.

---

## TL;DR

At `N=1024` outer FOR_EACH children × `D≥10` recurse cascade depth, the
parallel-cascade root concat produces a result vector with a deficit
that is an **exact multiple of the body value at the deepest level**.
The deficit pattern says "some root-view body slots are observed as
`count==0` by the cascade reader even though the producer thread wrote
`{buf, 1}` and fenced before its atomicSub on `view->pending`."

Inline-cascade alone (Phase 3a–3d, with `AggregateConcatTask` not
spawned) passes every test at every scale we've benchmarked. Only the
spawn path is gated off.

---

## Why it surfaces in det_aggregate and NOT det_reduce

`det_reduce`'s `DetView<T>` slots are **identity-safe**: allocate() sets
every slot to `reducer_type::default_value()` (0 for sum, +∞ for min,
…). If the cascade reader observes the initial identity instead of the
producer's write (due to a memory-ordering glitch), the fold just folds
in identity — no harm done. The math is closed under identity.

`det_aggregate`'s slots are `LeafContrib<E>{data, count}`. There is no
identity element for *concatenation* that hides a missed write. A stale
`{nullptr, 0}` read is interpreted as "this leaf contributed nothing",
silently dropping that contribution from the output.

Both reduction and aggregation are subject to the same glitch. Only
aggregation's math exposes it.

---

## Repro

1. Re-enable spawn. Edit `include/andes/core/det_aggregate_join.cuh`:
   `AGG_INLINE_CONCAT_THRESHOLD = 1024u`.

2. Build Release:
   ```
   cd build_release
   cmake --build . --parallel $(nproc) --target deterministic_aggregate_perf_tests
   ```

3. The bisect tests in `correctness_tests/static_test_lib/det_agg_perf_wrapper.cu`
   exercise the LargeRoot shape with shrinking N and D:

   | Test                    | N    | D  | total_elems |
   |-------------------------|------|----|-------------|
   | BisectSmallNDeepD       | 128  | 12 | 1664        |
   | BisectLargeND2          | 1024 | 2  | 3072        |
   | BisectLargeNShallowD    | 1024 | 4  | 5120        |
   | BisectN512D12           | 512  | 12 | 6656        |
   | BisectLargeNMidD        | 1024 | 8  | 9216        |
   | BisectLargeND10         | 1024 | 10 | 11264       |
   | BisectLargeND11         | 1024 | 11 | 12288       |
   | LargeRoot               | 1024 | 12 | 13312       |
   | BisectRepeatLargeRoot   | 1024 | 12 | × 5 runs    |

   All non-LargeRoot bisects pass *on some runs* and fail *on others* —
   the precise threshold drifts with scheduling. LargeRoot always
   exhibits the deficit. `BisectRepeatLargeRoot` (5 back-to-back runs)
   reliably shows the non-determinism: some runs return the correct sum
   `79872`, others return `78288 / 76556 / 79129 / 74961 / …`.

4. To reproduce in isolation:
   ```
   ./correctness_tests/deterministic_aggregate_perf_tests --gtest_filter='*BisectRepeatLargeRoot'
   ```

---

## The deficit pattern

Per-tree (depth D, single-subtask recurse) contribution:
- 1 body slot containing `{[D], 1}` (one element of value `D`).
- 1 subtree slot containing `{[D-1, D-2, …, 0], D}` (`D` elements, sum
  `D*(D-1)/2`).

Total per tree = `D + D*(D-1)/2 = D*(D+1)/2`.

For LargeRoot N=1024 D=12: expected sum = 1024 × 78 = 79872.

Observed deficits are always exact multiples of 12 — the **body value at
depth D**. Examples:
- got=78288 → missing 1584 = 132 × 12 → 132 root-view body slots
  intermittently observed as `count==0`.
- got=74961 → missing 4911 = 409 × 12 (approximately).
- got=79129 → missing 743 = ~62 × 12.

The math is exact: each missing body slot drops `D` from the sum, and
the count goes from 1 to 0.

---

## What we ruled out

| Hypothesis | Outcome |
|---|---|
| Gallatin segment recycling (the original trap) | FIXED by upstream `inlined_commands`. No more gallatin trap. |
| Consumer-side missing `__threadfence` | Added at every consumer site (cascade_finalize loop entry, chain-drain branches, AggregateConcatTask::run entry with `__threadfence_system`). Moved threshold up but didn't close it. |
| Volatile slot reads in the cascade | Cast `&slots[0].count` to `volatile uint64_t*`. No change. |
| `atomicAdd(ptr, 0)` slot reads (atomic-bypass-L1) | Made things WORSE — D=10 catastrophically fails (75% deficit). Indicates the atomicAdd was nudging timing into a worse part of the race. |
| `atomicExch` slot writes on the producer side | Did NOT help. D=11 regressed back to failing. |
| Sanitizer | Pre-fix: identified the gallatin trap. Post-fix: shows no memory errors but still wrong sums. The race is logical, not OOB. |

---

## What we know

- **Producer side** (leaf handler):
  ```cpp
  view->slots()[body_slot] = LeafContrib{buf, 1};   // struct write
  __threadfence();                                   // release fence
  atomicSub(&view->pending, dec);                    // signal
  ```

- **Consumer side** (last writer of `view->pending`, after observing
  `prev==1` from its atomicSub):
  ```cpp
  __threadfence();                                   // acquire fence (added)
  for (i = 0..n_slots) total += slots[i].count;      // reads
  ```

The fences are placed exactly as the canonical CUDA "memory_order_release
producer / memory_order_acquire consumer" pattern would suggest. Yet
the race persists at N=1024 × D≥10.

- **Inline cascade only** (with spawn disabled): passes all tests, all
  scales, sanitizer-clean. The exact same writer/reader pattern works
  when everything is on one thread.

- **Spawn path** (`AggregateConcatTask`): the spawning thread computes
  `total` correctly only intermittently. When `total` is too small, the
  task allocates a too-small `out_buf` and the result is short. When
  `total` is correct but the task itself reads slots with stale counts,
  output values are wrong.

- The race scales with **concurrency** (N) AND **cascade depth** (D)
  multiplicatively, not just one of them. N=512 × D=12 passes; N=1024 ×
  D=10 sometimes passes, sometimes doesn't. So it's not "deep cascade
  alone" or "wide fanout alone" — it's the combined contention pattern.

---

## Hypotheses worth investigating

1. **Gallatin returns overlapping allocations under heavy concurrent
   small-allocs.** If two `aggregate_chain_concat` invocations call
   `global_malloc` simultaneously and both get the same address, two
   trees' bufs alias. One tree's writes overwrite the other's; one
   tree's body slot ends up with the OTHER tree's count, possibly the
   stale `0` from initialization. Diagnostic: log allocation addresses
   and check for duplicates.

2. **Compiler hoist past `__threadfence`.** NVCC at `-O3` may be
   speculatively pre-loading slot counts into registers before the
   atomic. The fence then doesn't invalidate the cached register value.
   We tried `volatile` reads and `atomicAdd(ptr, 0)` — neither closed
   the race. Worth investigating with PTX inspection.

3. **GPU memory model glitch on Blackwell at high contention.** The 2048
   atomic-subs on the root view's `pending` counter, all racing into
   pending=0, may stress some hardware ordering guarantee.

4. **A real bug in our cascade we still haven't found.** The fact that
   inline-cascade is rock solid but spawn-cascade isn't suggests there
   may be something specific to the cross-kernel boundary or to the
   task's stride-TILE slot walk that we're missing. The deficit being
   *exactly* `N × D` per failing tree is suspicious — it looks like
   "exactly this many trees never had their body slot read", not
   "values got corrupted at random places."

---

## Acceptance criterion

Re-enable the spawn path (`AGG_INLINE_CONCAT_THRESHOLD = 1024u`) and run:

```
cd build_release && cmake --build . --parallel $(nproc) --target all_tests
./correctness_tests/deterministic_aggregate_tests
./correctness_tests/deterministic_aggregate_perf_tests   # incl. all Bisect* + BisectRepeatLargeRoot
compute-sanitizer --tool memcheck ./correctness_tests/deterministic_aggregate_tests
compute-sanitizer --tool memcheck ./correctness_tests/deterministic_aggregate_perf_tests
```

…must pass with 0 sanitizer errors. `BisectRepeatLargeRoot` (5 runs of
LargeRoot, asserts every run returns 79872) is the strongest signal —
the race only shows up at the highest scale, and the determinism check
makes a transient failure impossible to miss.

Phase 1 `det_agg_for_each_1m` should then jump from 2.76 Melem/s to
something close to det_reduce's 121 Melem/s (the goal of Phase 3e is to
parallelize the final CV build).

---

## Pointers into the code

| File | Relevant section |
|---|---|
| `include/andes/core/det_aggregate_join.cuh` | `AGG_INLINE_CONCAT_THRESHOLD` (gating), `aggregate_cascade_finalize` (inline cascade + spawn dispatch), `AggregateConcatTask::run` (parallel concat) |
| `include/andes/core/task.cuh` DET_AGGREGATE handler | Leaf-side body-slot write + chain-drain path (mirror of cascade_finalize) |
| `include/andes/core/det_aggregate_view.cuh` | `DetAggregateView<T>` / `AggregateSubtreeChain<T>` / chunk data structures |
| `correctness_tests/static_test_lib/det_agg_perf_wrapper.cu` | All bisect tests (`bisect_check<N,D>`) + LargeRoot + BisectRepeatLargeRoot |
