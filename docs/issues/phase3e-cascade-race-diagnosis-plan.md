# Phase 3e cascade race — diagnostic plan

**Status:** Open. Spawn path gated in
`include/andes/core/det_aggregate_join.cuh` via
`AGG_INLINE_CONCAT_THRESHOLD = ~uint64_t{0}`.

**Predecessor doc:** `gallatin-segment-recycle-trap.md` (now obsolete —
the gallatin trap was fixed in `origin/inlined_commands`; this doc is
about a separate, downstream race).

---

## The problem in one sentence

When the cascade's root-view concat is *spawned* (parallel
`AggregateConcatTask`) rather than inlined, at high concurrency × deep
cascade (`N≥1024 × D≥10`), some FOR_EACH-child body slots are
intermittently observed by the cascade reader as `count==0` even though
the producer thread wrote `{buf, 1}` and `__threadfence()`'d before its
`atomicSub` on `view->pending`.

The deficit pattern is *always* an exact multiple of the body value at
depth D — strongly suggesting "exactly this many trees never had their
body slot read", not "values got corrupted at random places."

---

## Why we don't think it's gallatin

- Upstream `gallatin@origin/inlined_commands` ships a test for this
  concurrent-alloc pattern and it passes.
- Sanitizer is clean — no OOB, no use-after-free.
- Inline cascade with no spawn is 100% reliable at every scale.
- The failure is logical (wrong count read), not memory-safety.

---

## Why we don't think it's a "simple" memory-ordering miss

We tried (in order):
- Consumer-side `__threadfence()` at every read site after every atomic.
- `__threadfence_system` (host+device scope) at the CDP boundary.
- `volatile uint64_t*` casts for the slot.count reads.
- `atomicAdd(ptr, 0)` "atomic-read" pattern for slot.count.
- `atomicExch` for the producer's slot.count store.

The first set of fixes moved the failure threshold UP (D=10/11 began
passing) but didn't close it for D=12. Subsequent attempts (atomic
reads, atomic stores) **regressed** the threshold, suggesting they're
not addressing the actual mechanism — they're just nudging the timing
window.

If this were a textbook acq-rel-fence bug, paired `__threadfence`s on
producer and consumer would have closed it.

---

## Diagnostic plan — ordered cheap → expensive

Each step is designed to **rule one hypothesis in or out**. Run them in
order; bail early if one resolves the race.

### Step 0 — sanity: does det_reduce_recurse work at this exact scale?

**Hypothesis:** the issue is specific to det_aggregate's slot/cascade
structure, not to Andes's executor at this scale.

**Action:**
Add a det_reduce variant of `LargeRoot` (same N=1024 × D=12 recurse
chain, same outer FOR_EACH) and run it. If det_reduce returns the
correct sum every time at this scale, the executor itself is fine.
If det_reduce ALSO glitches, we're chasing an Andes executor bug, not
a det_aggregate-specific bug.

**Files:** add a test to
`correctness_tests/static_test_lib/det_reduce_perf_wrapper.cu` mirroring
`bisect_check<1024, 12>` but with `.deterministic_reduce(sum_reducer<int>())`.

### Step 1 — collapse to a single executor queue

**Hypothesis:** Andes's executor uses up to 24 queues per
`generate_on_device`. Each queue is processed by its own
`process_tasks_kernel` launch. Multiple kernel launches may land in
different streams (CDP `fire-and-forget`), and inter-stream memory
ordering is **not** what stream-ordered execution within one stream
gives you.

**Action:**
```cpp
TestExecutor::generate_on_device(/*n_queues=*/1, /*tasks_per_queue=*/1<<20,
                                  /*blocks_in_pool=*/8192, /*slots_per_block=*/512);
```
Run `BisectRepeatLargeRoot` × 5. If every run returns 79872, we've
isolated the issue to cross-stream ordering. The fix then is to either
(a) collapse to one queue when det_aggregate is in the chain, (b) add
`__threadfence_system` on the producer side (not just consumer), or (c)
use a queue-local barrier between rounds.

### Step 2 — sentinel-init slots, spin-wait the cascade reader

**Hypothesis:** the slot WRITE is happening, just lagged. By the time
the cascade reader looks, the producer hasn't propagated `count=1` yet.
A spin-wait would let the lagged write become visible.

**Action:**
- `DetAggregateView::allocate()` initialises slot counts to
  `UINT64_MAX` (sentinel for "writer hasn't committed yet") instead of
  `0`.
- Cascade reader (in `aggregate_cascade_finalize` total-count loop, and
  in `AggregateConcatTask::run`'s offset/copy loops) treats `count ==
  UINT64_MAX` as "spin", with a bounded retry budget.
- If a slot is observed as `0` (real empty leaf) it stays `0` —
  unambiguous from the sentinel.

If `BisectRepeatLargeRoot` × 5 starts passing reliably, the bug is
pure memory ordering — writes are happening, fences just aren't
syncing the consumer to them. The proper fix then is probably to
restructure so each leaf signals readiness via a *separate* atomic
flag the reader can spin on (the count-as-flag pattern, but with a
sentinel default).

### Step 3 — direct visibility test: print writer vs reader for one specific slot

**Hypothesis:** narrow down whether the writer is even RUNNING for the
missing slots, or whether the writer ran but its write is lost.

**Action:**
Add (under an `#ifdef ANDES_DIAG_RACE`) two device-side printf paths:

1. Leaf handler, after `view->slots()[body_slot] = LeafContrib{buf, 1}; __threadfence(); atomicSub(...);`:
   ```cpp
   printf("WRITER tree=%llu  slot=%llu  buf=%p  count=1\n",
          ctx.get_task_id(), body_slot, buf);
   ```

2. Cascade reader (`aggregate_cascade_finalize` total loop), before
   adding to total:
   ```cpp
   if (slots[i].count == 0) {
     printf("READER  slot=%llu  saw count=0  data=%p\n",
            i, (void*)slots[i].data);
   }
   ```

Run the failing case once. If we see "WRITER tree=k slot=2k" for tree
k but no corresponding correctly-counted read at slot 2k, the write
happened but isn't visible. If we never see the WRITER line for tree
k, the leaf handler never ran for that tid.

This is the single highest-leverage diagnostic — it directly
disambiguates "missing write" from "lost visibility."

### Step 4 — disable bulk_init at root

**Hypothesis:** the bulk_init for the result CV interacts badly with
the spawned task's writes.

**Action:**
In `AggregateConcatTask::run`'s root case, replace
`vec->bulk_init(contrib.data, contrib.count)` with the original
per-element `vec->push_back` loop. If `BisectRepeatLargeRoot` starts
passing reliably, the bulk_init has a subtle bug at scale. Unlikely
but cheap to test.

### Step 5 — instrument with NSight Systems / cuda-gdb

**Hypothesis:** the race is a hardware/driver-level memory model
glitch we can't fix from source code.

**Action:**
- Capture a NSight Systems profile of one failing LargeRoot run.
- Look at the timeline of FOR_EACH-children leaves vs cascade reader
  spawn vs AggregateConcatTask launch. If there are unexpected gaps,
  overlaps, or stream collisions, we have a scheduling issue.
- Try `cuda-gdb` to set a breakpoint on the cascade reader and inspect
  the slot array directly when it sees `count==0`. Confirm the
  underlying global memory value.

This is the most expensive step and the last we should reach.

---

## Acceptance criterion (unchanged from predecessor doc)

Re-enable the spawn path (`AGG_INLINE_CONCAT_THRESHOLD = 1024u`) and run:

```
cd build_release && cmake --build . --parallel $(nproc) --target all_tests
./correctness_tests/deterministic_aggregate_tests
./correctness_tests/deterministic_aggregate_perf_tests
compute-sanitizer --tool memcheck ./correctness_tests/deterministic_aggregate_tests
compute-sanitizer --tool memcheck ./correctness_tests/deterministic_aggregate_perf_tests
```

`BisectRepeatLargeRoot` (5 back-to-back LargeRoot runs, asserts every
run returns 79872) is the strongest signal — the race only triggers at
the highest scale, and the determinism check makes a transient failure
impossible to miss.

When this lands, Phase 1's `det_agg_for_each_1m` benchmark should jump
from 2.76 Melem/s toward det_reduce's 121 Melem/s — the parallel CV
build at the root is the dominant unlocked perf win.

---

## Possible "redesign" exits (if Steps 1–5 dead-end)

If we can't close the race with the existing cascade structure:

### Option A — deferred-flatten

Tracked as Perf 2 in this branch. Cascade decrements pendings but
**doesn't concat at intermediate levels**. Root walks the entire tree
once, copying leaves into the output. Eliminates O(D) redundant copies
and incidentally removes most of the inter-thread visibility hops
between intermediate cascade levels.

### Option B — host-side root finalize

After all cascade levels drain into root's slots, signal completion to
the host. The host launches a *new* kernel that reads root's slots and
builds the output. New kernel = cross-kernel ordering = trivially
synchronized. Loses a CDP launch's worth of overhead but removes the
race.

### Option C — identity-safe slot type

Make `LeafContrib<E>` carry a per-slot "ready" flag that's atomically
set by the producer and atomically read by the consumer. Decouples the
synchronization from the count, so even if count is glitched the ready
flag tells the consumer to retry.

### Option D — single-block root concat without spawn

Keep the cascade entirely inline (no kernel boundary). Use cooperative
groups within the last-writer's block to parallelize the concat across
the 256 idle threads of that block. Caps the parallelism at 256× but
removes the cross-kernel hazard entirely.

Option D is the most surgical and probably the right next move if
fences-alone won't work.

---

## What to do RIGHT NOW (one-shot fix candidate)

If you want a fast attempt before going through Steps 0–5: try **Step
1 (single queue) plus Step 2 (sentinel-init slots)** together. Both
are low-risk, both target plausible root causes, both are cheap to
revert. If the combo closes the race, great; if not, we've ruled out
two independent hypotheses for the price of one experiment.
