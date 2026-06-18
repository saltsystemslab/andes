# Design: Work / Span Analyzer (Cilkscale-style)

Status: **design** (implementation tracked in `feat/flow-usability`).

A Cilkscale-style analyzer that, given a flow run, reports three numbers:

- **work** `T₁` — total useful task-thread effort across the whole run,
- **span** `T∞` — the critical-path length (the part that is inherently
  serial because rounds depend on each other),
- **parallelism** `T₁ / T∞` — how much speedup the schedule could exploit
  given infinite hardware.

It is built **entirely on top of the existing `ANDES_STATS` machinery**
(`include/andes/utils/andes_stats.cuh`, executor fields at
`task_executor.cuh:845-862`), behind its own compile flag so it costs nothing
in normal builds.

## Mapping the Cilk model onto Andes' round-based executor

Andes runs in **rounds**. `executor_main_kernel` (`task_executor.cuh`,
controller loop ~538-760) launches one `process_tasks_kernel` per non-empty
power-of-2 queue bucket each round, then tail-launches itself for `round+1`
(`task_executor.cuh:753`) until no queue produced work. Round `r+1`'s tasks
are the ones round `r`'s tasks enqueued — so **rounds are the dependency
chain**. Everything inside one round runs concurrently; rounds are serialized
by the tail-launch.

That gives a clean, defensible definition:

| Cilk concept | Andes definition |
|--------------|------------------|
| **span** `T∞` | number of executor rounds (the count already in `stats_rounds`, `task_executor.cuh:847`). Each round is one unavoidable serial step. |
| **work** `T₁` | `Σ_rounds Σ_queues (tasks_in_queue × threads_per_task)` — total logical thread-tasks executed. This is the area under the parallelism profile. |
| **parallelism** | `work / span` — average logical-thread width per round. |

Two refinements the analyzer also reports, because raw round-count span
understates the cost when rounds are unequal:

- **clock-weighted span** `T∞^clk = Σ_rounds max_clock_in_round` — sum of the
  longest-running round measured in device clocks. We already capture
  `stats_round_clock[slot]` (`task_executor.cuh:717`); this is the wall-time
  critical path, the more honest span when round widths vary wildly.
- **clock-weighted work** `T₁^clk = Σ_rounds (round_clock × round_width)` is
  *not* something we can measure cheaply (we don't have per-task clocks), so
  we report only the count-based work for `T₁` and use round-count and
  clock-sum as the two span variants. This is stated plainly in the report so
  nobody over-reads the parallelism number.

### Why "work = Σ tasks × threads_per_task"

The queue a task lands in encodes its logical width: queue `q` holds tasks
that each spread over `2^q` threads (`multi_queue.cuh:48-52`,
`my_queue_threads_per_task = 1ULL << queue_id` at `task_executor.cuh:552`).
A `for_each` that fans out to 1000 children puts a task in a high-`q` bucket;
a scalar transform sits in queue 0. Multiplying live tasks by
`threads_per_task` therefore weights each task by the parallel work it
actually represents — which is exactly the "work" a serial executor would
have to do. The executor already computes this product for its launch grid
(`n_threads = n_tasks_in_round * my_queue_threads_per_task`,
`task_executor.cuh:622`); the analyzer just accumulates it.

## Compile flag

`-DANDES_WORKSPAN=ON` → defines `ANDES_WORKSPAN`. Implies `ANDES_STATS`
(the analyzer reuses `stats_rounds`, `stats_round_clock`, and the
`ANDES_STATS_MAX_ROUNDS` ring buffer), so the CMake option turns both on:

```cmake
option(ANDES_WORKSPAN "Cilkscale-style work/span analyzer" OFF)
if(ANDES_WORKSPAN)
  target_compile_definitions(andes INTERFACE ANDES_WORKSPAN ANDES_STATS)
endif()
```

This mirrors how `ANDES_STATS` is wired today. Normal builds compile every
counter increment below to `((void)0)`.

## New counters

Add to `andes_stats.cuh`, gated on `ANDES_WORKSPAN`:

```cpp
#ifdef ANDES_WORKSPAN
  // executor-> fields; one atomicAdd on the controller thread per round.
  #define ANDES_WORKSPAN_ADD_WORK(val)   atomicAdd(&executor->ws_total_work, (unsigned long long)(val))
  #define ANDES_WORKSPAN_SET_ROUND_WORK(slot, val) (executor->ws_round_work[slot] = (unsigned long long)(val))
  #define ANDES_WORKSPAN_MAX_QWIDTH(slot, val) /* atomicMax of per-round widest queue width */
#else
  #define ANDES_WORKSPAN_ADD_WORK(val)             ((void)0)
  #define ANDES_WORKSPAN_SET_ROUND_WORK(slot, val) ((void)0)
  #define ANDES_WORKSPAN_MAX_QWIDTH(slot, val)     ((void)0)
#endif
```

New executor fields (next to the existing `ANDES_STATS` block at
`task_executor.cuh:845`, additionally gated on `ANDES_WORKSPAN`):

```cpp
#ifdef ANDES_WORKSPAN
    unsigned long long ws_total_work;                       // Σ tasks×threads_per_task over all rounds
    unsigned long long ws_round_work[ANDES_STATS_MAX_ROUNDS];   // per-round work (area)
    unsigned long long ws_round_width[ANDES_STATS_MAX_ROUNDS];  // per-round logical-thread width (sum across queues)
    // span = stats_rounds (already exists); clock span = Σ stats_round_clock (already exists)
#endif
```

> **Span is already free.** `stats_rounds` (`task_executor.cuh:847`) *is* the
> round-count span, and `stats_round_clock[]` (`task_executor.cuh:852`) gives
> the clock-weighted span with no new field. The analyzer adds only the
> **work** side.

## Where the increments go (round loop)

The controller already computes the per-queue thread product. There are two
increment points, both on the controller thread (no hot-path cost in the
worker kernels):

1. **Per queue, per round** — in `executor_main_kernel`, where each queue's
   launch size is computed (`task_executor.cuh:556` and `:622`). After
   `n_tasks_in_round` is known and `my_queue_threads_per_task` is in scope,
   accumulate into a thread-local running total `round_work`:

   ```cpp
   uint64_t n_tasks_in_round = executor->get_n_live_tasks(round, queue_id);
   ...
   #ifdef ANDES_WORKSPAN
       // each queue contributes tasks × threads_per_task to this round's work.
       atomicAdd(&round_work,  (unsigned long long)(n_tasks_in_round * my_queue_threads_per_task));
       atomicMax(&round_width, (unsigned long long)(n_tasks_in_round * my_queue_threads_per_task));
   #endif
   ```

   `round_work` / `round_width` are `__shared__` (or block-scope on the
   controller block) accumulators, the same scope `round_task_count` already
   uses (`task_executor.cuh:560`). The `n_tasks_in_round × threads_per_task`
   product is computed regardless for the launch grid, so this is a single
   extra atomicAdd per (round × queue) — at most `n_queues` per round on one
   block. Negligible.

2. **Once per round, on commit** — in the existing `tid == 0` stats-commit
   block (`task_executor.cuh:714-745`), alongside `stats_round_tasks[slot]`:

   ```cpp
   #ifdef ANDES_WORKSPAN
       uint32_t slot = round % ANDES_STATS_MAX_ROUNDS;
       executor->ws_round_work[slot]  = round_work;
       executor->ws_round_width[slot] = round_width;
       atomicAdd(&executor->ws_total_work, round_work);
   #endif
   ```

`span` needs nothing extra: it equals `stats_rounds` after the run.

## Host-side report

Emit from a `report_workspan(Executor*)` host function called the same way
`print_stats` is (`task_executor.cuh:1063`, invoked from `launch_tasks` under
`#ifdef ANDES_STATS`, `:1300` area). Under `ANDES_WORKSPAN`, `launch_tasks`
calls `report_workspan(this)` after `print_stats(this)`.

The host copies the `ws_*` fields and `stats_rounds` / `stats_round_clock[]`
back via `cudaMemcpy` (these live in the managed/device executor struct, same
as the other stats) and prints:

```
=== Andes Work/Span Analysis ===
  span   (T_inf, rounds)      : 7
  span   (T_inf, clock-sum)   : 4_812_330 cyc
  work   (T_1, thread-tasks)  : 1_048_576
  parallelism (T_1 / T_inf)   : 149824.0      (work / round-span)
  avg round width             : 149796.6      (work / rounds)
  --- per-round profile ---
  round   width        work       clock(cyc)   bar
      0       1            1            812     #
      1     256          256          12_004    ##
      2   65536        65536         310_220    ####################
      3  262144       262144         901_119    ########################################
      ...
  burdened span note: rounds are serialized by tail-launch; the round count
  is a lower bound on latency. Clock-sum span is the measured critical path.
```

- The per-round profile is a horizontal bar chart of `ws_round_width[slot]`
  (log-scaled bar), printed for `min(stats_rounds, ANDES_STATS_MAX_ROUNDS)`
  rounds. This is the "parallelism profile" Cilkscale draws — it shows where
  the schedule is wide (good) vs. pinched to a few threads (serial
  bottleneck).
- `parallelism` uses the **round-count** span as the primary number (matches
  Cilk's `T₁/T∞` where `T∞` is the longest dependency chain). The clock-sum
  span is printed beside it so the reader can sanity-check against measured
  cycles.
- Numbers use `_` digit grouping for readability (host-side formatting only).

## Interaction with existing operators

- **fusion** collapses adjacent transforms/filters into one kernel, so a fused
  segment is one task in one queue → counted once. That is correct: fusion
  genuinely removes a round, and the analyzer rewards it by lowering span.
- **for_each / reduce / aggregate** change the queue bucket (fan-out widens
  `threads_per_task`), so they naturally show up as high-`width` rounds.
- **subflow / device_subflow / branch** submit nested work that runs in later
  rounds; their work is counted in whichever round/queue they land in, so a
  deep nested flow correctly lengthens the span.
- **wave / frontier** *bypass* the executor rounds (they self-relaunch inside
  one kernel — see `wave.cuh` / `frontier.cuh`, `fusable = false`,
  `block_size`-driven). Their internal iterations are **invisible** to a
  round-based span. The report prints an explicit caveat:

  > `NOTE: WAVE/FRONTIER operators self-relaunch within a single round and are
  > counted as one round of span. Their internal wavefront iterations are not
  > reflected in the round-count span.`

  A v2 could add a `ws_wave_iters` counter incremented inside the wave/frontier
  relaunch loop to fold those iterations into the span; left as a TODO since it
  touches the wave/frontier hot path.

## Risks / notes for implementation

- The `ws_round_work` / `ws_round_width` arrays add
  `2 × ANDES_STATS_MAX_ROUNDS × 8 B` (= 64 KiB at the default 4096) to the
  executor struct **only under `ANDES_WORKSPAN`**. Fine for a debug flag.
- `round_work` / `round_width` must be the same block-scope variables as
  `round_task_count`; verify that scope at `task_executor.cuh:560` when
  implementing (it is declared near the top of `executor_main_kernel`).
- Span as round-count assumes every round is a true dependency step. The
  one-task fast path and CDP2 large-task dispatcher
  (`task_executor.cuh:564,609`) still occur within a round, so they don't
  distort the count — good.
- If a run exceeds `ANDES_STATS_MAX_ROUNDS`, the per-round ring buffer wraps
  (same limitation `stats_round_*` already has); `ws_total_work` and
  `stats_rounds` remain exact, only the per-round chart wraps. Report notes it.
