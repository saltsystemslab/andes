# Performance Stats

Andes can record per-round execution metrics — task counts, timing, and allocator usage. This is useful for understanding how work distributes across rounds, identifying bottlenecks, and verifying that algorithmic changes have the expected effect.

## Enabling Stats

Build with the `ANDES_STATS` flag:

```bash
cmake .. -DANDES_STATS=ON
make
```

When enabled, the executor records metrics each round with minimal overhead (a few atomics and a `clock64()` call per round). When disabled, all stats code is compiled out.

## What's Recorded

Each round, the executor captures:

| Metric | Description |
|--------|-------------|
| **Round count** | Total number of executor rounds |
| **CDP2 launches** | Number of device-side kernel launches |
| **Total tasks** | Cumulative tasks processed across all rounds |
| **Per-round tasks** | Tasks processed in each round |
| **Per-round clocks** | GPU clock cycles spent in each round |
| **Per-round alloc segments** | Gallatin allocator segments in use at round end |

Per-round data is stored in a ring buffer of up to 4096 rounds. For executions exceeding 4096 rounds, earlier rounds are overwritten.

## Viewing Stats

### print_stats()

Print a summary to stdout after execution completes:

```cpp
executor->launch_tasks();   // blocks until the GPU drains

#ifdef ANDES_STATS
Executor::print_stats(executor);
#endif
```

Output:

```
=== Andes Stats ===
  Executor rounds      : 4
  CDP2 kernel launches : 12
  Total tasks issued   : 100003

  Per-round breakdown:
    Max tasks in a round : 100000
    Max round clocks     : 8234567
    Total round clocks   : 12345678
    Round    0:        1 tasks,      1234 clocks,      2 alloc segments
    Round    1:   100000 tasks,   8234567 clocks,     48 alloc segments
    Round    2:        1 tasks,      5678 clocks,     48 alloc segments
    Round    3:        1 tasks,       890 clocks,      2 alloc segments
===================
```

`print_stats()` also calls Gallatin's `print_global_stats()` to show allocator-level metrics.

### dump_stats()

Write per-round data to a CSV file for analysis:

```cpp
#ifdef ANDES_STATS
Executor::dump_stats(executor, "stats.csv");
#endif
```

Output format:

```csv
round,tasks,clocks,alloc_segments
0,1,1234,2
1,100000,8234567,48
2,1,5678,48
3,1,890,2
```

This is useful for plotting round-by-round behavior or comparing runs programmatically.

### reset_stats()

Clear all counters between runs:

```cpp
#ifdef ANDES_STATS
Executor::reset_stats(executor);
#endif

// Run another workload...
executor->launch_tasks();
```

## Interpreting the Data

### Round structure

A healthy execution typically shows:

- **Round 0**: A small number of seed tasks (often 1)
- **Middle rounds**: The bulk of the work — `for_each` expansions, fused transform chains
- **Final rounds**: Reducer finalization, result propagation

If you see many rounds with very few tasks, it may indicate excessive serialization — work that could be parallelized is being sequenced through futures or subflows.

### Alloc segments

The alloc segments column shows how many Gallatin memory segments are active at the end of each round. A steady increase suggests memory is being allocated but not freed — check for futures or aggregation vectors that aren't being consumed.

### Clock cycles

Clock values are raw `clock64()` deltas, measured on the GPU. They include all kernel execution within a round (task processing, cleanup, holder queue draining). Comparing clocks across rounds shows where time is spent, but note that clock rates vary with GPU boost state.

## ANDES_STATS_ADD Macro

For custom instrumentation, use the `ANDES_STATS_ADD` macro in device code:

```cpp
ANDES_STATS_ADD(stats_total_tasks, 5);  // Add 5 to the total tasks counter
```

When `ANDES_STATS` is not defined, this compiles to nothing.

## See Also

- [Occupancy & Shared Memory](occupancy.md) — the per-kernel achieved/possible
  occupancy report, the CDP smem penalty, and the `.smem<N>()` lever
- [Architecture](architecture.md) — How rounds and queues work
- [Debugging](debugging.md) — Runtime assertions
- [Autotuning](../autotuning.md) — Using stats to guide block size selection
