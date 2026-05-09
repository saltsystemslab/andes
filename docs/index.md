![Andes Logo](../logo.jpg)

**A library for recursive, device-side task graph construction on GPUs.**

Andes brings functional programming patterns to GPU computing. Where existing frameworks require the host to build task graphs, Andes constructs and schedules work entirely on the device — tasks spawn tasks, subflows nest arbitrarily, and the entire execution proceeds without returning to the CPU.

## Key Capabilities

- **Device-side graph construction** — Tasks create new tasks without host involvement
- **Recursive nesting** — Subflows within loops within subflows, to arbitrary depth
- **Automatic fusion** — Adjacent operations compile into single kernels
- **Functional composition** — Chain `.transform()`, `.filter()`, `.reduce()` into pipelines
- **No host round-trips** — The executor runs rounds on-device until all work drains
- **Compile-time type safety** — Result types inferred and verified through the flow chain

## Quick Example

```cpp
#include <andes/core/flow.cuh>
#include <andes/operations/reducer_wrapper.cuh>

auto skynet = flow(executor)
    .for_each([]__device__(auto& ctx, int) { return DIMS<1>(100'000'000); })
    .transform([]__device__(auto& ctx, int) { return wrap(ctx.get_tid()); })
    .reduce(ReducerWrapper<SumReducer>{});

auto result = skynet.finalize_with_result().submit(0);
executor->launch_tasks();
// Result: 4,999,999,950,000,000 (sum of 0 to 99,999,999)
```

The `for_each` spawns 100 million tasks dynamically on the GPU. The `transform` and `reduce` are fused where possible. The executor processes everything in rounds — `launch_tasks()` is the only host call.

## Documentation

- **[Getting Started](getting-started/installation.md)** — Installation and setup
- **[Quick Start](getting-started/quickstart.md)** — Build your first flow step by step
- **Core Concepts:**
    - [Flow System](concepts/flow-system.md) — Operations, fusion, data flow
    - [Architecture](concepts/architecture.md) — Executor rounds, queues, scheduling
    - [Task Execution](concepts/task-execution.md) — Parallelism, blocks, tiles
    - [Futures](concepts/futures.md) — Asynchronous result coordination
    - [Device Flows](concepts/device-flows.md) — Constructing flows on-device
    - [Performance Stats](concepts/stats.md) — Measuring execution behavior
    - [Debugging](concepts/debugging.md) — Assertions and cuda-gdb
    - [Memory Safety](concepts/memory-safety.md) — Poison, leak tracking, snapshot/diff
- **[API Reference](api/overview.md)** — All operators and configuration
- **[Examples](examples/basic.md)** — Code examples and patterns
- **[Autotuning](autotuning.md)** — Finding optimal block sizes

## API Documentation

For generated API documentation including all classes, functions, and types, see the [Full API Reference](doxygen/html/index.html) (Doxygen).
