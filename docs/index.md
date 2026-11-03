![Andes Logo](logo.jpg)

**A library for recursive, on-the-fly task graph construction on GPUs.**

Andes brings functional programming patterns to GPU computing. You describe a pipeline on the host like any task-graph framework — but Andes can also grow that graph at runtime: tasks discover and spawn new work on the fly, directly on the device, without returning to the CPU. The standout primitives are `recurse()` (a task re-submits itself to data-dependent depth) and `device_subflow()` (build and launch a whole new flow from inside a running task).

If you're new here, start with the [Quick Start](getting-started/quickstart.md) — it walks through a complete working program in about thirty lines. For the elevator pitch and an end-to-end "Skynet" example, see the [README on GitHub](https://github.com/SaltSystemsLab/andes#readme).

## Documentation

- **Getting Started**
    - [Installation](getting-started/installation.md) — prerequisites, build, CMake presets
    - [Quick Start](getting-started/quickstart.md) — your first flow, step by step
- **Core Concepts**
    - [Flow System](concepts/flow-system.md) — operations, fusion, data flow, context
    - [Writing Functors](concepts/writing-functors.md) — lambda vs struct, auto-wrap, the compile-time diagnostic
    - [Architecture](concepts/architecture.md) — executor rounds, queues, CDP2 tail-launches
    - [Task Execution](concepts/task-execution.md) — block sizes, tiles, performance knobs
    - [Futures](concepts/futures.md) — asynchronous result coordination
    - [Device Flows](concepts/device-flows.md) — constructing and launching flows on the device
    - [Wave & Frontier](concepts/wave-frontier.md) — device-side iteration: single- and multi-function waves, frontiers
    - [Performance Stats](concepts/stats.md) — per-round counts and the flow timeline profiler
    - [Occupancy & Shared Memory](concepts/occupancy.md) — per-kernel occupancy report and `.smem<N>()`
    - [Debugging](concepts/debugging.md) — assertions, `cuda-gdb` workflow
    - [Memory Safety](concepts/memory-safety.md) — `ANDES_POISON` red zones, leak tracking
- **Reference**
    - [API Overview](api/overview.md) — categories and the type system
    - [Flow Operators](api/operators.md) — full operator reference
    - [Full API (Doxygen)](doxygen/html/index.html) — every class and function
    - [Build & Environment](reference/configuration.md) — CMake options, compile definitions, environment variables
- **Tools & Examples**
    - [Autotuning](autotuning.md) — sweeping block sizes for your hardware
    - [Examples](examples/index.md) — the runnable examples and what each shows
