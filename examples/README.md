# Andes Examples

Compilable, single-file examples demonstrating every Andes flow operator and a handful of patterns. Each one builds to a binary in `build/examples/` and prints a success/failure line.

## Building

Examples are part of the default CMake build:

```bash
mkdir -p build && cd build
cmake ..
cmake --build . --parallel
```

To build a single example:

```bash
cmake --build . --target simple_transform_chain
./examples/simple_transform_chain
```

## Examples

### Start here

| Example | What it shows |
|---|---|
| `simple_transform_chain` | The minimal flow: two transforms, finalize, submit, launch. Use this as your template. |
| `multi_value_operations` | Stages that emit and consume `CudaTuple` with multiple values; automatic argument unpacking. |
| `filter_example` | `.filter()` predicates and fusion with adjacent transforms. |

### Operators

| Example | What it shows |
|---|---|
| `for_each_parallel` | `.for_each()` spawning N child tasks dynamically via `DIMS<1>(N)`. |
| `reduce_sum` | `.reduce()` with `ReducerWrapper<SumReducer>` and result retrieval. |
| `lambda_custom_reducer` | Writing a reducer with three captureless lambdas via `LambdaReducer`. |
| `aggregate_collect` | `.aggregate()` collecting flow output into a device-side `ConcurrentVector`. |
| `subflow_basic` | Nesting a pre-built `Flow` as a single stage with `.subflow(...)`. |
| `while_loop_basic` | `.while_loop()` re-enqueueing tasks on-device until a predicate flips. |

### Patterns

| Example | What it shows |
|---|---|
| `lambda_pipeline` | A full pipeline expressed entirely with `__device__` lambdas (no functor structs). |
| `assertions_example` | `ANDES_ASSERT(...)` for device-side invariant checks under `-DANDES_DEBUG=ON`. |
| `print_flow_structure` | Inspecting the compile-time structure of a built flow for debugging. |
| `print_flow_with_subflow` | The same, with a nested subflow — useful for verifying fusion boundaries. |
| `autotune_example` | Annotating operations with `.block_range<Min, Max>()` so `scripts/autotune.py` can sweep block sizes. |

## Output Convention

Each example prints its computed result and the expected value, and returns 0 on success or 1 on failure:

```bash
$ ./build/examples/simple_transform_chain
Result: 86 (expected 86)
```

This makes them easy to script in regression checks.

## Next Steps

- [Quick Start](../docs/getting-started/quickstart.md) — A guided tour of `simple_transform_chain`
- [Flow Operators](../docs/api/operators.md) — Full operator reference
- [Autotuning](../docs/autotuning.md) — Sweeping block sizes
