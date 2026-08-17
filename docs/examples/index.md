# Examples

Andes ships a set of single-file examples in `examples/`. Each one builds to a binary in `build/examples/` and prints a success/failure line, so they double as regression checks and as the shortest path to "show me code that works."

## Start here

| Example | What it shows |
|---|---|
| [`simple_transform_chain`](https://github.com/SaltSystemsLab/andes/blob/main/examples/simple_transform_chain.cu) | The minimal flow: two transforms, finalize, submit, launch. Use this as your template. |
| [`multi_value_operations`](https://github.com/SaltSystemsLab/andes/blob/main/examples/multi_value_operations.cu) | Stages that emit and consume `CudaTuple` with multiple values; automatic argument unpacking. |
| [`filter_example`](https://github.com/SaltSystemsLab/andes/blob/main/examples/filter_example.cu) | `.filter()` predicates and fusion with adjacent transforms. |

## Operators

| Example | What it shows |
|---|---|
| [`for_each_parallel`](https://github.com/SaltSystemsLab/andes/blob/main/examples/for_each_parallel.cu) | `.for_each()` spawning N child tasks dynamically via `DIMS<1>(N)`. |
| [`reduce_sum`](https://github.com/SaltSystemsLab/andes/blob/main/examples/reduce_sum.cu) | `.reduce()` with `ReducerWrapper<SumReducer>` and result retrieval. |
| [`lambda_custom_reducer`](https://github.com/SaltSystemsLab/andes/blob/main/examples/lambda_custom_reducer.cu) | Writing a custom reducer from three struct functors (identity / combine / commit) via `make_reducer(...)`. |
| [`aggregate_collect`](https://github.com/SaltSystemsLab/andes/blob/main/examples/aggregate_collect.cu) | `.aggregate()` collecting flow output into a device-side `ConcurrentVector`. |
| [`subflow_basic`](https://github.com/SaltSystemsLab/andes/blob/main/examples/subflow_basic.cu) | Nesting a pre-built `Flow` as a single stage with `.subflow(...)`. |
| [`while_loop_basic`](https://github.com/SaltSystemsLab/andes/blob/main/examples/while_loop_basic.cu) | `.while_loop()` re-enqueueing tasks on-device until a predicate flips. |

## Patterns

| Example | What it shows |
|---|---|
| [`lambda_pipeline`](https://github.com/SaltSystemsLab/andes/blob/main/examples/lambda_pipeline.cu) | A full pipeline expressed entirely with `__device__` lambdas (no functor structs). |
| [`assertions_example`](https://github.com/SaltSystemsLab/andes/blob/main/examples/assertions_example.cu) | `andes_assert(cond, ...)` for device-side invariant checks under `-DANDES_DEBUG=ON`. |
| [`print_flow_structure`](https://github.com/SaltSystemsLab/andes/blob/main/examples/print_flow_structure.cu) | Inspecting the compile-time structure of a built flow for debugging. |
| [`print_flow_with_subflow`](https://github.com/SaltSystemsLab/andes/blob/main/examples/print_flow_with_subflow.cu) | The same, with a nested subflow — useful for verifying fusion boundaries. |
| [`autotune_example`](https://github.com/SaltSystemsLab/andes/blob/main/examples/autotune_example.cu) | Annotating operations with `.block_range<Min, Max>()` so `.submit_autotune()` can sweep block sizes at runtime via JIT. |

## Building and running

```bash
mkdir -p build && cd build
cmake ..
cmake --build . --target simple_transform_chain
./examples/simple_transform_chain
# Result: 86 (expected 86)
```

For walkthroughs of specific patterns, read the source — each file is short, single-purpose, and self-contained. The [Quick Start](../getting-started/quickstart.md) narrates `simple_transform_chain.cu` line by line.

## Bigger programs

The [`demos/`](https://github.com/SaltSystemsLab/andes/blob/main/demos/README.md) directory contains larger, algorithm-oriented programs (N-Queens variants, Borůvka MST, approximate nearest-neighbor search, Skynet recursive fan-out) — useful when you've outgrown the examples and want to see Andes on a real workload.
