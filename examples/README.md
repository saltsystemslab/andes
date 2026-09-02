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
| `lambda_custom_reducer` | Writing a custom reducer from three struct functors (identity / combine / commit) via `make_reducer(...)`. |
| `aggregate_collect` | `.aggregate()` collecting flow output into a device-side `ConcurrentVector`. |
| `subflow_basic` | Nesting a pre-built `Flow` as a single stage with `.subflow(...)`. |
| `while_loop_basic` | `.while_loop()` re-enqueueing tasks on-device until a predicate flips. |
| `saturate_recurse` | `.recurse()` + `.saturate<W>()` auto-coarsening: subtrees fold inline once the live frontier reaches width W. Sums binary-tree leaves. |
| `carry_readd` | `.carry()` stashes args and `.readd()` restores them, so an intermediate transform sees a narrower argument list. |
| `deterministic_aggregate` | `.deterministic_aggregate()` collecting one element per task into a run-to-run stable (ordered) vector, read by a downstream transform. |
| `frontier_expand` | `.frontier()` double-buffered on-GPU expansion (BFS-style); results via a side-channel counter (a frontier is a side-effecting terminal). |
| `smem_zero_close` | `.smem<0>()` launching a smem-free typed `close` chain with zero dynamic shared memory to recover full CDP occupancy on Hopper. |
| `monadic_maybe` | `wrap_in<Maybe>()` to enter an optional-typed chain, with `unwrap_or()` (default for empties) and `unwrap_present()` (drop empties). |
| `aggregate_by_key` | `.set_table_size()` + `.aggregate_by_key()` grouping values into an on-device hash table, read back by fanning over the table's slots. |
| `load_object` | `andes::load_object()` pulling a host value into device memory and handing back a future the downstream flow defers on (no host round-trip). |
| `device_subflow` | `.device_subflow()` building and launching an entire inner flow on-device from inside a task, returning its result future. |

### Patterns

| Example | What it shows |
|---|---|
| `lambda_pipeline` | A full pipeline expressed entirely with `__device__` lambdas (no functor structs). |
| `assertions_example` | `andes_assert(cond, ...)` for device-side invariant checks under `-DANDES_DEBUG=ON`. |
| `print_flow_structure` | Inspecting the compile-time structure of a built flow for debugging. |
| `print_flow_with_subflow` | The same, with a nested subflow — useful for verifying fusion boundaries. |
| `autotune_example` | Annotating operations with `.block_range<Min, Max>()` so `.submit_autotune()` can sweep block sizes at runtime via JIT. |

### Showcase

Larger, visually striking examples — each one is self-contained and shows
off a different mix of Andes operators on a non-trivial workload. Most
write a PPM image; one emits a video as a sequence of PPM frames (encode
with `ffmpeg -framerate 30 -i frames/frame_%06d.ppm -pix_fmt yuv420p out.mp4`).

| Example | Andes structure | Output |
|---|---|---|
| `adaptive_mandelbrot` | `.recurse()` subdivides image tiles by escape-time variance; uniform regions flood-fill. One root task spawns the entire subdivision tree on-device. | `mandelbrot.ppm` |
| `mandelbrot_zoom_wave` | A 120 s / 1080² double-precision deep zoom into the Seahorse Valley. Single `.wave()`: each generation is one wave, the selector advances frame state and tail-launches — the whole 3600-frame animation is one `launch_tasks()`. | `mandel_frames/frame_*.ppm` |
| `sdf_ray_marcher` | `for_each(W*H) → transform`: one task per pixel marches, shades, applies glossy/metallic Blinn-Phong, single-bounce reflection for the metal torus. | `raymarch.ppm` |
| `deterministic_billion_histogram` | `deterministic_reduce(sum_reducer<float>)` over 1 B on-the-fly pseudo-random events. Runs twice and asserts the float sum is bit-identical across runs. | stdout + exit code |
| `adaptive_mesh_refinement` | 2D quadtree AMR via `.recurse()`. Cells split where the field has high gradient; each leaf paints its rectangle directly into the output image, with 1-px borders showing the quadtree structure. | `amr.ppm` |
| `game_of_life` | Conway's CA simulated entirely inside one `.wave()` chain. Each generation is one wave; the selector advances `gen` and tail-launches the next. Age-based colouring. | `gol_frames/frame_*.ppm` |
| `marching_cubes` | 3D isosurface extraction over a metaball field. `for_each(NX*NY*NZ)` → `transform`: one task per cube, looks up the standard MC tables, emits 0–5 triangles into a managed vertex buffer via atomic append. | `mesh.obj` |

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
