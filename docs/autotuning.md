# Autotuning

Andes autotunes at runtime via JIT compilation. The user writes a normal flow
with `.block_range<MIN, MAX>()` on whichever ops should be tuned, then calls
`.submit_autotune(args...)` instead of `.submit(args...).get()`. The driver
compiles one `.so` per candidate block size on the fly, runs each on a fresh
executor, picks the winner, and returns its result.

## Minimal example

```cpp
auto f = andes::flow(exec)
    .for_each(GenRange{})
    .transform(AddOne{}).block_range<1, 16>()
    .reduce(andes::ReducerWrapper<SumReducer>{}).block_range<1, 4>()
    .finalize_with_result();

int result = f.submit_autotune(input);
```

## Modifiers

| Modifier | Meaning |
|---|---|
| `.block_range<MIN, MAX>()` | This op is a **tunable lead** — sweep power-of-2 block sizes in `[MIN, MAX]`. |
| `.tune_fusion()` | This op is **tied** to the most recent preceding lead in the same flow level — gets that lead's chosen block. Used to keep adjacent fusable ops sharing a block size. |

Combining `.block_range<>()` and `.tune_fusion()` on the same op is a
compile-time error.

## Methods

| Method | Sweep strategy |
|---|---|
| `.submit_autotune(opts, args...)` | Dispatches to full or linear based on `ANDES_AUTOTUNE_MODE` env var (default = full). |
| `.submit_autotune_full(opts, args...)` | Full Cartesian product across all leads. |
| `.submit_autotune_linear(opts, args...)` | Coordinate descent: tune each lead in chain order, locking before moving on. Per-probe flow is truncated right after the lead being measured (plus any tied followers) — kernel under test matches what'll run in production. |

`opts` is optional. The `AutotuneOpts` struct currently carries:

```cpp
struct AutotuneOpts {
    int warmup = -1;   // -1 → ANDES_AUTOTUNE_WARMUP env, fallback 1
    int timed  = -1;   // -1 → ANDES_AUTOTUNE_TIMED  env, fallback 3
};
```

## How it works (brief)

1. **AOT baseline.** The method runs the un-tuned flow once and captures the result.
2. **Holder introspection.** Walks the flow's holder tree at compile time via `typeid + abi::__cxa_demangle` to recover functor names and `is_tunable` / `is_tied` flags. Recurses into `.subflow()` / `.while_loop()` bodies.
3. **Source regen.** For each variant emits a `.cu` that `#include`s the user's source and rebuilds the holder chain with `.template block<N>()` baked at each tunable position. Truncated probes use `.finalize()` (fire-and-forget); the final full run uses `.finalize_with_result()`.
4. **Parallel compile.** Spawns one `nvcc -shared` per variant, throttled by `ANDES_AUTOTUNE_JOBS` / `SLURM_CPUS_PER_TASK` / `hardware_concurrency()`.
5. **Sequential run.** `dlopen(RTLD_LOCAL)`, `dlsym`, call with a fresh executor and the AOT-side gallatin pool. Each call does `warmup + timed` cudaEvent-bracketed iterations and returns the min.
6. **Verify + return.** Each variant's result is `memcmp`'d against the baseline; mismatches print MISMATCH and can't win. The winner's result is returned to the user.

## Build-system integration

CMake (with `ANDES_AUTOTUNE=ON`, the default) auto-injects three macros into
every executable that links `andes`:

- `ANDES_AUTOTUNE_USER_SOURCE` — abs path of the target's main `.cu` (set by `andes_register_autotune(target)`, called automatically inside `ConfigureExecutableAndes`)
- `ANDES_AUTOTUNE_INCLUDES` — `|`-separated `-I` paths from the target's `INCLUDE_DIRECTORIES`
- `ANDES_AUTOTUNE_ARCH` — `sm_<arch>` from `CMAKE_CUDA_ARCHITECTURES[0]`

Setting `-DANDES_AUTOTUNE=OFF` makes `.submit_autotune()` short-circuit to
`submit(args...).get()` at the call site — zero runtime overhead.

## Env vars

| Var | Effect |
|---|---|
| `ANDES_AUTOTUNE_MODE` | `full` (default) or `linear` |
| `ANDES_AUTOTUNE_WARMUP` | Default warmup runs per variant (default 1) |
| `ANDES_AUTOTUNE_TIMED` | Default timed runs per variant (default 3) |
| `ANDES_AUTOTUNE_JOBS` | Max parallel `nvcc` invocations |

`AutotuneOpts` fields take precedence over env vars when both are set.
