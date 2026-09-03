# Writing Functors

Flow operators (`.transform()`, `.filter()`, `.for_each()`, `.aggregate()`,
`.recurse()`, `.wave()`, `.frontier()`, `.carry()`, `.while_loop()`, …)
all take a *functor* — a thing you can call with `(ctx, args...)`. Andes
accepts two shapes for that functor, and they compose freely.

## Two shapes that work

=== "Lambda"

    ```cpp
    flow(exec)
        .for_each ([] __device__ (auto& ctx, int n) { return DIMS<1>(n); })
        .transform([] __device__ (auto& ctx, int) {
            return wrap(static_cast<int>(ctx.get_task_id()) + 1);
        })
        .filter   ([] __device__ (auto& ctx, int x) { return (x & 1) == 0; })
        .reduce(andes::sum_reducer<int>());
    ```

=== "Struct"

    ```cpp
    struct GenerateN  { template<typename C> __device__ DIMS<1>      operator()(C& ctx, int n) const { return DIMS<1>(n); } };
    struct GetTidPlus1 { template<typename C> __device__ CudaTuple<int> operator()(C& ctx, int)   const { return wrap(static_cast<int>(ctx.get_task_id()) + 1); } };
    struct IsEven     { template<typename C> __device__ bool          operator()(C& ctx, int x) const { return (x & 1) == 0; } };

    flow(exec)
        .for_each (GenerateN{})
        .transform(GetTidPlus1{})
        .filter   (IsEven{})
        .reduce(andes::sum_reducer<int>());
    ```

The two flows are equivalent — pick whichever reads better at the call site.

## The lambda idiom

A Flow lambda is a regular C++ lambda with two extras:

```cpp
[] __device__ (auto& ctx, ArgType x) {
    // ... runs on the GPU ...
    return /* a value, or wrap(a, b, ...) */;
}
```

- **`__device__`** — required. Plain `[](...)` is host-only under nvcc and
  the kernel launch will fail. The `__device__` annotation goes *after*
  the capture list, before the parameter list.
- **`auto& ctx`** — the first parameter is always the per-task `Context&`.
  The concrete type depends on the operator (`TaskPathContext`,
  `WaveContext`, `FrontierContext`, …), so `auto&` is by far the easiest
  spelling. If you need a specific method, just call it — substitution
  happens at instantiation time.
- **Return value** — for `.transform()` you can return either `wrap(x)`
  or a bare scalar; the framework promotes scalars to `CudaTuple<T>`
  automatically. For `.filter()` return `bool`. For `.for_each()` return
  `DIMS<N>(count)`. The rest follow each operator's documented signature
  in the [Flow Operators reference](../api/operators.md).
- **Captures** — `[=]` capture-by-value works for device pointers
  (`int* d_buf`, executor pointers, etc.). Capture-by-reference (`[&]`)
  is only safe if the referenced value outlives the kernel; in practice
  most Andes lambdas use `[]` (no capture) or `[ptr] __device__`
  (single device pointer by value).

## When you need a struct anyway

Two places require a struct (or another named, default-constructible type)
instead of a lambda:

### `make_reducer(...)`

Custom reducers built with `andes::make_reducer(identity, combine, commit)`
invoke their callables via the *type*, not the *value*. NVCC's extended
`__device__` lambdas are not default-constructible — even when captureless
— so the call `Fn{}()` inside `make_reducer` fails to compile. Use a
named struct, or one of the canned helpers:

```cpp
.reduce(andes::sum_reducer<int>())   // OK — fine with lambda upstream
.reduce(andes::min_reducer<int>())   // OK
.reduce(andes::max_reducer<int>())   // OK
.reduce(andes::make_reducer(         // requires struct functors
    IdentityZero{}, CombineAdd{}, CommitAtomicAdd{}));
```

See [`examples/lambda_custom_reducer.cu`](https://github.com/SaltSystemsLab/andes/blob/main/examples/lambda_custom_reducer.cu)
for the canonical pattern.

### `.subflow(...)` and `.while_loop(...)` body arguments

These two operators take a **flow**, not a callable — the type system
rejects a lambda where a flow is expected. Build the body as a regular
flow first, then pass it in:

```cpp
auto body = flow(exec)
    .transform([] __device__ (auto& ctx, int x) { return wrap(x - 1); });

flow(exec)
    .while_loop([] __device__ (auto& ctx, int x) { return x > 0; }, body)
    // condition is a lambda, body is a flow.
    ;
```

The condition argument of `.while_loop()` is a regular functor and can
be a lambda; only the body must be a flow.

### `ctx.subtask(F{}, args)` inside `.recurse()`

When a recurse functor spawns child tasks, it passes the child task's
*type* to `ctx.subtask`. The same default-constructibility limit
applies: the child must be a struct. The `.recurse()` argument itself
can still be a lambda — only the spawned child needs a named type:

```cpp
struct LeafTask {
    template<typename Ctx>
    __device__ CudaTuple<uint64_t> operator()(Ctx&, uint64_t v) const {
        return wrap(v);
    }
};

flow(exec)
    .recurse([] __device__ (auto& ctx, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) {
            ctx.subtask(LeafTask{}, (uint64_t)0);   // child = struct
        }
        return wrap(n);
    });
```

## Cooperative-functor pitfalls (silent-wrongness traps)

These three produce *plausible-but-wrong* results with no compile error. Under
`-DANDES_DEBUG` the first now traps loudly; the other two are conventions you
must follow.

### `ctx.get_task_id()` / `get_coords()` are only valid at a coordinate stage

The task id / coordinates are meaningful **only in the op immediately following
a `for_each` (or `aggregate_by_key` table scan, or `ctx.subtask(DIMS<N>)`)** and
in ops fused onto it. Two-plus *non-fused* hops downstream there is no fan-out
coordinate, and `get_task_id()` returns a meaningless `0`. Silently reading that
`0` (e.g. as a node index) can build a near-empty result that looks like it ran.

If a later stage needs the coordinate, **carry it forward as an explicit
argument**:

```cpp
.for_each(FanOut{})
.transform([] __device__ (auto& ctx, Args...) {
    return wrap(ctx.get_task_id(), /* other values */);   // capture it HERE
})
.reduce(/* downstream sees the id as a normal arg */)
```

Under `-DANDES_DEBUG`, calling `get_task_id()`/`get_coords()` at a non-coordinate
stage traps with an actionable message (zero cost in Release — the guard reads a
single flag that only the debug build inspects).

### Static `__shared__` inside `.block<N>()` for N < 256 is a cross-task race

The executor packs multiple N-wide logical tasks into one 256-thread hardware
block. A `static __shared__` array (including a cub `Block*` `TempStorage`) is
shared across *all* of those co-resident tasks, and cub block primitives index
`TempStorage` by `threadIdx.x` over the whole hardware block — so tasks corrupt
each other's scratch with no error. Use `ctx.allocate()` for per-task shared
scratch (it hands each task its own slice), and reserve cub-block cooperation for
`block<256>` (a whole hardware block per task). See
[Occupancy & Shared Memory](occupancy.md).

### Construct `LocalVector` (and other owning scratch) on rank 0 only

In a cooperative (`block<N>`) functor, `LocalVector<T> v(cap);` runs on *every*
thread of the team, so a team of N leaks N-1 allocations per task (Gallatin
absorbs it until it doesn't). Construct owning per-task scratch on the leader and
broadcast the POD handle:

```cpp
auto team = ctx.get_block_team();
LocalVector<T>* v = nullptr;
if (team.thread_rank() == 0) v = /* allocate once */;
v = team.shfl(v, 0);   // broadcast the handle to the whole team
```

## Compile-time diagnostics

If the functor's call shape doesn't match what the operator expects,
Andes surfaces a single human-readable error block instead of an opaque
nvcc template traceback. Example output when a transform lambda forgets
the `ctx` parameter:

```text
================================================================================
ERROR: Functor passed to a Flow operator has the wrong call signature.
--------------------------------------------------------------------------------
Flow operator functors (transform / filter / for_each / aggregate / carry /
recurse / wave / frontier / device_subflow / aggregate_by_key) must accept a
Context& as the FIRST parameter, followed by the arguments produced by the
previous flow step.

Expected (one of):
  [] __device__ (auto& ctx, ArgType x) { ... }
  struct F { template<typename Ctx>
             __device__ auto operator()(Ctx& ctx, ArgType x) const { ... } };

Common causes:
  - Missing __device__ on the lambda (plain `[](...)` is host-only)
  - First parameter is not Context& (you forgot the ctx arg)
  - Wrong number / types of arguments for this point in the chain
  - operator() is not marked const on a struct functor
  - for_each: must return DIMS<N>(count); filter: must return bool

Check the call-stack note above: it names the Flow op and the user file/line.
================================================================================
```

**What this catches:**

- Wrong number / types of arguments
- Missing or non-`const` `operator()` on a struct functor
- Returning a type the next operator can't consume

**What this does NOT catch:** a lambda written without `__device__`.
C++'s `is_invocable_v` ignores CUDA execution spaces and NVCC 12.8 lacks
an `__nv_is_extended_host_lambda_closure_type` trait that would let us
distinguish such closures from struct functors. The failure surfaces at
kernel-launch time as the usual nvcc *"calling a host function from a
`__device__` function"* error. The diagnostic above already lists the
missing-`__device__` case as a common cause, so you'll know what to look
for.

Implementation lives in
[`include/andes/utils/lambda_diagnostics.cuh`](https://github.com/SaltSystemsLab/andes/blob/main/include/andes/utils/lambda_diagnostics.cuh)
— `safe_invoke_result_t` for operators whose return type drives type
deduction (`transform` / `aggregate` / `carry` / `aggregate_by_key`),
`assert_callable<>::ok` for the passthrough operators (`for_each` /
`filter` / `recurse` / `wave` / `frontier`).

## See also

- [`examples/lambda_pipeline.cu`](https://github.com/SaltSystemsLab/andes/blob/main/examples/lambda_pipeline.cu) —
  full lambda-driven flow, end to end.
- [`examples/lambda_custom_reducer.cu`](https://github.com/SaltSystemsLab/andes/blob/main/examples/lambda_custom_reducer.cu) —
  the `make_reducer` + struct workaround.
- [Flow Operators reference](../api/operators.md) — per-operator
  signature, returns, fusion behavior.
