# Device Utilities

Building blocks for hand-written device code inside functors. All are included by `andes/andes.cuh`.

## Warp helpers: `andes::warp` (`andes/utils/warp.cuh`)

For warp-per-worker code (a `.block<32>()` frontier or recurse entry, or any warp-cooperative loop). A function is collective over `mask` (default: the lanes active at the call); every lane in the mask must call it with the same mask. "Full warp" functions need all 32 lanes.

| Function | What it does |
|---|---|
| `compact(pred, x, dst, &cursor[, mask, &total])` | Lanes with `pred` append `x` to `dst` at slots reserved with one `atomicAdd` on `*cursor` (global or shared). Lane order is kept. Returns the lane's slot or `UINT32_MAX`. |
| `compact_local(pred, x, dst, cursor[, mask])` | Same into a warp-private buffer with a warp-uniform register cursor; no atomics. |
| `argmax(v, index, valid)` / `argmin(...)` | Full warp: best `v` among valid lanes and its index (ties go to the smaller index); `index == UINT32_MAX` if no lane was valid. |
| `first_lane(pred)` / `last_lane(pred)` | Lowest / highest lane with `pred`, or -1. |
| `find_first(arr, n, pred, stride)` | First `i < n` with `pred(arr[i * stride])`, 32 candidates per step; `n` if none. |
| `find_last(arr, n, pred, stride)` | Last such `i`, scanning from the end (e.g. a trail scan back to the latest decision); `n` if none. |
| `inclusive_scan(v)`, `exclusive_scan(v, &total)`, `sum(v)` | Full-warp prefix sums and total. |
| `lane0_write(dst, v)` / `lane0_run(f)` | The mask's first lane writes / runs, then `__syncwarp(mask)`, so the whole warp sees the result. |
| `broadcast(v, src)`, `lane_id()`, `lanemask_lt()` | Shuffles and lane bits. |

```cpp
// keep the unassigned literals of a clause, one warp per clause
uint32_t n_out = 0;
for (uint32_t base = 0; base < len; base += 32) {
    uint32_t i = base + andes::warp::lane_id();
    int lit = i < len ? clause[i] : 0;
    andes::warp::compact_local(i < len && unassigned(lit), lit, scratch, n_out);
}
```

Frontier entries also have team-wide reservation (`ctx.reserve_team`, `ctx.try_reserve_team`); see [Wave & Frontier](wave-frontier.md#warp-cooperative-entries).

## Variable-length arguments: `andes::owned_span<T>` (`andes/utils/owned_span.cuh`)

A 16-byte handle (pointer + length) to a reference-counted array from the device allocator. `owned_span<T>::make(n)` allocates `n` uninitialized elements with one reference (an empty span if the allocator is exhausted; test with `if (!s)`), `copy_of(src, n)` copies. `retain()` adds an owner, `release()` drops one and frees the storage with the last, `use_count()` reports the count.

In a frontier, each entry owns one reference of each span among its arguments and the frontier releases it after the entry runs, so a search that passes cubes or clause lists per entry does not have to free them by hand. See [Wave & Frontier](wave-frontier.md#variable-length-entries-owned_span) for the ownership rules. Elsewhere, the owner calls `release()`.

## Deadlines: `andes::deadline` (`andes/utils/deadline.cuh`)

A `%globaltimer` deadline value: `deadline::from_now_ms(ms)` (device), `deadline::from_now_ms_host(ms)` (host, armed on the device clock), `deadline::none()`, `expired()`, `remaining_ns()`, `deadline::now_ns()`. `andes::time_slice` is a per-task budget for cooperative yielding. To stop a whole flow, or a group of flows, at a deadline, use a [stop scope](stop-scopes.md) instead.

## Version and feature macros (`andes/version.h`)

`ANDES_VERSION` (with `ANDES_VERSION_ENCODE(major, minor, patch)`) and feature macros such as `ANDES_HAS_RUNTIME`, `ANDES_HAS_SCAN_SORT`, `ANDES_HAS_MULTI_WAVE`, `ANDES_HAS_FRONTIER_ACCESSORS`, `ANDES_HAS_GROWABLE_FRONTIER`, `ANDES_HAS_STOP_TOKEN`, `ANDES_HAS_DEADLINE`, `ANDES_HAS_OWNED_SPAN` and `ANDES_HAS_WARP_UTILS` let downstream code adapt to the checkout it is built against:

```cpp
#include <andes/andes.cuh>
#if defined(ANDES_HAS_RUNTIME)
    andes::runtime rt(andes::runtime_config{}.allocator_memory(8ull << 30));
#else
    // older checkout: Executor::generate_on_device + init_global_allocator
#endif
```

A checkout without `version.h` defines none of them.
