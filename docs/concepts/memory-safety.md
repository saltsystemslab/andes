# Memory Safety

Andes provides two opt-in, debug-only systems for catching memory bugs that
ordinary CUDA tooling cannot see. Because Gallatin claims a single large
slab from `cudaMalloc` and sub-allocates from it on the device, every byte
of every Andes allocation is technically "live" to `compute-sanitizer` —
which means out-of-bounds writes and use-after-free bugs slip through. The
two systems below close that gap.

| Mode | What it catches | Cost |
|------|-----------------|------|
| `ANDES_POISON` | OOB writes (1 byte past the request), use-after-free reads, double-free, header corruption | ~1.5–2× memory per allocation; trap on violation |
| `ANDES_TRACK_ALLOCS` | Leaks (with file:line), double-free, free of unknown pointer, peak/live stats | several-GiB managed RAM, scales with pool size and `ANDES_TRACK_MIN_ALLOC` (init banner reports exact size); ~1 atomicAdd per malloc |

Both flags are independent and can be combined. Neither is on in normal
builds — they are debug-only.

## Building with memory safety

```bash
cmake .. -DANDES_POISON=ON -DANDES_TRACK_ALLOCS=ON
cmake --build . --parallel "$(nproc)" --target all_tests
./run_tests.sh build_dir/
```

Optional knobs. The first two are CMake variables (set on the `cmake`
command line); the last two are compile definitions with no CMake variable,
so pass them through the compiler flags, e.g.
`-DCMAKE_CUDA_FLAGS="-DANDES_TRACK_SITES=8192"`:

- `-DANDES_TRACK_MIN_ALLOC=32` (CMake, default 32) — assumed smallest
  allocation size; tracker capacity is `pool_bytes / min_alloc * load_factor`.
  Raise it to reduce managed-memory cost; lower it if the assertion
  `[andes] tracker full while inserting …` fires.
- `-DANDES_TRACK_LOAD_FACTOR=2` (CMake, default 2) — open-addressing load
  factor.
- `ANDES_TRACK_SITES` (compile definition, default 4096) — capacity of the
  per-site aggregation table used in leak grouping.
- `ANDES_FRAMEWORK_REGISTRY_CAPACITY` (compile definition, default 65536) —
  max in-flight `TaskPath` / `SubTaskPath` / `DeviceFuture` per drain
  interval. Raise it if you see `framework registry overflow at <ptr> …` in
  logs.

See [Build & environment reference](../reference/configuration.md) for the
full list.

## ANDES_POISON: red zones and use-after-free detection

Every allocation is wrapped:

```
┌──────────┬────────────┬────────────────┬──────────────────┬──────────┐
│ 16B head │ 16B  red   │  user_size     │ trailing red     │ 16B tail │
│  header  │  zone      │  bytes         │ zone (≥16B+pad)  │  header  │
│  + magic │  0xCD…0xCD │  (returned)    │ 0xCD…0xCD        │ + magic  │
└──────────┴────────────┴────────────────┴──────────────────┴──────────┘
                          ↑ andes::global_malloc returns this pointer
```

- **Magic** (`0xA15A15A1A15A15A1`) at the start of each red zone gives a
  fast equality check. Mirrored headers (size + total) at both ends catch
  buffer slides.
- **Red-zone fill** (`0xCD`) covers the rest. Validated on every
  `global_check_poison(ptr)` and on every `global_free(ptr)`.
- **Use-after-free fill** (`0xDF`) overwrites the user region inside
  `global_free` so a stale pointer reading from the freed allocation gets
  obvious garbage instead of plausible-looking data.

### When does poison trap?

A trap fires (with a printf identifying the violation site and pointer) on:

| Symptom | Likely cause |
|---------|--------------|
| `leading red zone corrupted at user=0xABC` | Underrun: write before user pointer (e.g. via negative index) |
| `trailing red zone corrupted at user=0xABC (size=N)` | Overrun: write past `user_size` |
| `header corruption at user=0xABC (size=… total=…)` | Wild pointer or pointer arithmetic that landed near a real allocation |
| `tail header mismatch at user=0xABC` | Large overrun reaching the tail header, or scribble across allocations |
| `check on nullptr` | `global_check_poison` called with `nullptr` |

### Reading a poison trap

```
[andes/poison] FATAL: trailing red zone corrupted at user=0x14ae2e700020 (size=40)
```

Pull up the allocation site by enabling `ANDES_TRACK_ALLOCS` alongside
poison (so the `at file:line` annotation is available), or run under
`cuda-gdb` and `cuda thread` to navigate to the offending kernel.

### Cost

- Per allocation: extra 64 B + Gallatin's chunk-size rounding pad. On a
  16-byte minimum tree this typically doubles the size of small
  allocations.
- Per `global_free`: a byte-by-byte scan of both red zones (slow but
  correct) and a body fill with `0xDF`.

## ANDES_TRACK_ALLOCS: valgrind for the GPU

A managed-memory open-addressing hash table records every live allocation:
key = pointer, value = `{size, file, line, seq}`. The table lives in host
RAM, accessible from device by paging — the GPU pays a PCIe round-trip per
write, which is fine for a debug tool.

Each `andes::global_malloc(N)` is sugar for
`andes::global_malloc(N, __builtin_FILE(), __builtin_LINE())` — call-site
capture happens via C++ default arguments, so there are no preprocessor
macros to collide with library symbols.

### Anatomy of a leak report

```
[andes/track] STATS: peak live = 464 allocations, 36960 bytes
[andes/track]        currently live = 268 allocations, 8904 bytes
[andes/track] sample of 8 individual leaks:
[andes/track]   leak: ptr=0x14… size=24 at /…/include/andes/core/flow.cuh:2540
[andes/track]   leak: ptr=0x14… size=40 at /…/include/andes/core/task_path.cuh:700
…
[andes/track] grouped by call site:
[andes/track]   site …/task_path.cuh:700  count=122  bytes=4904
[andes/track]   site …/flow.cuh:2540      count=121  bytes=2912
[andes/track]   site …/task_path.cuh:90   count=14   bytes=728
…
[andes/track] LEAK SUMMARY: 268 allocations, 8904 bytes (8 individual entries printed; rest grouped above)
```

Three sections, in priority order:

1. **STATS** — peak and currently-live counts. Useful for sizing pools
   ("how much memory did I actually need?") even when there are zero
   leaks.
2. **Sample of N individual leaks** — first `max_print` raw entries with
   `(ptr, size, file:line)`. Hand-sized for cuda-gdb debugging of a
   specific pointer.
3. **Grouped by call site** — the headline. Tens of thousands of identical
   leaks collapse to one line per `(file, line)` so you can scan for the
   offending malloc fast.

### When does the report run?

The report runs whenever `andes::free_global_allocator()` is called. If
your test or program forgets to call it, an `std::atexit` hook installed
by `init_alloc_tracker` runs the report on the way out as a safety net
(prefixed with `atexit:`).

### Trap on double-free / unknown free

`andes::global_free(p)` checks the tracker before delegating to Gallatin.
If `p` was never inserted, or was already freed, you get a fatal trap with
both endpoints of the bug:

```
[andes/track] FATAL: double-free of 0x14… (size 64)
   alloc site:   /…/foo.cu:42
   free site:    /…/bar.cu:99
```

### Free-site capture

The same `__builtin_FILE`/`__builtin_LINE` defaults apply to `global_free`.
On a double-free, the trap message names *both* the original allocation
site (read out of the tracker slot) and the offending free site.

## Snapshot / diff: bracketing a region of code

Sometimes you want "did `run_my_thing()` leak anything new?" rather than
"is the whole tracker clean?". The snapshot/diff API answers exactly
that:

```cpp
#include <andes/utils/alloc_tracker.cuh>

auto snap = andes::take_snapshot();
run_my_thing();
auto leaks_since = andes::diff_against(snap);
EXPECT_EQ(leaks_since, 0);
```

`take_snapshot()` returns a tiny `AllocSnapshot { uint64_t seq }` value —
just the current allocation sequence number. `diff_against(snap)` runs a
device kernel that walks the slot table and reports any live entry whose
`seq > snap.seq` — i.e. any allocation that happened *after* the snapshot
and is still live.

Sample output:

```
[andes/track]   diff leak: ptr=0x14… size=48 at /…/foo.cu:177 (seq=65)
[andes/track] DIFF: 5 new allocations, 240 bytes since snapshot (seq=57, current=65, 4 printed)
```

Why a sequence number and not a copy of live keys? Because Gallatin reuses
freed addresses. If you stored the address set at snapshot time, an
allocate–free–allocate sequence between snapshot and diff that landed at
the same address would silently masquerade as "in the snapshot." The
sequence number is per-allocation so each new alloc is distinguishable
from any prior one regardless of address.

### Common patterns

**Per-test leak check** (drop into a gtest fixture):

```cpp
class MyTest : public ::testing::Test {
protected:
    andes::AllocSnapshot snap;
    void SetUp() override    { snap = andes::take_snapshot(); }
    void TearDown() override { EXPECT_EQ(andes::diff_against(snap), 0); }
};
```

Each `TEST_F(MyTest, …)` is now bracketed: any allocation made during the
test body that survives past the test fails the assertion, with the file:line
of the unfreed `global_malloc` printed for you.

**Phase isolation**:

```cpp
auto a = andes::take_snapshot();
phase_one();
auto b = andes::take_snapshot();
phase_two();
fprintf(stderr, "phase 1 added: %llu allocations\n", andes::diff_against(a) - andes::diff_against(b));
fprintf(stderr, "phase 2 added: %llu allocations\n", andes::diff_against(b));
```

## Framework registry: by-design lifetimes

Andes' executor allocates `TaskPath`, `SubTaskPath`, and `DeviceFuture`
instances that, by design, live longer than any individual task. Without
help, the leak tracker would (correctly) flag them as never-freed.

The framework registry handles them: each such allocation registers itself
in a managed-memory list, and the list is drained:

- At the start of `TaskPath::copy_to_device()` (host-side flow building —
  outside any `launch_tasks()` timed region).
- Inside `andes::free_global_allocator()`.
- From the atexit handler if `free_global_allocator` was never called.

The drain runs a kernel that calls `global_free` on each registered
pointer. **Hot paths are unaffected**: registration is one `atomicAdd` at
allocation time; the drain itself happens between launch_tasks calls.

`DeviceFuture` allocations also have a `fw_slot` field that
`cleanup_future_holder` uses to claim the slot via atomic CAS before
freeing — so the eager-free path inside the flow and the registry drain
cannot double-free the same future.

If you write your own framework-level allocator (something that conceptually
"belongs to" the executor and outlives individual tasks), you can opt into
the same scheme:

```cpp
#include <andes/utils/framework_registry.cuh>

void* mem = andes::global_malloc(sizeof(MyMetadata));
// optionally store the slot for later eager-free coordination:
unsigned long long slot = andes::register_framework_alloc(mem);
// later, if you want to free eagerly:
if (andes::claim_framework_slot(mem, slot)) {
    andes::global_free(mem);
}
// otherwise the next host-side TaskPath alloc / free_global_allocator
// drain frees it for you.
```

## Putting it all together

The recommended debug build for tracking down a memory bug:

```bash
cmake .. -DCMAKE_BUILD_TYPE=Debug \
         -DANDES_DEBUG=ON \
         -DANDES_POISON=ON \
         -DANDES_TRACK_ALLOCS=ON \
         -DLINFO=ON
```

- `ANDES_DEBUG` enables `andes_assert` checks.
- `ANDES_POISON` traps on OOB and use-after-free.
- `ANDES_TRACK_ALLOCS` produces leak reports with file:line, supports
  snapshot/diff, traps on double-free and unknown-free.
- `LINFO` lets `cuda-gdb` walk back through the trap frame to your code.

Run the program; if a memory bug exists, you'll see one of:

- A poison-trap message (OOB write or use-after-free)
- A `[andes/track] FATAL: double-free / free of untracked pointer` message
- A leak report at shutdown showing exactly which call site allocated and
  never freed

For interactive debugging:

```bash
cuda-gdb ./your_program
(cuda-gdb) catch signal SIGTRAP
(cuda-gdb) run
# trap fires — `bt` walks back to the kernel and the line of code,
# `info args` and `print …` give you state at the moment of failure.
```

## Performance and memory budget

Both modes are debug-only. Their costs are intentional:

- **Poison**: every allocation pays the red-zone fill cost (a few hundred
  bytes byte-fill, or `_andes_fill_pattern` 8-byte at-a-time). Every free
  pays the validation cost (byte-fill scan of the red zones, then 0xDF
  fill of the body).
- **Track**: each allocation does one atomicCAS into managed memory + a
  few field stores. The entire tracker table lives in host RAM (paged in
  on-demand to the GPU), sized at init based on pool capacity. Cost scales
  with `pool_bytes / ANDES_TRACK_MIN_ALLOC * ANDES_TRACK_LOAD_FACTOR` —
  the init banner shown below reports the exact slot count and managed-RAM
  footprint for your build's settings.

If managed RAM is tight, raise `ANDES_TRACK_MIN_ALLOC` (assumes the
average allocation is at least that large; tracker shrinks proportionally)
or lower `ANDES_TRACK_LOAD_FACTOR` (closer to 1, more probing collisions).
The tracker prints its actual size and slot count at init:

```
[andes/track] allocation tracker: 16777216 slots, 0.62 GiB managed memory (+ 4096 site slots, 160 KiB)
```

## See Also

- [`debug/memory_safety_demo.cu`](https://github.com/SaltSystemsLab/andes/blob/main/debug/memory_safety_demo.cu) — a
  runnable program that exercises every detection path (OOB, UAF,
  double-free, leak, snapshot/diff) and prints the resulting traps.
- [Debugging and Assertions](debugging.md) — `andes_assert` and basic
  `cuda-gdb` workflow.
- [Architecture](architecture.md) — TaskPath / executor lifetimes, which
  motivate the framework registry design.
