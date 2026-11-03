# Debugging and Assertions

Andes provides runtime assertions for validating GPU code and integrates with `cuda-gdb` for interactive debugging.

## Andes Assertions

Use `andes_assert` to check conditions on the device:

```cpp
#include <andes/utils/andes_assert.cuh>

struct ValidateInput {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        andes_assert(x >= 0, "Input ", x, " must be non-negative\n");
        andes_assert(x < 1000, "Input must be less than 1000\n");
        return wrap(x * 2);
    }
};
```

When an assertion fails, Andes prints the file, line number, and your message, then terminates the kernel.

## Enabling Assertions

Build with debug mode:

```bash
cmake .. -DANDES_DEBUG=ON
make
```

- **Debug builds** (`-DANDES_DEBUG=ON`): Assertions are active with minimal overhead.
- **Release builds**: Assertions are compiled out entirely — zero runtime cost.

The same macro is used inside the framework itself (allocator null-checks, cascade invariants, queue corruption guards). If you hit a CUDA "illegal memory access" with no obvious cause, rebuild with `-DANDES_DEBUG=ON` and re-run — internal asserts will usually surface the failing condition with a clear file:line panic.

## Debugging with cuda-gdb

Andes assertions trigger a trap instruction, which `cuda-gdb` catches automatically:

```bash
cuda-gdb ./your_program
(cuda-gdb) run
```

When an assertion fails:

```
Thread 1 received signal SIGTRAP, Trace/breakpoint trap.
[Switching focus to CUDA kernel 1, grid -8, block (0,0,0), thread (0,0,0)]
0x00001553124638d0 in andes::print_andes_assertion (...)
    at andes/include/andes/utils/andes_assert.cuh:167
167         asm volatile("trap;");
```

Navigate the stack to inspect the failure:

```
(cuda-gdb) up
#1  CheckOdd::operator() (...) at examples/assertions_example.cu:24
24      andes_assert(x % 2 == 1, "Value ", x, " should be odd!\n");

(cuda-gdb) print x
$1 = 84

(cuda-gdb) cuda thread
thread (0,0,0) in block (0,0,0) in kernel 1

(cuda-gdb) cuda kernel
kernel 1: "process_tasks_kernel<...>"   (or a typed_* kernel, depending on the stage)

(cuda-gdb) print ctx.get_task_id()
$2 = 0

(cuda-gdb) print ctx.get_block_rank()
$3 = 0

(cuda-gdb) print ctx.get_coords()
$4 = {dims = {0}}
```

This gives you:

- The exact line where the assertion failed
- Variable values at the failure point
- Thread and block coordinates
- The full call stack through the executor

**Context methods available in the debugger** (see [Flow System — Context](flow-system.md#context)):

- `ctx.get_task_id()` — Logical task id (thread id within the for_each / recurse fan-out)
- `ctx.get_coords()` — Multi-dimensional coordinates
- `ctx.get_block_rank()` — Rank within the block (0 to block_size-1)
- `ctx.template get_tile_team<N>()` — Sub-block tile of N threads partitioned off the block team

## Best Practices

**Use assertions for:**

- Validating input ranges and preconditions
- Checking array bounds in device code
- Debugging complex flow interactions
- Catching unexpected states during development

**Avoid assertions for:**

- Conditions that should be handled gracefully at runtime
- Hot paths in production code (use debug builds for assertion-heavy testing)

## See Also

- [Memory Safety](memory-safety.md) — Red zones (`ANDES_POISON`) and a
  valgrind-style leak tracker (`ANDES_TRACK_ALLOCS`) for catching
  out-of-bounds writes, use-after-free, double-free, and leaks that
  ordinary `compute-sanitizer` misses inside Gallatin's pool.
- [Example: assertions_example.cu](https://github.com/SaltSystemsLab/andes/blob/main/examples/assertions_example.cu)
- [Demo: memory_safety_demo.cu](https://github.com/SaltSystemsLab/andes/blob/main/debug/memory_safety_demo.cu) —
  exercises every memory-safety detection path with intentional bugs.
- [Installation Guide](../getting-started/installation.md) — Debug build instructions
- [Performance Stats](stats.md) — Non-intrusive execution monitoring
