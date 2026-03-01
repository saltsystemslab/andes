# Debugging and Assertions

Andes provides runtime assertions for debugging GPU code.

## Andes Assertions

Use `andes_assert` to validate conditions on device:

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

## How It Works

`andes_assert` checks conditions at runtime on the GPU:

- **When enabled** (`-DANDES_DEBUG=ON`): Prints error message and terminates kernel
- **When disabled** (Release builds): Compiled out completely (zero overhead)

## Enabling Assertions

Build with debug mode:

```bash
cmake .. -DANDES_DEBUG=ON
make
```

## Assertion Output

When an assertion fails, Andes provides detailed information:

```
Assertion failed in file /path/to/file.cu at line 15: Value -2 must be non-negative
```

The assertion message includes:
- File name and line number
- Custom message with variable values
- Automatic kernel termination

## Debugging with cuda-gdb

Andes assertions integrate with cuda-gdb for interactive debugging:

```bash
cuda-gdb ./your_program
(cuda-gdb) run
```

When an assertion fails, cuda-gdb automatically stops at the assertion:

```
Thread 1 received signal SIGTRAP, Trace/breakpoint trap.
[Switching focus to CUDA kernel 1, grid -8, block (0,0,0), thread (0,0,0)]
0x00001553124638d0 in andes::print_andes_assertion (...)
    at andes/include/andes/utils/andes_assert.cuh:167
167         asm volatile("trap;");
```

Navigate the stack to see the failing code:

```
(cuda-gdb) up
#1  CheckOdd::operator() (...) at examples/assertions_example.cu:15
24      andes_assert(x >= 0, "Input ", x, " must be non-negative\n");

(cuda-gdb) print x
$1 = -2

(cuda-gdb) cuda thread
thread (0,0,0) in block (0,0,0) in kernel 1

(cuda-gdb) cuda kernel
kernel 1: "task_executor_kernel"
```

This shows:
- Exact line where assertion failed
- Variable values at failure point
- Thread and block coordinates
- Full call stack


## Best Practices

**Use assertions for:**

- Validating input ranges
- Checking array bounds
- Verifying preconditions
- Debugging complex flows

**Don't use assertions for:**

- Conditions that should be handled gracefully

## Debugging with cuda-gdb

Andes assertions integrate with cuda-gdb for interactive debugging:

```bash
cuda-gdb ./your_program
(cuda-gdb) run
```

When an assertion fails, cuda-gdb automatically stops at the assertion:

```
Thread 1 received signal SIGTRAP, Trace/breakpoint trap.
[Switching focus to CUDA kernel 1, grid -8, block (0,0,0), thread (0,0,0)]
0x00001553124638d0 in andes::print_andes_assertion (...)
    at andes/include/andes/utils/andes_assert.cuh:167
167         asm volatile("trap;");
```

Navigate the stack to see the failing code:

```
(cuda-gdb) up
#1  CheckOdd::operator() (...) at examples/assertions_example.cu:24
24      andes_assert(x % 2 == 1, "Value ", x, " should be odd!\n");

(cuda-gdb) print x
$1 = 84

(cuda-gdb) cuda thread
thread (0,0,0) in block (0,0,0) in kernel 1

(cuda-gdb) cuda kernel
kernel 1: "task_executor_kernel"

(cuda-gdb) print ctx.get_tid()
$2 = 0

(cuda-gdb) print ctx.get_block_id()
$3 = 0

(cuda-gdb) print ctx.get_coords()
$4 = {dims = {0}}
```

**Context methods** (see [Flow System - Context](flow-system.md#context) for full list):
- `ctx.get_tid()` - Thread ID
- `ctx.get_coords()` - Coordinates
- `ctx.get_block_id()` - Block ID
- `ctx.get_tile_id()` - Tile ID

This shows:
- Exact line where assertion failed
- Variable values at failure point
- Thread and block coordinates
- Task execution context
- Full call stack

## Performance Impact

- **Debug builds**: Minimal overhead (simple condition check)
- **Release builds**: Zero overhead (assertions removed by preprocessor)

## See Also

- [Example: assertions_example.cu](../../examples/assertions_example.cu)
- [Installation Guide](../getting-started/installation.md) - Debug build instructions
