# Quick Start

This guide walks you through creating your first Andes flow step-by-step.

## Step 1: Include Headers

```cpp
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>

using namespace andes;
using TestExecutor = Executor<GpuTaskBase*, TestContext>;
```

## Step 2: Define Operations

Operations are functors that transform data. They must:
- Accept `Context&` as first parameter
- Return `CudaTuple` using `wrap()`
- Be marked `__device__`

```cpp
struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};
```

## Step 3: Initialize Allocator

Andes uses the Gallatin allocator for device memory:

```cpp
int main() {
    // Initialize with 8GB pool, seed 42
    init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
```

## Step 4: Create Executor

The executor manages task queues and launches kernels:

```cpp
    // Parameters: n_queues, tasks_per_queue, blocks_in_pool, slots_per_block
    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
```

**Parameters:**
- `n_queues` - Number of task queues (3 is typical)
- `tasks_per_queue` - Max tasks per queue (100-1000)
- `blocks_in_pool` - Memory pool blocks (10-100)
- `slots_per_block` - Slots per block (64)

## Step 5: Build Flow

Chain operations using the fluent API:

```cpp
    auto my_flow = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyTwo{});
```

Operations are automatically fused into efficient kernels.

## Step 6: Finalize Flow

Prepare the flow for execution:

```cpp
    auto finalized = my_flow.finalize_with_result();
```

Use `finalize_with_result()` when you need the output, or `finalize()` for side-effects only.

## Step 7: Submit Input

Submit input data to create a task:

```cpp
    auto handle = finalized.submit(42);
```

This returns a handle to retrieve results later.

## Step 8: Execute

Launch GPU kernels:

```cpp
    executor->launch_tasks();
    cudaDeviceSynchronize();  // Wait for completion
```

**Important:** Always call `cudaDeviceSynchronize()` before accessing results.

## Step 9: Retrieve Results

Get the result from the handle:

```cpp
    auto result_tuple = handle.get();
    int result = result_tuple.template get<0>();  // (42+1)*2 = 86
    
    printf("Result: %d\n", result);
```

## Step 10: Cleanup

Free executor resources:

```cpp
    TestExecutor::free_on_device(executor);
    return 0;
}
```

## Complete Example

**See:** `examples/simple_transform_chain.cu`

```cpp
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>
#include <andes/core/task_executor.cuh>
#include <andes/utils/global_allocator.cuh>
#include <andes/testing/testContext.cuh>

using namespace andes;
using TestExecutor = Executor<GpuTaskBase*, TestContext>;

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

int main() {
    init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    TestExecutor* executor = TestExecutor::generate_on_device(3, 100, 10, 64);
    
    auto my_flow = flow(executor)
        .transform(AddOne{})
        .transform(MultiplyTwo{});
    
    auto finalized = my_flow.finalize_with_result();
    auto handle = finalized.submit(42);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    
    auto result_tuple = handle.get();
    int result = result_tuple.template get<0>();
    printf("Result: %d\n", result);
    
    TestExecutor::free_on_device(executor);
    return 0;
}
```

## Key Concepts

### Operations Return CudaTuple

All operations must return `CudaTuple` using `wrap()`:

```cpp
return wrap(x * 2);        // Single value
return wrap(x, y, z);      // Multiple values
```

### Operations Receive Unwrapped Arguments

Operations receive plain types, not tuples:

```cpp
struct AddTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b) const {
        return wrap(a + b);  // Receives int, int (not CudaTuple)
    }
};
```

### Automatic Fusion

Adjacent `transform()` and `filter()` operations fuse into single kernels:

```cpp
auto fused = flow(executor)
    .transform(AddOne{})      // \
    .filter(IsEven{})         //  } Fused into one kernel
    .transform(MultiplyTwo{}); // /
```

## Next Steps

- Learn about [Flow System concepts](../concepts/flow-system.md)
- Explore [Flow Operators](../api/operators.md)
- See more [Examples](../examples/basic.md)
