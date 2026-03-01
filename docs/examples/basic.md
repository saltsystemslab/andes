# Basic Examples

Simple examples to get started with Andes flows.

## Simple Transform Chain

Transform operations that are automatically fused:

**See:** `examples/simple_transform_chain.cu`

```cpp
#include <andes/core/flow.cuh>
#include <andes/core/finalized_flow.cuh>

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

// Build and execute
auto my_flow = flow(executor)
    .transform(AddOne{})
    .transform(MultiplyTwo{});

auto finalized = my_flow.finalize_with_result();
auto handle = finalized.submit(42);
executor->launch_tasks();

auto result_tuple = handle.get();
int result = result_tuple.template get<0>();  // (42+1)*2 = 86
```

## Filter Example

Keep only values that match a condition:

**See:** `examples/filter_example.cu`

```cpp
struct IsEven {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x % 2 == 0;
    }
};

auto flow1 = flow(executor)
    .transform(AddOne{})
    .filter(IsEven{})
    .transform(MultiplyTwo{});

auto finalized = flow1.finalize_with_result();
auto handle = finalized.submit(5);
executor->launch_tasks();

auto result = handle.get();  // 5 -> 6 (even, passes) -> 12
```

## Multi-Value Operations

Operations can return multiple values:

**See:** `examples/multi_value_operations.cu`

```cpp
struct SplitValue {
    template<typename Context>
    __device__ CudaTuple<int, int> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2);
    }
};

struct AddPair {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int a, int b) const {
        return wrap(a + b);  // Receives unwrapped arguments
    }
};

auto flow1 = flow(executor)
    .transform(SplitValue{})  // Returns (x, x*2)
    .transform(AddPair{});    // Receives two ints, returns sum

auto finalized = flow1.finalize_with_result();
auto handle = finalized.submit(5);
executor->launch_tasks();

auto result = handle.get();  // 5 -> (5, 10) -> 15
```

## For Each - Parallel Spawning

Generate multiple parallel tasks:

**See:** `examples/for_each_parallel.cu`

```cpp
struct GenerateRange {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int n) const {
        return DIMS<1>(n);  // Spawn n tasks
    }
};

struct GetIndex {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int start) const {
        auto coords = ctx.get_coords();
        return wrap(start + coords[0]);
    }
};

auto flow1 = flow(executor)
    .for_each(GenerateRange{})
    .transform(GetIndex{});

auto finalized = flow1.finalize();
finalized.submit(10);  // Spawns 10 tasks with indices 10-19
executor->launch_tasks();
```

## Reduce - Parallel Sum

Combine multiple values into one:

**See:** `examples/reduce_sum.cu`

```cpp
#include <andes/operations/reducer_wrapper.cuh>

struct SumReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    
    __device__ static int get_default() {
        return 0;
    }
};

auto flow1 = flow(executor)
    .for_each(GenerateRange{})
    .transform(GetIndex{})
    .reduce(ReducerWrapper<SumReducer>{});

auto finalized = flow1.finalize_with_result();
auto handle = finalized.submit(10);
executor->launch_tasks();

auto result = handle.get();  // Sum of 10-19
```

## Aggregate - Collect Values

Collect values into a vector:

**See:** `examples/aggregate_collect.cu`

```cpp
struct PassThrough {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

struct GetVectorSize {
    template<typename Context, typename Vector>
    __device__ CudaTuple<uint64_t> operator()(Context& ctx, Vector* vec) const {
        return wrap(vec->get_size());
    }
};

auto flow1 = flow(executor)
    .for_each(GenerateRange{})
    .transform(GetIndex{})
    .aggregate(PassThrough{})      // Collects into vector
    .transform(GetVectorSize{});   // Returns size

auto finalized = flow1.finalize_with_result();
auto handle = finalized.submit(10);
executor->launch_tasks();

auto result = handle.get();  // Number of collected values
```

## Next Steps

- Explore [Advanced Patterns](advanced.md) for complex flows
- See [Flow Operators](../api/operators.md) for complete reference
- Check [Full API](../doxygen/html/index.html) for implementation details
