# Advanced Patterns

Complex flow patterns and advanced techniques.

## Subflows

Execute nested flows asynchronously:

**See:** `examples/subflow_basic.cu`

```cpp
struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

// Define subflow
auto sub = flow(executor)
    .transform(AddOne{})
    .transform(MultiplyTwo{});

// Use in parent flow
auto parent = flow(executor)
    .subflow(sub)           // Executes asynchronously
    .transform(AddOne{});   // Waits for subflow completion

auto finalized = parent.finalize_with_result();
auto handle = finalized.submit(5);
executor->launch_tasks();

auto result = handle.get();  // 5 -> (5+1)*2 -> 12 -> 13
```

## While Loops

Loop until a condition returns false:

**See:** `examples/while_loop_basic.cu`

```cpp
struct Decrement {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x - 1);
    }
};

struct GreaterThanZero {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x > 0;
    }
};

// Loop body
auto loop_body = flow(executor).transform(Decrement{});

// Main flow with loop
auto main_flow = flow(executor)
    .while_loop(GreaterThanZero{}, loop_body);

auto finalized = main_flow.finalize_with_result();
auto handle = finalized.submit(5);
executor->launch_tasks();

auto result = handle.get();  // Loops: 5->4->3->2->1->0
```

## Multi-Argument While Loops

Loops can process multiple values:

```cpp
struct DecrementBoth {
    template<typename Context>
    __device__ CudaTuple<int, int> operator()(Context& ctx, int a, int b) const {
        return wrap(a - 1, b - 1);
    }
};

struct SumGreaterThanZero {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int a, int b) const {
        return (a + b) > 0;
    }
};

auto loop_body = flow(executor).transform(DecrementBoth{});

auto main_flow = flow(executor)
    .while_loop(SumGreaterThanZero{}, loop_body);

auto finalized = main_flow.finalize_with_result();
auto handle = finalized.submit(3, 2);
executor->launch_tasks();

auto result = handle.get();  // Loops until sum <= 0
```

## Nested While Loops

While loops can contain subflows with other while loops:

```cpp
// Inner loop
auto inner_body = flow(executor).transform(Decrement{});
auto inner_loop = flow(executor).while_loop(GreaterThanZero{}, inner_body);

// Outer loop body contains inner loop as subflow
struct ProcessResult {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x - 1);
    }
};

auto outer_body = flow(executor)
    .subflow(inner_loop)
    .transform(ProcessResult{});

auto main_flow = flow(executor)
    .while_loop(GreaterThanZero{}, outer_body);

auto finalized = main_flow.finalize_with_result();
auto handle = finalized.submit(3);
executor->launch_tasks();

auto result = handle.get();
```

## While Loop with Subflow

Combine while loops with subflows for complex patterns:

```cpp
struct MultiplyTwo {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x * 2);
    }
};

struct DecrementThree {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x - 3);
    }
};

struct LessThanFive {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x < 5;
    }
};

// Subflow
auto subflow_chain = flow(executor).transform(MultiplyTwo{});

// Loop body with subflow
auto loop_body = flow(executor)
    .subflow(subflow_chain)
    .transform(DecrementThree{});

auto main_flow = flow(executor)
    .while_loop(LessThanFive{}, loop_body);

auto finalized = main_flow.finalize_with_result();
auto handle = finalized.submit(4);
executor->launch_tasks();

auto result = handle.get();  // 4 < 5, loop runs: 4*2-3=5, exits
```

## 2D For Each

Multi-dimensional parallel spawning:

```cpp
struct Generate2D {
    template<typename Context>
    __device__ DIMS<2> operator()(Context& ctx, int n) const {
        return DIMS<2>(n, n);  // n×n grid
    }
};

struct Get2DIndex {
    template<typename Context>
    __device__ CudaTuple<int, int> operator()(Context& ctx, int start) const {
        auto coords = ctx.get_coords();
        return wrap(coords[0], coords[1]);
    }
};

auto flow1 = flow(executor)
    .for_each(Generate2D{})
    .transform(Get2DIndex{});

auto finalized = flow1.finalize();
finalized.submit(10);  // Spawns 10×10 = 100 tasks
executor->launch_tasks();
```

## Cooperative Groups with Tile

Use tiles for thread cooperation:

```cpp
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

struct TileSum {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        auto tile = ctx.get_tile_team();
        int sum = cg::reduce(tile, x, cg::plus<int>());
        return wrap(sum);
    }
};

auto flow1 = flow(executor)
    .transform(TileSum{})
    .tile<32>();  // 32 threads per tile

auto finalized = flow1.finalize_with_result();
auto handle = finalized.submit(1);
executor->launch_tasks();

auto result = handle.get();  // Sum across tile
```

## Complex Chaining

Combine multiple patterns:

```cpp
auto flow1 = flow(executor)
    .for_each(GenerateRange{})      // Spawn parallel tasks
    .transform(GetIndex{})          // Process each
    .filter(IsEven{})               // Keep only even
    .aggregate(PassThrough{})       // Collect into vector
    .transform(GetVectorSize{});    // Get count

auto finalized = flow1.finalize_with_result();
auto handle = finalized.submit(20);
executor->launch_tasks();

auto result = handle.get();  // Count of even numbers
```

## Next Steps

- Review [Flow Operators](../api/operators.md) for all available operations
- Check [Full API Reference](../doxygen/html/index.html) for implementation details
- See [Task Execution](../concepts/task-execution.md) for performance tips
