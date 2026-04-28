# Flow Operators

Complete reference for all flow operators in Andes.

## transform()

Apply a function to transform each input value.

**Signature:**
```cpp
template<typename Func>
auto transform(Func func)
```

**Returns:** `CudaTuple` (use `wrap()` helper)

**Fusable:** Yes

**Example:**
```cpp
struct AddOne {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x + 1);
    }
};

auto flow1 = flow(executor).transform(AddOne{});
```

**Multi-value output:**
```cpp
struct SplitValue {
    template<typename Context>
    __device__ CudaTuple<int, float> operator()(Context& ctx, int x) const {
        return wrap(x, x * 2.0f);
    }
};
```

---

## filter()

Keep only elements that match a condition.

**Signature:**
```cpp
template<typename Func>
auto filter(Func func)
```

**Returns:** `bool`

**Fusable:** Yes

**Example:**
```cpp
struct IsEven {
    template<typename Context>
    __device__ bool operator()(Context& ctx, int x) const {
        return x % 2 == 0;
    }
};

auto flow1 = flow(executor)
    .transform(AddOne{})
    .filter(IsEven{});
```

---

## reduce()

Parallel reduction to combine multiple values into one.

**Signature:**
```cpp
template<typename ReducerType>
auto reduce(ReducerType reducer)
```

**Fusable:** No

**Simplified API (Recommended):**

Use `ReducerWrapper` to automatically handle boilerplate:

```cpp
#include <andes/operations/reducer_wrapper.cuh>

struct SimpleSumReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicAdd(acc, value);
    }
    
    __device__ static int get_default() {
        return 0;
    }
};

auto flow1 = flow(executor)
    .for_each(GenerateNumbers{})
    .reduce(ReducerWrapper<SimpleSumReducer>{});
```

**Other reducer examples:**

Min reducer:
```cpp
struct MinReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicMin(acc, value);
    }
    
    __device__ static int get_default() {
        return INT_MAX;
    }
};
```

Max reducer:
```cpp
struct MaxReducer {
    __device__ int accumulate(int* acc, int value) {
        return atomicMax(acc, value);
    }
    
    __device__ static int get_default() {
        return INT_MIN;
    }
};
```

**Full API (Advanced):**

For custom finalization logic, implement the full reducer interface:

```cpp
struct CustomReducer {
    int sum = 0;
    bool finalized = false;
    
    template<typename Context>
    __device__ int operator()(Context& ctx, int value) {
        return atomicAdd(&sum, value);
    }
    
    __device__ int get_result() const {
        return sum;
    }
    
    __device__ static int default_value() {
        return 0;
    }
    
    __device__ bool try_finalize() {
        unsigned int old = atomicCAS((unsigned int*)&finalized, 0, 1);
        return (old == 0);
    }
};

auto flow1 = flow(executor)
    .for_each(GenerateNumbers{})
    .reduce(CustomReducer{});
```

---

## for_each()

Spawn parallel tasks with dynamic dimensions.

**Signature:**
```cpp
template<typename Func>
auto for_each(Func func)
```

**Returns:** `DIMS<N>(...)` to specify dimensions

**Fusable:** No

**Example:**
```cpp
struct GenerateRange {
    template<typename Context>
    __device__ DIMS<1> operator()(Context& ctx, int n) const {
        return DIMS<1>(n);  // Spawn n tasks
    }
};

struct ProcessIndex {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int start) const {
        auto coords = ctx.get_coords();
        return wrap(start + coords[0]);
    }
};

auto flow1 = flow(executor)
    .for_each(GenerateRange{})
    .transform(ProcessIndex{});
```

**Multi-dimensional:**
```cpp
struct Generate2D {
    template<typename Context>
    __device__ DIMS<2> operator()(Context& ctx, int n) const {
        return DIMS<2>(n, n);  // n×n grid
    }
};
```

---

## aggregate()

Collect multiple values into a ConcurrentVector (created automatically).

**Signature:**
```cpp
template<typename Func>
auto aggregate(Func aggregator)
```

**Fusable:** No

**Example:**
```cpp
struct PassThrough {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        return wrap(x);
    }
};

struct PrintVectorSize {
    template<typename Context, typename Vector>
    __device__ CudaTuple<> operator()(Context& ctx, Vector* vec) const {
        printf("Vector size: %lu\n", vec->get_size());
        return wrap();
    }
};

auto flow1 = flow(executor)
    .transform(PassThrough{})
    .aggregate(PassThrough{})      // Collects into auto-created vector
    .transform(PrintVectorSize{}); // Receives vector pointer
```

---

## subflow()

Execute another flow asynchronously as a nested operation.

**Signature:**
```cpp
template<typename SubFlowType>
auto subflow(SubFlowType sub)
```

**Fusable:** No

**Example:**
```cpp
auto sub = flow(executor)
    .transform(AddOne{})
    .transform(MultiplyTwo{});

struct CaptureResult {
    int* result_ptr;
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        *result_ptr = x;
        return wrap(x);
    }
};

auto parent = flow(executor)
    .subflow(sub)  // Returns future
    .transform(CaptureResult{d_result});

auto finalized = parent.finalize();
finalized.submit(5);  // Input: 5 -> (5+1)*2 = 12
```

---

## while_loop()

Loop until a condition returns false.

**Signature:**
```cpp
template<typename ConditionFunc, typename BodyFlow>
auto while_loop(ConditionFunc condition, BodyFlow body)
```

**Fusable:** No

**Example:**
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

auto loop_body = flow(executor).transform(Decrement{});

auto main_flow = flow(executor)
    .while_loop(GreaterThanZero{}, loop_body);

auto finalized = main_flow.finalize();
finalized.submit(5);  // Loops: 5->4->3->2->1->0
```

---

## block<N>()

Set the number of threads per block.

**Signature:**
```cpp
template<uint32_t BlockSize>
auto block()
```

**Example:**
```cpp
auto flow1 = flow(executor)
    .transform(MyOp{})
    .block<256>();  // 256 threads per block
```

---

## block_range<Min, Max>()

Mark an operation as tunable for the [autotuner](../autotuning.md). At compile time, the block size is resolved from an override macro or defaults to `Min`.

**Signature:**
```cpp
template<uint32_t Min, uint32_t Max>
auto block_range()
```

Both flow-method and op-builder styles work:

```cpp
// Flow method — applies to the preceding operation
auto flow1 = flow(executor)
    .transform(MyOp{}).block_range<1, 256>();

// Op builder — applies to the wrapped operation
auto flow2 = flow(executor)
    .reduce(op(ReducerWrapper<SumReducer>{}).block_range<1, 256>());
```

`Max` is capped at `ExecutorBlockSize` (default 256). A `static_assert` fires if exceeded.

---

## device_subflow()

Construct and launch a flow entirely on the device. The functor runs on the GPU, builds a flow, submits it, and returns a `DeviceFuture*`. The next operation receives the unwrapped result.

**Signature:**
```cpp
template<typename F>
auto device_subflow(F func)
```

**Fusable:** No

**Returns:** The functor must return `DeviceFuture<ResultTypes...>*` with an explicit return type (not `auto`).

**Example:**
```cpp
struct SpawnWork {
    template<typename Context>
    __device__ DeviceFuture<int>* operator()(Context& ctx, int x) const {
        auto sub = flow(ctx.executor).transform(AddOne{});
        auto fin = sub.device_finalize();
        auto* future = decltype(fin)::template make_future<int>();
        fin.submit_with_future(ctx.round, future, x);
        return future;
    }
};

auto flow1 = flow(executor)
    .device_subflow(SpawnWork{})
    .transform(UseResult{});  // receives int
```

See [Device Flows](../concepts/device-flows.md) for the full guide.

---

## tile<N>()

Set tile size for cooperative groups.

**Signature:**
```cpp
template<uint32_t TileSize>
auto tile()
```

**Example:**
```cpp
struct TileSum {
    template<typename Context>
    __device__ CudaTuple<int> operator()(Context& ctx, int x) const {
        auto tile = ctx.get_tile_team();
        int sum = cooperative_groups::reduce(tile, x, cg::plus<int>());
        return wrap(sum);
    }
};

auto flow1 = flow(executor)
    .transform(TileSum{})
    .tile<32>();  // 32 threads per tile
```

---

## finalize()

Prepare flow for execution without result retrieval.

**Example:**
```cpp
auto finalized = my_flow.finalize();
finalized.submit(42);
executor->launch_tasks();
```

---

## finalize_with_result()

Prepare flow for execution with result retrieval.

**Example:**
```cpp
auto finalized = my_flow.finalize_with_result();
auto handle = finalized.submit(42);
executor->launch_tasks();

auto result_tuple = handle.get();  // Returns CudaTuple
int result = result_tuple.template get<0>();
```

---

## Next Steps

- See [Basic Examples](../examples/basic.md) for usage patterns
- Check [Advanced Patterns](../examples/advanced.md) for complex flows
- View [Full API Reference](../doxygen/html/index.html) for implementation details
