# Andes Examples

Compilable examples demonstrating Andes flow system features.

## Building

From the build directory:
```bash
cmake .. -DANDES_EXAMPLES=ON
make
```

## Running Examples

All examples are in `build/examples/`:

### Basic Examples

- `simple_transform_chain` - Chain transform operations
- `filter_example` - Filter values with predicates
- `multi_value_operations` - Operations with multiple inputs/outputs
- `for_each_parallel` - Spawn parallel tasks dynamically
- `reduce_sum` - Parallel reduction with simplified API
- `aggregate_collect` - Collect values into vectors

### Advanced Examples

- `subflow_basic` - Nested asynchronous flows
- `while_loop_basic` - Loop until condition is false
- `assertions_example` - Runtime assertions for debugging

## Example Output

Each example prints its result and expected value:
```bash
./build/examples/simple_transform_chain
# Result: 86 (expected 86)
```

All examples return 0 on success, 1 on failure.
