# Examples

Andes ships single-file, runnable examples in the repository's `examples/` directory. Each builds to a binary in `build/examples/` and prints its result next to the expected value, returning 0 on success.

The list of examples, grouped by operator and pattern, with build instructions, is maintained in one place: [`examples/README.md`](https://github.com/SaltSystemsLab/andes/blob/main/examples/README.md).

Good starting points:

- [`simple_transform_chain`](https://github.com/SaltSystemsLab/andes/blob/main/examples/simple_transform_chain.cu) — the minimal flow; walked through in the [Quick Start](../getting-started/quickstart.md).
- [`lambda_pipeline`](https://github.com/SaltSystemsLab/andes/blob/main/examples/lambda_pipeline.cu) — the same shape written with `__device__` lambdas.
- [`game_of_life`](https://github.com/SaltSystemsLab/andes/blob/main/examples/game_of_life.cu) — a whole simulation inside one `.wave()`.

Larger programs (N-Queens variants, Skynet) are in [`demos/`](https://github.com/SaltSystemsLab/andes/blob/main/demos/README.md).
