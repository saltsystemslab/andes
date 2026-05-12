# Andes Demos

Larger, multi-file programs that exercise Andes on real algorithms. These are heavier than `examples/` — they're meant to demonstrate idiomatic Andes for non-toy problems and serve as starting points for benchmarking.

Each demo builds to a binary in `build/demos/`.

## Building

Demos are part of the default CMake build:

```bash
mkdir -p build && cd build
cmake ..
cmake --build . --parallel
```

To build a single demo:

```bash
cmake --build . --target n_queens_wavefront
./demos/n_queens_wavefront
```

## Demos

### Tutorials & toy benchmarks

| Demo | What it shows |
|---|---|
| `skynet.cu` | Recursive fan-out tree: each task spawns 10 children. Small but illustrates how `for_each` + reduce compose across many rounds. |
| `skynet_full_fanout.cu` | Same shape, but a 10M-wide single fan-out. The hero example for "Andes scales to many tasks per launch." |
| `autotune_demo.cu` | Spawn 10M tasks → heavy transform → light filter → reduce, with `.block_range<...>()` annotations so `scripts/autotune.py` can sweep block sizes. The canonical autotuner target. |

### N-Queens (four strategies)

Four different ways to solve N-Queens on Andes. All produce the same answer; they exist to compare expressive styles and performance characteristics.

| Demo | Strategy |
|---|---|
| `n_queens.cu` | Baseline recursive descent over `int8_t[N]` board state. Easiest to read. |
| `n_queens_bitboard.cu` | Same algorithm, but board state packed into three bitfields (column / left-diagonal / right-diagonal). Uses inline PTX `lop3.b32` for the validity mask — much smaller per-task footprint. |
| `n_queens_board.cu` | Bitboard + CudaSTF-style optimizations: pre-filtered `for_each` and 3-level early-leaf shortcut. |
| `n_queens_frontier.cu` | Frontier-based search — each round expands one board into its valid columns via `atomicAdd` into the next frontier buffer. |
| `n_queens_wavefront.cu` | Ping-pong frontier variant — `close()` boundary between rounds explicitly synchronizes the wavefront. |

### Graph & search

| Demo | What it shows |
|---|---|
| `mst_multiphase_wave.cu` | Borůvka minimum spanning tree using the `multi_wave()` operator. Four phases (reset → find-min → merge → compress) run as a single composed flow. Argparse-driven; takes a graph file. |
| `anns_beam_search.cu` | Approximate nearest-neighbor search via beam search over a directed graph, sized for the GIST-960 dataset. Shares helpers with `anns_common.cuh`. Demonstrates cooperative-group tile work inside a flow stage. |

### Shared headers

| File | Purpose |
|---|---|
| `anns_common.cuh` | Includes + namespace aliases shared between ANNS demos. Not a standalone target. |

## Notes

- Demos that read input data (e.g. `mst_multiphase_wave`, `anns_jasper`) expect dataset paths on the command line; run `--help` for usage.
- These programs run on the GPU you build for. Use `-DGPU_ARCHS=<arch>` if autodetect picks wrong.
- For benchmarking, build with `cmake --preset release-profile` so `-lineinfo` is on and ptxas reports register usage.
