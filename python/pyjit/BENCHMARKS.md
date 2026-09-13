# andes_benchmarks → pyjit ports

The 12 canonical benchmarks from `andes_artifact/andes_benchmarks` (the
`cc_chart.csv` set), re-expressed as Python-JIT programs. Each `bench_<name>.py`
replicates the *algorithm and workload* of the matching
`andes_artifact/andes_benchmarks/tests/src/<name>.cu` and self-validates (against a
CPU reference or a known answer). Run them all with `python3 run_benchmarks.py`.

## Ported & GPU-validated (H200, sm_90)

| Benchmark | pyjit operator(s) | Validation |
|---|---|---|
| `bench_fibonacci` | `recurse` + cutoff coarsening (serial leaf) | fib(20..40) vs closed form |
| `bench_prime_sieve` | segmented sieve: `for_each_p` mark + `for_each_reduce_p` count | π(1e7)=664579, π(1e8)=5761455 |
| `bench_n_queens` | wavefront BFS via `frontier()` + register-stack leaf DFS | N=15 = 2279184 |
| `bench_tricount` | `for_each_reduce_p` (merge **and** degree-adaptive bsearch) | vs CPU triangle count |
| `bench_sssp` | BFS via `frontier()` + `atomic_cas` claim (packed state) | discovered/max-round vs CPU BFS |
| `bench_pagerank` | `wave()` iterations, thread-per-vertex, ping-pong buffers | top-1 + full vector vs CPU (maxdiff ~1e-10) |
| `bench_smith_waterman` | anti-diagonal wavefront via `wave()` (data-dependent width) | full matrix + max score vs CPU |
| `bench_miniweather` | 2D compressible-fluid stencil, 7 kernels as `for_each_p`, host RK3 | mass conservation |

Notes:
- These use the same algorithms as the `.cu` benchmarks. Some run at a reduced
  problem size where a CPU reference is used for correctness (smith_waterman,
  pagerank, miniweather); the operator structure and per-element logic match the
  originals.
- `bench_miniweather` is float32 at a reduced grid (the `.cu` is double @ 2000² with
  a bitwise ground-truth file); it validates the portable physics invariant (mass
  conservation) that the `.cu` also prints.

## Not ported — outside the restricted transpiler

These four depend on GPU machinery the Python→CUDA transpiler (scalar int/float
locals, arrays, if/while/for-range, the andes flow operators) cannot express:

| Benchmark | Why it doesn't map |
|---|---|
| `spgemm` | 16×16 shared-memory tiles + warp/tile cooperation (`__shfl`, `cg::reduce`, `atomicOr` bitmasks, on-device `global_malloc` of output tiles). |
| `karatsuba` | Device-side `KaratsubaNode` allocation with an atomic `children_done` counter driving a separate combine phase — no reducer; hand-rolled cross-task sync. |
| `mst` | Borůvka with a 4-value wave state `(n,m,phase,round)` phase machine (FINDMIN/MERGE/COMPRESS) + union-find (`atomicCAS` path-halving); pyjit's wave carries a single scalar. |
| `radix_tree` | 7-phase ANSV / Cartesian-tree pipeline: monotonic-stack scans, multi-level parallel prefix sums, grid-stride tiling across a dozen fused passes. |

Adding any of these would require new pyjit machinery (shared-memory tiles + warp
teams, device-side allocation, or multi-value wave/frontier state), not just a new
benchmark file.
