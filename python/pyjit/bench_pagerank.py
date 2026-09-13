"""Port of andes_benchmarks/tests/src/graph_pagerank_wave_lambda.cu.

Iterative PageRank (damping 0.85) as a self-relaunching .wave(): each generation
is one iteration, thread-per-vertex, computing new_rank[v] = (1-d)/N + d * sum over
in-neighbors u of rank[u]/outdeg[u]. Two rank buffers ping-pong by iteration
parity (Jacobi update). The selector advances the iteration and stops after K.
(The .cu adds a degree-adaptive warp-per-vertex path + epsilon early-stop; this is
the thread-per-vertex core at a fixed iteration count.)"""
import random
import andes
import andes_pyjit as A

N = 5000
DAMP = 0.85
K = 50            # iterations (waves)


def pr(gen, rows, cols, inv_deg, ra, rb):
    v = andes.tid()
    start = rows[v]
    end = rows[v + 1]
    if (gen & 1) == 0:                 # even: read ra, write rb
        s = 0.0
        i = start
        while i < end:
            u = cols[i]
            s = s + ra[u] * inv_deg[u]
            i = i + 1
        rb[v] = (1.0 - DAMP) / N + DAMP * s
    else:                              # odd: read rb, write ra
        s = 0.0
        i = start
        while i < end:
            u = cols[i]
            s = s + rb[u] * inv_deg[u]
            i = i + 1
        ra[v] = (1.0 - DAMP) / N + DAMP * s


def build(N, E, seed=3):
    random.seed(seed)
    out_adj = [[] for _ in range(N)]
    for _ in range(E):
        u = random.randrange(N)
        v = random.randrange(N)
        if u != v:
            out_adj[u].append(v)
    outdeg = [len(out_adj[u]) for u in range(N)]
    in_adj = [[] for _ in range(N)]
    for u in range(N):
        for v in out_adj[u]:
            in_adj[v].append(u)
    rows, cols = [0], []
    for v in range(N):
        cols.extend(in_adj[v])
        rows.append(len(cols))
    inv_deg = [1.0 / max(outdeg[u], 1) for u in range(N)]
    return rows, cols, inv_deg


def cpu_pr(rows, cols, inv_deg):
    r = [1.0 / N] * N
    for _ in range(K):
        nr = [0.0] * N
        for v in range(N):
            s = 0.0
            for i in range(rows[v], rows[v + 1]):
                s += r[cols[i]] * inv_deg[cols[i]]
            nr[v] = (1.0 - DAMP) / N + DAMP * s
        r = nr
    return r


rows, cols, inv_deg = build(N, 25000)
print(f"pagerank graph: N={N} in-edges={len(cols)} iters={K}", flush=True)
ref = cpu_pr(rows, cols, inv_deg)

d_rows = A.device_array(rows, dtype="int64")
d_cols = A.device_array(cols, dtype="int64")
d_inv = A.device_array(inv_deg, dtype="float32")
d_ra = A.device_array([1.0 / N] * N, dtype="float32")
d_rb = A.device_array([1.0 / N] * N, dtype="float32")
andes.flow([d_rows, d_cols, d_inv, d_ra, d_rb]).wave(pr, N, K).run()

final = d_ra.to_host() if K % 2 == 0 else d_rb.to_host()   # even K -> last write is ra
gpu_top = max(range(N), key=lambda v: final[v])
cpu_top = max(range(N), key=lambda v: ref[v])
maxdiff = max(abs(final[v] - ref[v]) for v in range(N))
ok = (gpu_top == cpu_top and maxdiff < 1e-5)
print(f"pagerank: top1 gpu=v{gpu_top}({final[gpu_top]:.6f}) cpu=v{cpu_top}({ref[cpu_top]:.6f}) "
      f"maxdiff={maxdiff:.2e} [{'OK' if ok else 'FAIL'}]  {A.last_gpu_ms():.2f} ms", flush=True)
