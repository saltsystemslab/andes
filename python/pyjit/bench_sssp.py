#!/usr/bin/env python3
"""Port of andes_benchmarks/tests/src/graph_sssp_frontier.cu.

Unweighted SSSP / BFS from a single source via the .frontier() operator (dynamic
double-buffered work queue, no per-task allocation). Each frontier entry owns an
edge range [start,end); for every unvisited neighbor it atomic-CAS-claims it with
the current round, and on success spills that vertex's out-edges into GRAIN-sized
child entries for round+1. found[v] records the BFS level. The (start,end,round)
entry is packed into one long long (the frontier state is a single value)."""
import collections
import random
import andes
import andes_pyjit as A

GRAIN = 16


def sssp(state, col, off, found):
    start = state & 0xFFFFFF
    end = (state >> 24) & 0xFFFFFF
    rnd = (state >> 48) & 0xFFFF
    i = start
    while i < end:
        nb = col[i]
        if found[nb] == -1:
            old = andes.atomic_cas(found, nb, -1, andes.i32(rnd))
            if old == -1:                       # this thread claimed nb
                ns = off[nb]
                ne = off[nb + 1]
                stride = ne - ns
                if stride > 0:
                    nt = (stride + GRAIN - 1) // GRAIN
                    base = andes.reserve(nt)
                    t = 0
                    while t < nt:
                        ts = ns + t * GRAIN
                        te = ts + GRAIN
                        if te > ne:
                            te = ne
                        child = ts | (te << 24) | ((rnd + 1) << 48)
                        andes.write(base + t, child)
                        t = t + 1
        i = i + 1
    andes.kill()
    return 0


def gen_graph(N, avg_deg, seed=7):
    random.seed(seed)
    adj = [set() for _ in range(N)]
    for i in range(N - 1):                       # chain guarantees connectivity
        adj[i].add(i + 1)
        adj[i + 1].add(i)
    for _ in range(N * avg_deg // 2):
        a = random.randrange(N)
        b = random.randrange(N)
        if a != b:
            adj[a].add(b)
            adj[b].add(a)
    off, col = [0], []
    for u in range(N):
        for v in sorted(adj[u]):
            col.append(v)
        off.append(len(col))
    return off, col


def cpu_bfs(off, col, src):
    n = len(off) - 1
    dist = [-1] * n
    dist[src] = 0
    q = collections.deque([src])
    mx = 0
    while q:
        u = q.popleft()
        for i in range(off[u], off[u + 1]):
            v = col[i]
            if dist[v] == -1:
                dist[v] = dist[u] + 1
                mx = max(mx, dist[v])
                q.append(v)
    return sum(1 for d in dist if d != -1), mx


N = 100000
off, col = gen_graph(N, 10)
print(f"sssp graph: N={N} edges={len(col)}", flush=True)
exp_disc, exp_mx = cpu_bfs(off, col, 0)

d_col = A.device_array(col, dtype="int64")
d_off = A.device_array(off, dtype="int64")
d_found = A.device_array([0 if v == 0 else -1 for v in range(N)], dtype="int32")
seed = off[0] | (off[1] << 24) | (1 << 48)          # source 0's edge range, round 1
cap = len(col) + N
andes.flow([d_col, d_off, d_found]).frontier(sssp, cap).run(seed=seed)

found = d_found.to_host()
disc = sum(1 for f in found if f != -1)
mx = max(found)
ok = (disc == exp_disc and mx == exp_mx)
print(f"sssp: discovered={disc}/{N} max_round={mx} (expect disc={exp_disc} max={exp_mx}) "
      f"[{'OK' if ok else 'FAIL'}]  {A.last_gpu_ms():.2f} ms", flush=True)
