#!/usr/bin/env python3
"""Persistent device arrays: upload once, iterate on-device (no per-round re-upload).
Correctness + a persistent-vs-reupload timing comparison on SSSP."""
import collections
import random
import time
import andes_pyjit as A


def relax(e, es, ed, dist, changed):
    u = es[e]
    v = ed[e]
    nd = dist[u] + 1
    if nd < dist[v]:
        atomic_min(dist, v, nd)
        changed[0] = 1


def dot(i, x, y):
    return x[i] * y[i]


INF = 10**15


def sssp_persistent(N, es, ed):
    dev_es = A.device_array(es)
    dev_ed = A.device_array(ed)
    dev_dist = A.device_array([0 if i == 0 else INF for i in range(N)])
    dev_changed = A.device_array([1])
    it = 0
    while dev_changed.to_host()[0] and it < N + 2:
        dev_changed.upload([0])
        A.for_each_p(len(es), relax, arrays=[dev_es, dev_ed, dev_dist, dev_changed])
        it += 1
    return dev_dist.to_host(), it


def sssp_reupload(N, es, ed):
    dist = [0 if i == 0 else INF for i in range(N)]
    changed = [1]
    it = 0
    while changed[0] and it < N + 2:
        changed[0] = 0
        dist, changed = A.for_each(len(es), relax, arrays=[es, ed, dist, changed], mutable=[2, 3])
        it += 1
    return dist, it


def cpu_bfs(N, es, ed):
    adj = collections.defaultdict(list)
    for a, b in zip(es, ed):
        adj[a].append(b)
    d = [INF] * N
    d[0] = 0
    q = collections.deque([0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if d[u] + 1 < d[v]:
                d[v] = d[u] + 1
                q.append(v)
    return d


# (b) persistent float dot product
x = A.device_array([1.0, 2.0, 3.0, 4.0])
y = A.device_array([5.0, 6.0, 7.0, 8.0])
r = A.for_each_reduce_p(4, dot, arrays=[x, y], reduce=lambda a, b: a + b, dtype="float32")
print(f"[dot] persistent = {r}  (expect 70)  {'PASS' if abs(r - 70) < 1e-3 else 'FAIL'}", flush=True)

# SSSP correctness + timing on a random graph
random.seed(3)
N = 50000
M = 200000
es = [random.randrange(N) for _ in range(M)]
ed = [random.randrange(N) for _ in range(M)]

dp, itp = sssp_persistent(N, es, ed)
cpu = cpu_bfs(N, es, ed)
print(f"[sssp] persistent correct: {'PASS' if dp == cpu else 'FAIL'}  ({itp} iters)", flush=True)

t0 = time.perf_counter(); sssp_persistent(N, es, ed); tp = time.perf_counter() - t0
t0 = time.perf_counter(); dr, itr = sssp_reupload(N, es, ed); tr = time.perf_counter() - t0
print(f"[perf] SSSP N={N} M={M} ({itp} iters): persistent {tp*1000:.0f} ms | "
      f"re-upload {tr*1000:.0f} ms | speedup {tr/tp:.2f}x  "
      f"(re-upload correct: {'yes' if dr == cpu else 'NO'})", flush=True)
print("done")
