#!/usr/bin/env python3
"""(b) float typed-locals: dot product (float reduce).
(a) SSSP: unweighted shortest paths, host-iterated to convergence (mutating
for_each with atomic_min + a changed flag)."""
import collections
import andes_pyjit as A


# ── (b) float dot product ──────────────────────────────────────────────
def dot(i, x, y):
    return x[i] * y[i]


xs = [1.0, 2.0, 3.0, 4.0, 5.0]
ys = [5.0, 6.0, 7.0, 8.0, 9.0]
r = A.for_each_reduce(len(xs), dot, arrays=[xs, ys], reduce=lambda a, b: a + b, dtype="float32")
e = sum(a * b for a, b in zip(xs, ys))
print(f"[float] dot(x,y)  = {r}  (expect {e})  {'PASS' if abs(r - e) < 1e-3 else 'FAIL'}", flush=True)


# ── (a) SSSP (unweighted, Bellman-Ford relax iterated to convergence) ───
def relax(e, es, ed, dist, changed):
    u = es[e]
    v = ed[e]
    nd = dist[u] + 1
    if nd < dist[v]:
        atomic_min(dist, v, nd)
        changed[0] = 1


INF = 10**15
edges = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (1, 4)]
n_nodes = 5
es = [a for a, b in edges]
ed = [b for a, b in edges]
dist = [INF] * n_nodes
dist[0] = 0
changed = [1]
it = 0
while changed[0] and it < n_nodes + 2:
    changed[0] = 0
    dist, changed = A.for_each(len(es), relax, arrays=[es, ed, dist, changed], mutable=[2, 3])
    it += 1

# CPU BFS reference
adj = collections.defaultdict(list)
for a, b in edges:
    adj[a].append(b)
cpu = [INF] * n_nodes
cpu[0] = 0
q = collections.deque([0])
while q:
    u = q.popleft()
    for v in adj[u]:
        if cpu[u] + 1 < cpu[v]:
            cpu[v] = cpu[u] + 1
            q.append(v)

print(f"[sssp]  dist from 0 = {dist}  (expect {cpu})  converged in {it} iters  "
      f"{'PASS' if dist == cpu else 'FAIL'}", flush=True)
print("done")
