#!/usr/bin/env python3
"""Tricount from Python — the statement tier (loops + array indexing + multi-array).
Mirrors the Triton tricount kernel: per edge (u,v), merge-intersect the >v suffixes
of u's and v's sorted neighbor lists; sum over edges = triangle count."""
import os
import random
import andes_pyjit as A


def tri(e, offsets, neighbors, edge_src, edge_dst):
    u = edge_src[e]
    v = edge_dst[e]
    u_start = offsets[u]
    u_end = offsets[u + 1]
    v_start = offsets[v]
    v_end = offsets[v + 1]
    i = u_start
    while i < u_end and neighbors[i] <= v:
        i = i + 1
    count = 0
    j = v_start
    while i < u_end and j < v_end:
        a = neighbors[i]
        b = neighbors[j]
        if a == b:
            count = count + 1
            i = i + 1
            j = j + 1
        elif a < b:
            i = i + 1
        else:
            j = j + 1
    return count


def csr_from_edges(n, pairs):
    """Undirected edges -> upper-triangular CSR (neighbors v>u, sorted) + COO."""
    adj = {i: set() for i in range(n)}
    for (a, b) in pairs:
        if a != b:
            lo, hi = min(a, b), max(a, b)
            adj[lo].add(hi)
    offsets, neighbors, es, ed = [0], [], [], []
    for u in range(n):
        for v in sorted(adj[u]):
            neighbors.append(v); es.append(u); ed.append(v)
        offsets.append(len(neighbors))
    return offsets, neighbors, es, ed


def cpu_tricount(offsets, neighbors):
    total = 0
    for u in range(len(offsets) - 1):
        for i in range(offsets[u], offsets[u + 1]):
            v = neighbors[i]
            su = set(neighbors[offsets[u]:offsets[u + 1]])
            sv = set(neighbors[offsets[v]:offsets[v + 1]])
            total += len({w for w in su & sv if w > v})
    return total


def run(name, n, pairs):
    off, nbr, es, ed = csr_from_edges(n, pairs)
    exp = cpu_tricount(off, nbr)
    r = A.for_each_reduce(n=len(es), body=tri,
                          arrays=[off, nbr, es, ed], reduce=lambda a, b: a + b)
    print(f"{name}: triangles = {r}  (expect {exp})  {'PASS' if r == exp else 'FAIL'}", flush=True)


if os.environ.get("ANDES_PYJIT_DUMP"):
    print(A._codegen_kernel(tri, 4, lambda a, b: a + b, "sum"))
    raise SystemExit(0)

# K4: 4 triangles (hand-checked)
run("K4", 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])

# random graph for scale
random.seed(1)
N = 2000
pairs = [(random.randrange(N), random.randrange(N)) for _ in range(20000)]
run(f"random(N={N})", N, pairs)
print("done")
