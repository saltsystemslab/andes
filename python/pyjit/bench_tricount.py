#!/usr/bin/env python3
"""Port of andes_benchmarks/tests/src/andes_tricount_opt.cu.

Exact triangle counting: one task per directed edge (u<v) of an upper-triangular
CSR graph; count common neighbors w>v of u and v. Degree-ADAPTIVE like the .cu —
lopsided suffixes binary-search the shorter into the longer, balanced ones use a
linear sorted merge (bus-width picks the threshold; H200 wide-HBM -> mult=24).
flow: for_each(edges) -> transform(intersect) -> reduce(sum)."""
import random
import andes
import andes_pyjit as A

MULT = 24          # H200 GlobalMemoryBusWidth>=2048 -> merge-favoring threshold


def tri_adaptive(e, offsets, neighbors, edge_src, edge_dst):
    u = edge_src[e]
    v = edge_dst[e]
    i = offsets[u]
    while i < offsets[u + 1] and neighbors[i] <= v:
        i = i + 1
    us = i
    ue = offsets[u + 1]
    vs = offsets[v]
    ve = offsets[v + 1]
    lu = ue - us
    lv = ve - vs
    count = 0
    if lu > 0 and lv > 0:
        if min(lu, lv) * MULT < lu + lv:            # lopsided -> bsearch shorter into longer
            if lu <= lv:
                k = us
                while k < ue:
                    key = neighbors[k]
                    lo = vs
                    hi = ve
                    while lo < hi:
                        m = lo + ((hi - lo) >> 1)
                        val = neighbors[m]
                        if val < key:
                            lo = m + 1
                        elif val > key:
                            hi = m
                        else:
                            count = count + 1
                            break
                    k = k + 1
            else:
                k = vs
                while k < ve:
                    key = neighbors[k]
                    lo = us
                    hi = ue
                    while lo < hi:
                        m = lo + ((hi - lo) >> 1)
                        val = neighbors[m]
                        if val < key:
                            lo = m + 1
                        elif val > key:
                            hi = m
                        else:
                            count = count + 1
                            break
                    k = k + 1
        else:                                        # balanced -> linear merge
            a2 = us
            b2 = vs
            while a2 < ue and b2 < ve:
                a = neighbors[a2]
                b = neighbors[b2]
                if a == b:
                    count = count + 1
                    a2 = a2 + 1
                    b2 = b2 + 1
                elif a < b:
                    a2 = a2 + 1
                else:
                    b2 = b2 + 1
    return count


def tri_merge(e, offsets, neighbors, edge_src, edge_dst):
    u = edge_src[e]
    v = edge_dst[e]
    i = offsets[u]
    while i < offsets[u + 1] and neighbors[i] <= v:
        i = i + 1
    j = offsets[v]
    count = 0
    while i < offsets[u + 1] and j < offsets[v + 1]:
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


def gen_skewed(N, M, seed=42):
    random.seed(seed)
    adj = [set() for _ in range(N)]
    for _ in range(M):
        a = int(N * (random.random() ** 3))          # power-law hubs (moderated)
        b = random.randrange(N)
        if a != b:
            adj[min(a, b)].add(max(a, b))
    offsets, neighbors, es, ed = [0], [], [], []
    for u in range(N):
        for v in sorted(adj[u]):
            neighbors.append(v)
            es.append(u)
            ed.append(v)
        offsets.append(len(neighbors))
    return offsets, neighbors, es, ed


def cpu_tricount(offsets, neighbors, es, ed):
    total = 0
    for e in range(len(es)):
        u, v = es[e], ed[e]
        su = set(neighbors[offsets[u]:offsets[u + 1]])
        for w in neighbors[offsets[v]:offsets[v + 1]]:
            if w > v and w in su:
                total += 1
    return total


N, M = 20000, 200000
off, nbr, es, ed = gen_skewed(N, M)
maxdeg = max(off[i + 1] - off[i] for i in range(N))
print(f"tricount graph: N={N} edges={len(es)} max_degree={maxdeg}", flush=True)

expect = cpu_tricount(off, nbr, es, ed)
d = [A.device_array(off), A.device_array(nbr), A.device_array(es), A.device_array(ed)]


def time_body(name, body):
    A.for_each_reduce_p(len(es), body, arrays=d, reduce=andes.Sum)      # warmup
    best = 1e18
    for _ in range(5):
        r = A.for_each_reduce_p(len(es), body, arrays=d, reduce=andes.Sum)
        best = min(best, A.last_gpu_ms())
    print(f"tricount [{name}]: {r} triangles (expect {expect}) "
          f"[{'OK' if r == expect else 'FAIL'}]  {best:.2f} ms", flush=True)


time_body("merge", tri_merge)
time_body("adaptive", tri_adaptive)
