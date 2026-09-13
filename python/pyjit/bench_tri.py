#!/usr/bin/env python3
"""Head-to-head on a SKEWED (power-law) graph: Python-JIT merge vs Python-JIT
adaptive (the benchmark's bsearch optimization, expressed in Python) vs the
hand-written C++ of both. On skewed data adaptive >> merge, so this shows the
Python DSL can express the TUNED algorithm and match the hand-written version."""
import random
import struct
import time
import andes_pyjit as A


def tri(e, offsets, neighbors, edge_src, edge_dst):        # merge
    u = edge_src[e]
    v = edge_dst[e]
    i = offsets[u]
    while i < offsets[u + 1] and neighbors[i] <= v:
        i = i + 1
    count = 0
    j = offsets[v]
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


def tri_adaptive(e, offsets, neighbors, edge_src, edge_dst):   # adaptive (bsearch shorter suffix)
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
        if min(lu, lv) * 8 < lu + lv:            # lopsided -> bsearch shorter into longer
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
        else:                                     # balanced -> merge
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


def gen_skewed(N, M, seed=42):
    random.seed(seed)
    adj = [set() for _ in range(N)]
    for _ in range(M):
        a = int(N * (random.random() ** 4))       # skew sources toward hubs
        b = random.randrange(N)
        if a != b:
            adj[min(a, b)].add(max(a, b))
    offsets, neighbors, es, ed = [0], [], [], []
    for u in range(N):
        for v in sorted(adj[u]):
            neighbors.append(v); es.append(u); ed.append(v)
        offsets.append(len(neighbors))
    return offsets, neighbors, es, ed


def wr(fn, arr):
    with open(fn, "wb") as f:
        f.write(struct.pack("<q", len(arr)))
        f.write(struct.pack("<%dq" % len(arr), *arr))


def time_body(name, body, ne, arrs):
    A.for_each_reduce_p(ne, body, arrays=arrs, reduce=lambda a, b: a + b)   # warmup
    best = 1e18
    for _ in range(5):
        r = A.for_each_reduce_p(ne, body, arrays=arrs, reduce=lambda a, b: a + b)
        best = min(best, A.LAST_GPU_MS)
    print(f"PY-JIT {name:<9} tricount : {r} triangles   GPU {best:.2f} ms", flush=True)


N, M = 50000, 1000000
off, nbr, es, ed = gen_skewed(N, M)
maxdeg = max(off[i + 1] - off[i] for i in range(N))
print(f"skewed graph: N={N} edges={len(es)} max_degree={maxdeg}", flush=True)
for name, arr in [("off", off), ("nbr", nbr), ("es", es), ("ed", ed)]:
    wr(f"/tmp/g_{name}.bin", arr)

d = [A.device_array(off), A.device_array(nbr), A.device_array(es), A.device_array(ed)]
time_body("merge", tri, len(es), d)
time_body("adaptive", tri_adaptive, len(es), d)
