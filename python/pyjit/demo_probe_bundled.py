#!/usr/bin/env python3
"""Diagnostics for bundled andes.spawn(count, state). Each probe is run on the CPU
(validated recurse_cpu = ground truth) and on the GPU; they must match. Localizes
where multi-level bundled spawning / coordinate delivery diverges (the n-queens
bundled count=0)."""
import andes

K = 4


def const1(s):                 # 1 level, fold only
    if s == 0:
        andes.spawn(K, 1); return 0
    return 1


def tid1(s):                   # 1 level, coordinate delivery
    if s == 0:
        andes.spawn(K, 1); return 0
    return andes.tid()


def const2(s):                 # 2 levels, fold at depth
    if s == 0:
        andes.spawn(K, 1); return 0
    if s == 1:
        andes.spawn(K, 2); return 0
    return 1


def tid2(s):                   # 2 levels, coordinate at depth 2
    if s == 0:
        andes.spawn(K, 1); return 0
    if s == 1:
        andes.spawn(K, 2); return 0
    return andes.tid()


def path(s):                   # read-tid THEN spawn at depth (mirrors n-queens placer)
    depth = s >> 32
    acc = s & 0xffffffff
    t = andes.tid() if depth > 0 else 0
    acc = acc + t
    if depth == 2:
        return acc
    andes.spawn(K, ((depth + 1) << 32) | acc)
    return 0


def varfan(s):                 # VARIABLE fanout by tid (mirrors cnt=popc(free))
    depth = s >> 32
    if depth == 0:
        andes.spawn(K, 1 << 32); return 0     # root: K children at depth 1
    if depth == 1:
        andes.spawn(andes.tid() + 1, 2 << 32)  # child i spawns i+1 grandchildren
        return 0
    return 1                                    # depth-2 leaf -> sum = K(K+1)/2


def zerofan(s):                # includes ZERO fanout (child 0 spawns 0 -> dead end)
    depth = s >> 32
    if depth == 0:
        andes.spawn(K, 1 << 32); return 0
    if depth == 1:
        andes.spawn(andes.tid(), 2 << 32)      # child i spawns i grandchildren (0..K-1)
        return 0
    return 1                                    # sum = 0+1+2+3 = 6


for name, body in [("const1", const1), ("tid1", tid1), ("const2", const2),
                   ("tid2", tid2), ("path", path), ("varfan", varfan),
                   ("zerofan", zerofan)]:
    cpu = andes.recurse_cpu(body, 0)
    gpu = andes.recurse(body=body, dtype="int64").run(0)
    print(f"{name:<8} CPU={cpu:<6} GPU={gpu:<6} [{'OK' if cpu == gpu else 'FAIL'}]", flush=True)
