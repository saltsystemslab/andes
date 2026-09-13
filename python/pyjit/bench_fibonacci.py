#!/usr/bin/env python3
"""Port of andes_benchmarks/tests/src/andes_fibonacci.cu.

Naive exponential Fibonacci as a device-side recursion: fib(n)=fib(n-1)+fib(n-2),
summed over the whole recursion tree's leaves. Grainsize coarsening — below CUTOFF
a task evaluates the subtree with an iterative serial fib instead of spawning
(exactly the benchmark's fib_serial leaf). Matches the .cu: .recurse -> sum."""
import andes
import andes_pyjit as A

CUTOFF = 16          # benchmark's --cutoff (2 = uncoarsened; coarsening speeds it up)


def fib(n):
    if n < CUTOFF:               # coarsened leaf: iterative serial fib(n)
        a = 0
        b = 1
        i = 0
        while i < n:
            t = a + b
            a = b
            b = t
            i = i + 1
        return a
    andes.spawn(n - 1)           # internal node: spawn two children, contribute 0
    andes.spawn(n - 2)


def fib_ref(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


rec = andes.recurse(body=fib, combine="sum", dtype="int64")
for N in (20, 30, 35, 40):
    r = rec.run(N)
    e = fib_ref(N)
    print(f"fibonacci fib({N})={r} (expect {e}) "
          f"[{'OK' if r == e else 'FAIL'}]  {A.last_gpu_ms():.2f} ms", flush=True)
