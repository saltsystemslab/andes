#!/usr/bin/env python3
"""Differentiator demo: device-side recursion from Python. fib + binary-tree leaf
count run as an Andes recurse->reduce, spawning tasks on the GPU. No other Python
GPU tool (Numba/CuPy/Triton) does device-side task spawning."""
import os
import andes_pyjit as A


def fib_ref(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


# fib(n) = fib(n-1) + fib(n-2); base: n<2 -> n. Each node spawns 2 children.
fib = A.recurse(is_base=lambda n: n < 2,
                leaf=lambda n: n,
                children=lambda n: [n - 1, n - 2],
                combine="sum")

if os.environ.get("ANDES_PYJIT_DUMP"):
    print(A._codegen_recurse(fib.is_base, fib.leaf, fib.children, "sum", "int64"))
    raise SystemExit(0)

for n in (10, 20, 30):
    r = fib.run(n)
    e = fib_ref(n)
    print(f"fib({n}) = {r}  (expect {e})  {'PASS' if r == e else 'FAIL'}", flush=True)

# binary tree of depth D has 2^D leaves; internal node spawns 2, leaf contributes 1.
tree = A.recurse(is_base=lambda d: d <= 0,
                 leaf=lambda d: 1,
                 children=lambda d: [d - 1, d - 1],
                 combine="sum")
for D in (10, 16, 20):
    r = tree.run(D)
    e = 2 ** D
    print(f"tree_leaves(depth={D}) = {r}  (expect {e})  {'PASS' if r == e else 'FAIL'}", flush=True)

print("done")
