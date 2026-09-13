#!/usr/bin/env python3
"""Minimal one-shot for debugging the .so path: prints progress so we can see how
far it gets before any crash."""
import andes_pyjit as A

print("[1] building chain...", flush=True)
a = A.array(list(range(1000))).map(lambda x: x * 2).reduce(lambda a, b: a + b)
print("[2] run() -> JIT compile + GPU...", flush=True)
r = a.run()
print("[3] result =", r, "(expect 999000)", "PASS" if r == 999000 else "FAIL", flush=True)
