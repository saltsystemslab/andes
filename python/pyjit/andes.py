"""Public entry point for the Andes Python->GPU JIT: `import andes`.

Write a kernel body as a normal Python function using `andes.*` intrinsics
(andes.popc, andes.ffs, andes.sqrt, andes.atomic_add, ...). Those intrinsics are
real Python functions on the host, so you can *validate the body on the CPU* with
the *_cpu runners, then run the identical code on the GPU. Thin re-export of the
andes_pyjit implementation module."""
from andes_pyjit import *          # noqa: F401,F403
from andes_pyjit import (          # explicit re-export (clear public surface)
    transpile,
    flow, Flow, array, recurse, device_array, device_zeros,
    Reducer, Sum, Max, Min,
    for_each, for_each_reduce, for_each_p, for_each_reduce_p,
    for_each_cpu, for_each_reduce_cpu, recurse_cpu,
    last_gpu_ms,
    popc, ffs, clz, spawn, tid, atomic_add, atomic_min, atomic_max, atomic_cas,
    sqrt, exp, log, floor, ceil, sin, cos, tan, tanh, fma, rsqrt,
    iarray, reserve, write, kill,
)

__all__ = [
    "transpile",
    "flow", "Flow", "array", "recurse", "device_array", "device_zeros",
    "Reducer", "Sum", "Max", "Min",
    "for_each", "for_each_reduce", "for_each_p", "for_each_reduce_p",
    "for_each_cpu", "for_each_reduce_cpu", "recurse_cpu",
    "last_gpu_ms",
    "popc", "ffs", "clz", "spawn", "tid",
    "atomic_add", "atomic_min", "atomic_max", "atomic_cas",
    "sqrt", "exp", "log", "floor", "ceil", "sin", "cos", "tan", "tanh", "fma", "rsqrt",
    "iarray", "reserve", "write", "kill",
]
