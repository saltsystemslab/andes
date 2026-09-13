#!/usr/bin/env python3
"""Float numeric kernels from Python: math intrinsics (sin/cos/rsqrt/fma/tanh),
type casts, and reductions via reducer OBJECTS (andes.Sum/Max/Min) — the same
shape as Andes's ReducerWrapper<R>, so combine and the atomic can't disagree.
All dual-run (CPU == GPU)."""
import random
import andes

random.seed(7)
data = [random.uniform(0.1, 10.0) for _ in range(300000)]
d = andes.device_array(data)          # auto float32 (host mirror quantized to f32)


def activation(i, a):                 # fma(sin(x), rsqrt(x+1), tanh(x))
    x = a[i]
    return andes.fma(andes.sin(x), andes.rsqrt(x + 1.0), andes.tanh(x))


def bucketed(i, a):                   # float -> int cast (bucket index)
    return int(a[i] * 10.0)


checks = [
    ("sum activation", activation, andes.Sum, "float32"),
    ("max activation", activation, andes.Max, "float32"),
    ("min activation", activation, andes.Min, "float32"),
    ("sum int-cast  ", bucketed, andes.Sum, "int64"),
    ("max int-cast  ", bucketed, andes.Max, "int64"),
]
ok_all = True
for name, body, red, dt in checks:
    cpu = andes.for_each_reduce_cpu(len(data), body, [d], reduce=red, dtype=dt)
    gpu = andes.for_each_reduce_p(len(data), body, arrays=[d], reduce=red, dtype=dt)
    if dt == "float32":
        match = abs(cpu - gpu) <= 1e-4 * max(1.0, abs(cpu))   # parallel float sum is non-associative
    else:
        match = (cpu == gpu)
    ok_all &= match
    print(f"{name}  CPU={cpu:<14.4f} GPU={gpu:<14.4f} "
          f"[{'OK' if match else 'MISMATCH'}]  {andes.last_gpu_ms():.3f} ms", flush=True)

print("ALL MATCH" if ok_all else "FAILURES PRESENT", flush=True)
