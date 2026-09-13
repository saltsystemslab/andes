#!/usr/bin/env python3
"""Dual-run: write a kernel body ONCE, validate it on the CPU, run it on the GPU.

Uses the andes.* GPU intrinsics (popc/ffs) — real Python functions on the host
that lower to __popcll/__ffsll on the device. Each body is executed BOTH ways and
the results are asserted equal, demonstrating the "test in Python, then throw on
GPU" workflow with zero code change between the two."""
import random
import andes

random.seed(1)
data = [random.getrandbits(40) for _ in range(200000)]
d = andes.device_array(data)


def total_set_bits(i, a):            # andes.popc -> __popcll on GPU / bit_count on CPU
    return andes.popc(a[i])


def lowbit_position(i, a):           # andes.ffs -> __ffsll on GPU
    return andes.ffs(a[i])


def even_parity(i, a):               # intrinsic inside a statement-tier body
    c = andes.popc(a[i])
    if c % 2 == 0:
        return 1
    return 0


print(f"n = {len(data)} 40-bit values", flush=True)
ok_all = True
for name, body in [("popc   (total set bits)", total_set_bits),
                   ("ffs    (low-bit positions)", lowbit_position),
                   ("popc%2 (even-parity count)", even_parity)]:
    cpu = andes.for_each_reduce_cpu(len(data), body, [d], reduce=lambda a, b: a + b)
    gpu = andes.for_each_reduce_p(len(data), body, arrays=[d], reduce=lambda a, b: a + b)
    ok = (cpu == gpu)
    ok_all &= ok
    print(f"{name:<28} CPU={cpu:<12} GPU={gpu:<12} "
          f"[{'OK' if ok else 'MISMATCH'}]  {andes.last_gpu_ms():.3f} ms", flush=True)

print("ALL MATCH" if ok_all else "FAILURES PRESENT", flush=True)
