#!/usr/bin/env python3
"""The wave operator: a self-relaunching wavefront that runs K generations, each a
wave of `width` threads, tail-launching the next with no executor round-trip. The
body is side-effecting; waves run strictly in order (sync selector) so generation
gen can read what gen-1 wrote. Results land in the device_arrays."""
import andes


# Each wave increments every element by 1; after K waves, a[i] = init[i] + K.
def bump(gen, a):
    a[andes.tid()] = a[andes.tid()] + 1


N, K = 1024, 5
data = list(range(N))
d = andes.device_array(data, dtype="int64")
andes.flow([d]).wave(bump, width=N, waves=K).run()
out = d.to_host()
ok = all(out[i] == data[i] + K for i in range(N))
print(f"wave bump x{K}: out[0]={out[0]} out[{N-1}]={out[N-1]} "
      f"(expect {data[0]+K}/{data[N-1]+K}) [{'OK' if ok else 'FAIL'}]", flush=True)


# Inter-wave dependency: each wave doubles every element (reads the prior wave's
# value). After 10 waves, init*2^10. A non-serialized wave would give the wrong
# answer — this checks the sync ordering.
def dbl(gen, b):
    b[andes.tid()] = b[andes.tid()] + b[andes.tid()]


M = 256
d2 = andes.device_array([1] * M, dtype="int64")
andes.flow([d2]).wave(dbl, width=M, waves=10).run()
out2 = d2.to_host()
ok2 = all(v == 1024 for v in out2)
print(f"wave double x10: out[0]={out2[0]} out[{M-1}]={out2[M-1]} (expect 1024) "
      f"[{'OK' if ok2 else 'FAIL'}]", flush=True)
