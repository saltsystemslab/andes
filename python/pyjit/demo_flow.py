#!/usr/bin/env python3
"""The Python API mirrors an Andes flow: one operator per method
(for_each / transform / filter / reduce), fusion left to the executor. A stage
body's arg is the THREADED value; the fan-out index after a for_each is read with
andes.tid() (exactly like ctx.get_task_id() in a hand-written flow)."""
import andes

xs = list(range(1, 100001))
d = andes.device_array(xs)


def sq(_, a):                      # _ is the threaded value (unused); index via tid()
    i = andes.tid()
    return a[i] * a[i]


def even(x):                       # filter tests the THREADED value (the square)
    return x % 2 == 0


# 1) for_each -> transform -> reduce
r1 = andes.flow([d]).for_each(len(xs)).transform(sq).reduce(andes.Sum).run()
e1 = sum(x * x for x in xs)
print(f"1) for_each.transform.reduce      = {r1} (expect {e1}) "
      f"[{'OK' if r1 == e1 else 'FAIL'}]  {andes.last_gpu_ms():.3f} ms", flush=True)

# 2) for_each -> transform -> filter -> reduce  (multi-stage, value threaded)
r2 = andes.flow([d]).for_each(len(xs)).transform(sq).filter(even).reduce(andes.Sum).run()
e2 = sum(x * x for x in xs if (x * x) % 2 == 0)
print(f"2) transform.filter.reduce        = {r2} (expect {e2}) "
      f"[{'OK' if r2 == e2 else 'FAIL'}]  {andes.last_gpu_ms():.3f} ms", flush=True)

# 3) reduce with a reducer object (Max), lambda transform
r3 = andes.flow([d]).for_each(len(xs)).transform(lambda _, a: a[andes.tid()] % 97).reduce(andes.Max).run()
print(f"3) transform.reduce(Max)          = {r3} (expect 96) "
      f"[{'OK' if r3 == 96 else 'FAIL'}]  {andes.last_gpu_ms():.3f} ms", flush=True)

# 4) tricount via a flow (merge intersection), small inline CSR graph
adj = {0: [1, 2], 1: [2], 2: [3], 3: []}
off, nbr, es, ed = [0], [], [], []
for u in range(4):
    for v in adj[u]:
        nbr.append(v); es.append(u); ed.append(v)
    off.append(len(nbr))
doff, dnbr, des, ded = (andes.device_array(off), andes.device_array(nbr),
                        andes.device_array(es), andes.device_array(ed))


def tri(_, off, nbr, es, ed):
    e = andes.tid()
    u = es[e]; v = ed[e]; c = 0
    i = off[u]; j = off[v]
    while i < off[u + 1] and j < off[v + 1]:
        if nbr[i] == nbr[j]:
            c = c + 1; i = i + 1; j = j + 1
        elif nbr[i] < nbr[j]:
            i = i + 1
        else:
            j = j + 1
    return c


r4 = andes.flow([doff, dnbr, des, ded]).for_each(len(es)).transform(tri).reduce(andes.Sum).run()
print(f"4) tricount flow                  = {r4} (expect 1) "
      f"[{'OK' if r4 == 1 else 'FAIL'}]  {andes.last_gpu_ms():.3f} ms", flush=True)

# 5) mutating flow (no .reduce): one in-place step, result persists in the device_array
m = andes.device_array([10, 20, 30, 40])


def inc(_, a):
    i = andes.tid()
    a[i] = a[i] + 1


andes.flow([m]).for_each(4).transform(inc).run()
got = m.to_host()
print(f"5) mutating flow (no reduce)      = {got} (expect [11,21,31,41]) "
      f"[{'OK' if got == [11, 21, 31, 41] else 'FAIL'}]  {andes.last_gpu_ms():.3f} ms", flush=True)
