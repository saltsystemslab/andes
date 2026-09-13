"""Port of andes_benchmarks/tests/src/prime_sieve_recurse.cu.

Segmented Sieve of Eratosthenes, one bit... here one BYTE per odd number (index i
=> number 2i+1; 1 = composite). Base primes up to sqrt(N) are computed on the host;
the GPU mark phase runs one task per segment, each marking its own disjoint slice
of the odd-number array for every base prime (idempotent 1-writes, so no atomics
needed). A second flow counts survivors and sum-reduces. π(N) = odd-prime count + 1
(for the prime 2). Matches the .cu's for_each(segments)->mark and
for_each->count->reduce structure (minus its shared-memory block cooperation)."""
import andes
import andes_pyjit as A

EXPECTED = {10**7: 664579, 10**8: 5761455}
SEG_ODDS = 1 << 17          # odd-number indices per segment (REG_SEG_BITS)


def mark(seg, is_comp, bprimes, params):
    seg_size = params[0]
    n_primes = params[1]
    sieve_bits = params[2]
    seg_lo = seg * seg_size          # first odd-index owned by this segment
    seg_hi = seg_lo + seg_size
    if seg_hi > sieve_bits:
        seg_hi = sieve_bits
    lo_num = 2 * seg_lo + 1          # smallest odd number in the segment
    hi_num = 2 * seg_hi + 1
    j = 0
    while j < n_primes:
        p = bprimes[j]
        start = p * p                # p*p is the first composite multiple of p
        if start < lo_num:
            q = (lo_num + p - 1) // p     # ceil(lo_num / p)
            if (q & 1) == 0:              # need an ODD cofactor (even*p is even)
                q = q + 1
            start = p * q
        m = start
        while m < hi_num:
            idx = (m - 1) >> 1       # odd-number index of m
            is_comp[idx] = 1
            m = m + 2 * p            # next odd multiple of p
        j = j + 1


def count(i, is_comp):
    if i == 0:                       # index 0 == number 1, not prime
        return 0
    if is_comp[i] == 0:
        return 1
    return 0


def base_primes(limit):
    sieve = bytearray([1]) * (limit + 1)
    sieve[0] = sieve[1] = 0
    p = 2
    while p * p <= limit:
        if sieve[p]:
            for m in range(p * p, limit + 1, p):
                sieve[m] = 0
        p += 1
    return [p for p in range(3, limit + 1) if sieve[p]]     # odd primes only


def isqrt(x):
    r = int(x ** 0.5)
    while (r + 1) * (r + 1) <= x:
        r += 1
    while r * r > x:
        r -= 1
    return r


for N in (10**7, 10**8):
    sieve_bits = (N + 1) // 2
    bp = base_primes(isqrt(N) + 1)
    n_segs = (sieve_bits + SEG_ODDS - 1) // SEG_ODDS
    is_comp = A.device_zeros(sieve_bits, dtype="int8")
    d_bp = A.device_array(bp, dtype="int64")
    d_params = A.device_array([SEG_ODDS, len(bp), sieve_bits], dtype="int64")

    A.for_each_p(n_segs, mark, arrays=[is_comp, d_bp, d_params])
    mark_ms = A.last_gpu_ms()
    odd_primes = A.for_each_reduce_p(sieve_bits, count, arrays=[is_comp],
                                     reduce=andes.Sum, dtype="int64")
    total = odd_primes + 1           # +1 for the prime 2
    e = EXPECTED[N]
    print(f"prime_sieve N={N}: pi={total} (expect {e}) "
          f"[{'OK' if total == e else 'FAIL'}]  {mark_ms + A.last_gpu_ms():.2f} ms",
          flush=True)
