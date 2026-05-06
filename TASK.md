# DynamicHashTable — Work Log

## Done

- [x] **Core implementation** `include/andes/utils/dynamic_hash_table.cuh`
  - `DynamicHashTable<Key, Value, EmptyKey>` with `static_assert` guards (Key must be 2/4/8-byte integer)
  - Double-hashing: h1 = Murmur3 finalizer, h2 = `(h % (cap/2))*2+1` — always odd, coprime with any power-of-2 capacity
  - CAS-based thread-safe `try_insert` and `lookup`; `__threadfence()` after value writes for visibility
  - On-device resize protocol (no host involvement):
    - `InsertFunctor`: try_insert → on failure, CAS 0→1 on resize_state; winner spawns `AllocAndSpawnFunctor`, losers spawn `WaitFunctor`
    - `AllocAndSpawnFunctor`: allocates `ResizeBuffer` + new arrays (2× capacity), spawns `InitSlotFunctor` × new_cap
    - `InitSlotFunctor`: writes EmptyKey to new slot; last thread (atomic counter) spawns `CopySlotFunctor` × old_cap
    - `CopySlotFunctor`: copies occupied entries to new table; last thread commits (writes new ptrs/cap, `__threadfence()` + `atomicExch(resize_state,0)`), frees old arrays, re-queues pending insert
    - `WaitFunctor`: polls `resize_state` via `load_acquire`; re-queues self while resizing, spawns `InsertFunctor` when idle
  - Memory ordering: `__threadfence()` + `atomicExch` (release) on writer; `load_acquire` (acquire) on WaitFunctor reader — formally correct pair
  - Overflow guard (`old_cap <= UINT64_MAX>>1`), `andes_assert` on `insert_into` failures in copy phase
  - `insert_into` static helper for parallel CAS-based copy into pre-initialised target arrays

- [x] **Test wrapper** `correctness_tests/static_test_lib/dynamic_hash_table_wrapper.{h,cu}`
  - `test_dht_insert_1m_from_1024`: 1M keys into 1024-slot table, verifies insert count via reduce
  - `test_dht_insert_and_query_1m`: same insert then per-key value lookup via a second flow
  - Bridge kernels (`dht_create_kernel<<<1,1>>>`, `dht_release_kernel<<<1,1>>>`) to call `__device__`-only `create()`/`release()` from host
  - Executor: 64 queues × 100K slots = 6.4M task slots; 8 GB Gallatin pool
  - Fixed Andes type-tracking issue: `RECURSE` is a pass-through in `ComputeIntermediateResultImpl` so `Args=<>` flows into `reduce`, failing the `is_callable_with_context` static_assert. Fix: `submit(0u)` makes `Args=<uint32_t>` flow through `for_each→recurse→reduce`; all three functors accept a dummy `uint32_t=0u` they ignore

- [x] **GTest harness** `correctness_tests/dynamic_hash_table_tests.cpp`

- [x] **CMakeLists.txt** — `ConfigureTestExecutable`, `gtest_discover_tests`, `add_dependencies(all_tests …)` all wired up

- [x] **run_tests.sh** — `dynamic_hash_table_tests` added to `TEST_TARGETS`

---

## TODO

- [x] **Compile + run on GPU** — verified on H200 (sbatch job 6598346, 2026-05-06): both DHT tests pass under compute-sanitizer with no DHT-specific errors

- [ ] **Load factor resize trigger** — currently resizes only when fully full (100% load), which causes O(capacity) probe sequences for the last few inserts. Standard practice is ~75%. Requires an atomic occupancy counter (`uint64_t n_occupied`) in `DynamicHashTable`, incremented on successful CAS in `try_insert`/`insert_into`, and a new `is_full()` predicate checked in `InsertFunctor` before `try_insert` returns false.

- [ ] **Initial capacity must be power-of-2** — `h2`'s odd-stride guarantee only holds for power-of-2 capacities. `create()` should either round `cap` up to the next power-of-2 or add `andes_assert(cap && !(cap & (cap-1)), "capacity must be a power of 2")`.

- [ ] **Value type constraint** — concurrent writes to `values[idx]` in the duplicate-key path (`cur == k`) are not atomic for multi-word `Value` types. Add `static_assert(std::is_trivially_copyable_v<Value>)` and document that concurrent duplicate-key inserts may produce torn values for `sizeof(Value) > 8`.

- [ ] **Deletion** — no `remove()` operation. Implementing it requires tombstone keys and a separate sentinel distinct from `EmptyKey`, plus handling tombstones in the probe loop and during resize copy.

- [ ] **Benchmarks** — no performance data collected. Unknown whether the task-parallel resize overhead is acceptable compared to a pre-sized table for the target workload.

---

## Implementation Summary

The DynamicHashTable was already implemented in commit `cdf4891`; this branch's outstanding
work was to verify it compiles and runs end-to-end on a real GPU. That has now been done.

### What ran
- H200 sbatch job 6601162 on 2026-05-06 (after merging `main` 3a8f4f4 + 1ab007d
  to pick up the `gpu_singleton` namespace guard and the `singleton_multi_tu_tests`
  regression suite).
- Suite-wide build (`all_tests`) compiled cleanly; no template / CUDA errors emerged.
- Compute-sanitizer (memcheck) `dynamic_hash_table_tests`:
  - `DynamicHashTableTest.Insert1MFrom1024` — `inserted=1,000,000 / 1,000,000` (201 s)
  - `DynamicHashTableTest.InsertAndQuery1M` — `inserted=1,000,000 / 1,000,000`,
    `found=1,000,000 / 1,000,000` (225 s)
- Full project tally: **23/23 suites, 225/225 test methods PASSED**.
- `singleton_multi_tu_tests` (the new regression suite) reports **0 sanitizer
  errors**, confirming the `gpu_singleton<T>` namespace guard from main removes
  the duplicate-kernel warning for that template.
- 23 residual `CUDA API Error: Duplicate entry kernels named ...` warnings
  remain — they all reference `gallatin::allocators::boot_shared_block_container`
  (a Gallatin-internal kernel, distinct from `gpu_singleton`). They are not
  introduced by this branch, are not specific to the DHT, and are out of scope
  for this PR.

### Design recap
- **Probe scheme**: open-addressing double hashing. `h1` = Murmur3 finalizer mod
  capacity; `h2` = same finalizer mapped to an *odd* stride in `[1, cap-1]` so
  `gcd(stride, 2^k) = 1` and every slot is reachable.
- **Concurrency**: per-slot CAS (`gpu_error::typed_atomic_cas`) on the key; value
  written after the key claim, followed by `__threadfence()`.
- **On-device resize protocol** (no host involvement, driven entirely by Andes
  recurse subtasks):
  1. `InsertFunctor::try_insert` returns false → CAS-race on `resize_state` (0→1).
  2. Winner spawns `AllocAndSpawnFunctor`; losers each spawn `WaitFunctor`.
  3. `AllocAndSpawnFunctor` allocates a `ResizeBuffer` + new key/value arrays of
     2× capacity, then fans out `DIMS<1>(new_cap)` `InitSlotFunctor` tasks.
  4. `InitSlotFunctor` writes `EmptyKey` to its slot; the last completer (atomic
     `init_done` counter) fans out `DIMS<1>(old_cap)` `CopySlotFunctor` tasks.
  5. `CopySlotFunctor` copies its old entry via `insert_into` into the new
     arrays. The last completer commits: swaps pointers/capacity on the table,
     `__threadfence() + atomicExch(resize_state, 0)` to release, frees old
     arrays + the `ResizeBuffer`, then re-queues the original pending insert.
  6. `WaitFunctor` polls `resize_state` via `gpu_error::load_acquire`; while
     RESIZING it re-queues itself, and once IDLE the acquire pairs with the
     finalizer's release so the new pointers are guaranteed visible — it spawns
     a fresh `InsertFunctor` for its (key, value).
- **Memory ordering**: writer side is `__threadfence` + `atomicExch` (release);
  reader side is `load_acquire` (acquire). This pair is what makes the
  pointer/capacity hand-off safe across the resize boundary.
- **Type tracking workaround**: `RECURSE` is a pass-through in
  `ComputeIntermediateResultImpl`, so when the flow's input list is empty the
  reduce step hits `is_callable_with_context<…, Args=<>>` and fails the
  `static_assert`. The wrappers therefore `submit(0u)` and every functor
  (`SpawnN`, `BulkInsertFunctor`, `LookupVerifyFunctor`) accepts and ignores a
  dummy `uint32_t = 0u` so `Args=<uint32_t>` flows all the way through
  `for_each → recurse → reduce`.

### Test executor sizing (for future readers)
- 64 queues × 100K slots = 6.4M task slots; 1M concurrent `WaitFunctor`s at
  ~96 B each fits inside the 8 GB Gallatin pool with plenty of headroom for
  the new key/value arrays (final size ~32 MB after ~10 doublings from 1024).
