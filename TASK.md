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

- [ ] **Compile + run on GPU** — code has never been compiled or executed; additional template/CUDA errors are likely

- [ ] **Load factor resize trigger** — currently resizes only when fully full (100% load), which causes O(capacity) probe sequences for the last few inserts. Standard practice is ~75%. Requires an atomic occupancy counter (`uint64_t n_occupied`) in `DynamicHashTable`, incremented on successful CAS in `try_insert`/`insert_into`, and a new `is_full()` predicate checked in `InsertFunctor` before `try_insert` returns false.

- [ ] **Initial capacity must be power-of-2** — `h2`'s odd-stride guarantee only holds for power-of-2 capacities. `create()` should either round `cap` up to the next power-of-2 or add `andes_assert(cap && !(cap & (cap-1)), "capacity must be a power of 2")`.

- [ ] **Value type constraint** — concurrent writes to `values[idx]` in the duplicate-key path (`cur == k`) are not atomic for multi-word `Value` types. Add `static_assert(std::is_trivially_copyable_v<Value>)` and document that concurrent duplicate-key inserts may produce torn values for `sizeof(Value) > 8`.

- [ ] **Deletion** — no `remove()` operation. Implementing it requires tombstone keys and a separate sentinel distinct from `EmptyKey`, plus handling tombstones in the probe loop and during resize copy.

- [ ] **Benchmarks** — no performance data collected. Unknown whether the task-parallel resize overhead is acceptable compared to a pre-sized table for the target workload.
