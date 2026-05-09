#ifndef MEMORY_SAFETY_WRAPPER_H
#define MEMORY_SAFETY_WRAPPER_H

#include <stdint.h>

#define TEST_SUCCESS 0
#define TEST_FAILURE 1

extern "C" {

// Build / mode introspection.
int memsafe_poison_enabled();          // 1 if ANDES_POISON, else 0
int memsafe_track_enabled();           // 1 if ANDES_TRACK_ALLOCS, else 0

// Lifecycle (called once per suite).
int memsafe_init();                    // init Gallatin (and tracker if enabled)
int memsafe_close();                   // destroys tracker + frees Gallatin

// Poison happy path: alloc, write within bounds, run check, free.
// Returns TEST_SUCCESS if every check_poison returned true.
int memsafe_test_poison_happy_path();

// Use-after-free fill verification: alloc 64 B, write known value, free,
// then read the freed region from a managed-memory mirror; expects every
// byte to be ANDES_POISON_FREE_BYTE (0xDF). Skipped if poison is off.
int memsafe_test_use_after_free_pattern();

// Leak tracker: alloc N pointers and free only `keep_first` of them. Then
// the host calls report_leaks() and expects (N - keep_first) leaks.
// Out-param: number of leaks the tracker reported.
int memsafe_test_leak_count(uint64_t n, uint64_t keep_first, uint64_t* out_leaks);

// Snapshot/diff: take a snapshot, allocate N new pointers, free `keep`
// of them, then diff_against(snap). Should report (N - keep) "new"
// allocations even if there are unrelated leaks from prior tests.
// Skipped if track is off.
int memsafe_test_snapshot_diff(uint64_t n, uint64_t keep, uint64_t* out_diff_count);

}

#endif
