// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_STATS_CUH
#define ANDES_STATS_CUH

#ifndef ANDES_STATS_MAX_ROUNDS
#define ANDES_STATS_MAX_ROUNDS 4096
#endif

// Per-round Gallatin segment walk in the controller (costly; inflates measured
// controller time). Opt in with -DANDES_STATS_SEGMENTS=1.
#ifndef ANDES_STATS_SEGMENTS
#define ANDES_STATS_SEGMENTS 0
#endif

#ifdef ANDES_STATS
#define ANDES_STATS_INC(field) atomicAdd(&executor->field, 1ULL)
#define ANDES_STATS_ADD(field, val) atomicAdd(&executor->field, (unsigned long long)(val))
#else
#define ANDES_STATS_INC(field) ((void)0)
#define ANDES_STATS_ADD(field, val) ((void)0)
#endif

#endif
