// SPDX-License-Identifier: BSD-3-Clause
#ifndef ANDES_STATS_CUH
#define ANDES_STATS_CUH

#ifndef ANDES_STATS_MAX_ROUNDS
#define ANDES_STATS_MAX_ROUNDS 4096
#endif

#ifdef ANDES_STATS
#define ANDES_STATS_INC(field) atomicAdd(&executor->field, 1ULL)
#define ANDES_STATS_ADD(field, val) atomicAdd(&executor->field, (unsigned long long)(val))
#else
#define ANDES_STATS_INC(field) ((void)0)
#define ANDES_STATS_ADD(field, val) ((void)0)
#endif

#endif
