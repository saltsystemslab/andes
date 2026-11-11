// SPDX-License-Identifier: BSD-3-Clause
#pragma once

// Andes version. Keep in sync with project(VERSION ...) in CMakeLists.txt and
// the version field in CITATION.cff.
#define ANDES_VERSION_MAJOR 1
#define ANDES_VERSION_MINOR 0
#define ANDES_VERSION_PATCH 0

#define ANDES_VERSION_STRING "1.0.0"

// Single integer for compile-time comparisons, e.g.
//   #if ANDES_VERSION >= ANDES_VERSION_ENCODE(1, 0, 0)
#define ANDES_VERSION_ENCODE(major, minor, patch) \
    ((major) * 10000 + (minor) * 100 + (patch))
#define ANDES_VERSION \
    ANDES_VERSION_ENCODE(ANDES_VERSION_MAJOR, ANDES_VERSION_MINOR, ANDES_VERSION_PATCH)

// Feature macros: test these (with #ifdef / #if) to adapt downstream code to the
// Andes checkout it is built against. A checkout that predates version.h has
// none of them, so `#ifndef ANDES_VERSION` means "older than every feature here".
#define ANDES_HAS_RUNTIME 1             // andes::runtime / runtime_config / flow(rt)
#define ANDES_HAS_SCAN_SORT 1           // .scan() / .sort() / .reduce_by_key()
#define ANDES_HAS_MULTI_WAVE 1          // .wave(A, a_sel, B, b_sel, ...) / wave_phases
#define ANDES_HAS_FRONTIER_ACCESSORS 1  // ctx.frontier_width() / next_count() / next_capacity() / round()
#define ANDES_HAS_GROWABLE_FRONTIER 1   // frontier buffers grow; try_reserve / reserve_team; frontier_dropped()
#define ANDES_HAS_STOP_TOKEN 1          // andes::stop_source/stop_token tree, set_stop_token, ctx.stop_requested(), ctx.yield()
#define ANDES_HAS_DEADLINE 1            // andes::deadline (device %globaltimer deadlines)
#define ANDES_HAS_OWNED_SPAN 1         // andes::owned_span<T> (ref-counted frontier entry arrays)
#define ANDES_HAS_CORO 1                // andes/utils/coro.cuh (ANDES_CORO_BEGIN / YIELD / END)
#define ANDES_HAS_WARP_UTILS 1          // andes/utils/warp.cuh (andes::warp::compact, argmax, ...)
