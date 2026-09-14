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
