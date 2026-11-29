// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file device_string.cuh
 * @brief GPU strings inside Andes flows (gpustr on the Andes allocator)
 *
 * Re-exports gpustr (github.com/saltsystemslab/gpu_strings) and binds its heap
 * strings to the pool `andes::runtime` sets up (andes::global_malloc), so
 * strings can be made inside any flow stage.
 *
 *   // no allocation: digits of a number, split in half, back to integers
 *   andes::fixed_string<> s(id);                        // "1188511885"
 *   uint32_t h = s.size() / 2;
 *   bool twice = s.size() % 2 == 0 && s.view().substr(0, h) == s.view().substr(h);
 *   int64_t left = s.substr(0, h).to<int64_t>();        // 11885
 *
 *   // heap: outlives the task, can be passed along the flow; release() once
 *   andes::string msg = andes::make_string("id ", id, " left ", left);
 *   ...
 *   msg.release();
 *
 * Prefer fixed_string / str_view in hot paths: they never touch the allocator.
 */
#pragma once

#include <andes/utils/global_allocator.cuh>
#include <gpustr/gpustr.hpp>

namespace andes {

using gpustr::fixed_point;
using gpustr::fixed_string;
using gpustr::format;
using gpustr::num_digits;
using gpustr::parse;
using gpustr::pow10_u64;
using gpustr::str_view;
using gpustr::to_chars;
using gpustr::to_fixed_string;

/// gpustr allocator over the Andes runtime's pool.
struct string_allocator {
    __device__ void* allocate(uint64_t bytes) const { return andes::global_malloc(bytes); }
    __device__ void deallocate(void* p) const { andes::global_free(p); }
};

/// A heap string from the Andes pool (trivially copyable handle; release() once).
using string = gpustr::basic_string<string_allocator>;

/// Format the arguments into a new andes::string.
template <typename... A>
__device__ string make_string(const A&... args) {
    return gpustr::make_string(string_allocator{}, args...);
}

} // namespace andes
