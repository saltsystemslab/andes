#ifndef GPU_ERROR_CUSTRING
#define GPU_ERROR_CUSTRING

// gpu_error's log strings, built on gpustr (github.com/saltsystemslab/gpu_strings).
//
// custring is a gpustr heap string on gpu_error's log allocator (hmalloc, set up
// by init_gpu_log / init_log_allocator). It is a trivially copyable handle:
// copies share the characters, and release_string() frees them once (the log
// does this for its entries in free_log_strings).
//
//   custring s = make_string("Thread ", tid, " reads ", value, " from ", addr, "\n");
//
// make_string accepts every argument type gpustr formats: C strings, str_view,
// custring / anything with .view(), char, bool, any integer type, enums,
// float/double, pointers (see gpustr/format.hpp). For text that never leaves a
// thread, gpustr::fixed_string avoids the allocator entirely.

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <gpustr/gpustr.hpp>
#include <gpu_error/global_alloc_singleton.cuh>

namespace gpu_error {

/// gpustr allocator over gpu_error's log allocator.
struct log_allocator {
  __device__ void *allocate(uint64_t n_bytes) const { return hmalloc(n_bytes); }
  __device__ void deallocate(void *ptr) const { hfree(ptr); }
};

using log_string = gpustr::basic_string<log_allocator>;

struct custring {
  char *chars;
  uint32_t length;

  __host__ __device__ custring() : chars(nullptr), length(0) {}
  __host__ __device__ custring(const log_string &s) : chars(s.chars), length(s.len) {}

#ifndef GPU_NDEBUG
  /// One value formatted the way make_string would (allocates).
  template <typename T,
            std::enable_if_t<!std::is_same_v<std::decay_t<T>, custring> &&
                                 !std::is_same_v<std::decay_t<T>, log_string>,
                             int> = 0>
  __device__ custring(const T &value)
      : custring(gpustr::make_string(log_allocator{}, value)) {}
#endif

  __host__ __device__ uint32_t get_len() const { return length; }
  __host__ __device__ void set_len(uint32_t new_length) { length = new_length; }
  __host__ __device__ char *data() const { return chars; }
  __host__ __device__ void set_str(char *ext_chars) { chars = ext_chars; }
  __host__ __device__ gpustr::str_view view() const { return gpustr::str_view(chars, length); }
  __host__ __device__ const char *c_str() const { return chars ? chars : ""; }

  __device__ void print_info() const {
    if (length == 0) printf("String has no length.\n");
    else printf("String has length %u, first char %c\n", length, chars[0]);
  }

  __device__ void print_string_device() const { printf("%s", c_str()); }

  /// Free the characters (once per allocation) and reset to empty.
  __device__ void release_string() {
#ifndef GPU_NDEBUG
    if (chars != nullptr) hfree(chars);
#endif
    chars = nullptr;
    length = 0;
  }

#ifndef GPU_NDEBUG
  /// A new string holding this followed by `other`; neither input is freed.
  __device__ custring operator+(const custring &other) const {
    return custring(gpustr::make_string(log_allocator{}, view(), other.view()));
  }
  __device__ custring operator+(const char *ext_str) const {
    return custring(gpustr::make_string(log_allocator{}, view(), ext_str));
  }
#endif
};

#ifdef GPU_NDEBUG

// Logging compiled out: no strings are built.
template <typename... Args>
__device__ custring make_string(Args...) {
  return custring();
}

#else

/// Format all arguments, in order, into one string from the log allocator.
template <typename... Args>
__device__ custring make_string(Args... all_args) {
  return custring(gpustr::make_string(log_allocator{}, all_args...));
}

#endif

}  // namespace gpu_error

#endif  // end of string name guard
