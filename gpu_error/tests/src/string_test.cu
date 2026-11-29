// custring / make_string / gpu_log on gpustr: every thread logs a message
// with mixed argument types; the host exports the log and checks each entry.
// Also exercises custring construction, operator+ and release in a kernel.
// Build with USE_ASSERTIONS=ON (otherwise GPU_NDEBUG compiles logging out).

#include <gpu_error/log.cuh>

#include <cstdio>
#include <set>
#include <string>

__device__ unsigned long long g_bad;

__global__ void log_kernel(uint64_t n) {
  const uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (tid >= n) return;
  gpu_log("thread ", tid, " neg ", -(int64_t)tid, " half ", 0.5, " odd ", (bool)(tid & 1));
}

__global__ void string_kernel(uint64_t n) {
  const uint64_t tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
  if (tid >= n) return;
  gpu_error::custring a = gpu_error::make_string("t", tid);
  gpu_error::custring b(-(int64_t)tid);                    // single-value constructor
  gpu_error::custring c = a + b;                           // new string; a and b untouched
  gpu_error::custring d = c + "!";
  gpustr::fixed_string<64> want("t", tid, -(int64_t)tid, "!");
  bool ok = d.view() == want.view() && c.get_len() + 1 == d.get_len() &&
            a.view().drop_front(1).to_u64(~0ull) == tid && b.view().to_i64(1) == -(int64_t)tid;
  gpu_error::custring copy = d;                            // shares characters, no allocation
  ok = ok && copy.data() == d.data();
  a.release_string();
  b.release_string();
  c.release_string();
  d.release_string();
  if (!ok) atomicAdd(&g_bad, 1ull);
}

int main() {
  const uint64_t n = 100000;
  int fail = 0;

  gpu_error::init_gpu_log();

  log_kernel<<<(n + 255) / 256, 256>>>(n);
  cudaDeviceSynchronize();
  auto logs = gpu_error::export_log();
  std::set<std::string> want;
  for (uint64_t t = 0; t < n; ++t)
    want.insert("thread " + std::to_string(t) + " neg " + std::to_string(-(int64_t)t) +
                " half 0.5 odd " + ((t & 1) ? "true" : "false"));
  std::set<std::string> got(logs.begin(), logs.end());
  const bool log_ok = logs.size() == n && got == want;
  std::printf("gpu_log %zu entries: %s\n", logs.size(), log_ok ? "OK" : "FAIL");
  if (!log_ok && !logs.empty()) std::printf("  e.g. '%s'\n", logs[0].c_str());
  fail += !log_ok;

  string_kernel<<<(n + 255) / 256, 256>>>(n);
  cudaError_t e = cudaDeviceSynchronize();
  unsigned long long bad = 0;
  cudaMemcpyFromSymbol(&bad, g_bad, sizeof bad);
  const bool str_ok = e == cudaSuccess && bad == 0;
  std::printf("custring make/+/copy/release: %s (%llu bad%s%s)\n", str_ok ? "OK" : "FAIL", bad,
              e == cudaSuccess ? "" : ", ", e == cudaSuccess ? "" : cudaGetErrorString(e));
  fail += !str_ok;

  gpu_error::free_gpu_log();
  std::printf(fail ? "gpu_error string_test: FAILED\n" : "gpu_error string_test: all passed\n");
  return fail ? 1 : 0;
}
