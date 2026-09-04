// Anti-diagonal wavefront DP: longest-common-subsequence length, the same
// N/W/NW dependency shape as Smith-Waterman. for_each_antidiagonal sweeps the
// (la+1) x (lb+1) DP table one anti-diagonal at a time -- cells on a diagonal
// run in parallel, and each reads its already-computed N/W/NW neighbors.
#include <andes/andes.cuh>
#include <andes/operations/stencil.cuh>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

struct LcsBody {
    const char* a;    // length la
    const char* b;    // length lb
    int* dp;          // (la+1) x (lb+1), row-major
    int cols;         // lb + 1
    template<typename Ctx>
    __device__ void operator()(Ctx&, int i, int j) const {
        int idx = i * cols + j;
        if (i == 0 || j == 0) { dp[idx] = 0; return; }
        if (a[i - 1] == b[j - 1]) {
            dp[idx] = dp[(i - 1) * cols + (j - 1)] + 1;      // NW
        } else {
            int n = dp[(i - 1) * cols + j];                  // N
            int w = dp[i * cols + (j - 1)];                  // W
            dp[idx] = n > w ? n : w;
        }
    }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(32, 4096, 128, 128);
    if (!exec) { std::printf("executor build failed\n"); return 1; }

    std::string a = "AGCAT";
    std::string b = "GAC";
    int la = (int)a.size(), lb = (int)b.size();
    int rows = la + 1, cols = lb + 1;

    char *da, *db;
    cudaMalloc(&da, la); cudaMalloc(&db, lb);
    cudaMemcpy(da, a.data(), la, cudaMemcpyHostToDevice);
    cudaMemcpy(db, b.data(), lb, cudaMemcpyHostToDevice);

    int* dp;
    cudaMalloc(&dp, sizeof(int) * rows * cols);
    cudaMemset(dp, 0, sizeof(int) * rows * cols);

    for_each_antidiagonal(exec, rows, cols, LcsBody{da, db, dp, cols});

    std::vector<int> h(rows * cols);
    cudaMemcpy(h.data(), dp, sizeof(int) * rows * cols, cudaMemcpyDeviceToHost);
    int lcs = h[la * cols + lb];

    std::printf("LCS(\"%s\", \"%s\") = %d (expected 2)\n", a.c_str(), b.c_str(), lcs);
    std::printf("verify: %s\n", lcs == 2 ? "PASS" : "FAIL");

    cudaFree(da); cudaFree(db); cudaFree(dp);
    return lcs == 2 ? 0 : 1;
}
