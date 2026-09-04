// Tests for for_each_antidiagonal (anti-diagonal wavefront traversal).
// Functors at TU scope per the cudafe stub-generator convention.

#include "stencil_wrapper.h"
#include <andes/andes.cuh>
#include <andes/operations/stencil.cuh>
#include <andes/utils/device_buffer.cuh>
#include "gallatin_allocator_inst.h"

#include <vector>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// Pascal recurrence: grid[i][j] = (i==0||j==0) ? 1 : N + W. Each interior cell
// reads its north and west neighbors, both on the previous anti-diagonal -- so
// correctness depends on the per-diagonal barrier + write visibility.
struct PascalBody {
    int* grid;
    int cols;
    template<typename Ctx>
    __device__ void operator()(Ctx&, int i, int j) const {
        grid[i * cols + j] = (i == 0 || j == 0)
            ? 1
            : grid[(i - 1) * cols + j] + grid[i * cols + (j - 1)];
    }
};

static TestExecutor* make_exec() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();
    return TestExecutor::generate_on_device(32, 4096, 128, 128);
}

// Host reference: same recurrence, row-major.
static std::vector<int> pascal_reference(int rows, int cols) {
    std::vector<int> g(rows * cols, 0);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            g[i * cols + j] = (i == 0 || j == 0)
                ? 1
                : g[(i - 1) * cols + j] + g[i * cols + (j - 1)];
    return g;
}

static int run_pascal(int rows, int cols) {
    TestExecutor* e = make_exec();
    if (!e) { andes_test_free_global_allocator(); return 0; }

    device_buffer<int> grid(rows * cols);
    grid.fill_zero();

    for_each_antidiagonal(e, rows, cols, PascalBody{grid.data(), cols});
    cudaDeviceSynchronize();

    std::vector<int> got = grid.to_host();
    std::vector<int> ref = pascal_reference(rows, cols);
    int ok = (got == ref) ? 1 : 0;

    TestExecutor::free_on_device(e);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return ok;
}

extern "C" int test_stencil_pascal_square() { return run_pascal(5, 5); }   // grid[4][4] == C(8,4) == 70
extern "C" int test_stencil_pascal_rect()   { return run_pascal(3, 5); }   // grid[2][4] == C(6,2) == 15
