// Tests for edge-parallel CSR neighbor iteration (for_each_csr_neighbor).
// Functors at TU scope per the cudafe stub-generator convention.

#include "csr_neighbor_wrapper.h"
#include <andes/andes.cuh>                 // pulls in csr_neighbor + device_buffer
#include <andes/utils/device_buffer.cuh>
#include "gallatin_allocator_inst.h"

#include <vector>

using namespace andes;
using TestExecutor = andes::Executor<andes::GpuTaskBase*>;

// For each edge (u,v): accumulate v into out[u] and bump a global edge counter.
struct EdgeBody {
    int* out;
    int* ecount;
    template<typename Ctx>
    __device__ void operator()(Ctx& ctx, int u, int v) const {
        atomicAdd(&out[u], v);
        atomicAdd(&ecount[0], 1);
    }
};

static TestExecutor* make_csr_exec() {
    andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
    cudaDeviceSynchronize();
    return TestExecutor::generate_on_device(32, 4096, 128, 128);
}

extern "C" int test_csr_neighbor_basic() {
    TestExecutor* e = make_csr_exec();
    if (!e) { andes_test_free_global_allocator(); return 0; }

    // 3 vertices: 0->{1,2}, 1->{0,2,1}, 2->{0}  (6 edges)
    auto ro = to_device(std::vector<int>{0, 2, 5, 6});
    auto ci = to_device(std::vector<int>{1, 2, 0, 2, 1, 0});
    device_buffer<int> out(3);   out.fill_zero();
    device_buffer<int> ecount(1); ecount.fill_zero();

    for_each_csr_neighbor(e, ro.data(), ci.data(), 3, EdgeBody{out.data(), ecount.data()});
    cudaDeviceSynchronize();

    std::vector<int> o = out.to_host();
    std::vector<int> c = ecount.to_host();
    int ok = (c[0] == 6 && o[0] == 3 && o[1] == 3 && o[2] == 0) ? 1 : 0;  // 1+2, 0+2+1, 0

    TestExecutor::free_on_device(e);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return ok;
}

extern "C" int test_csr_neighbor_empty_vertex() {
    TestExecutor* e = make_csr_exec();
    if (!e) { andes_test_free_global_allocator(); return 0; }

    // Vertex 1 has zero degree (empty neighbor list): 0->{1,2}, 1->{}, 2->{0,1}
    auto ro = to_device(std::vector<int>{0, 2, 2, 4});
    auto ci = to_device(std::vector<int>{1, 2, 0, 1});
    device_buffer<int> out(3);   out.fill_zero();
    device_buffer<int> ecount(1); ecount.fill_zero();

    for_each_csr_neighbor(e, ro.data(), ci.data(), 3, EdgeBody{out.data(), ecount.data()});
    cudaDeviceSynchronize();

    std::vector<int> o = out.to_host();
    std::vector<int> c = ecount.to_host();
    int ok = (c[0] == 4 && o[0] == 3 && o[1] == 0 && o[2] == 1) ? 1 : 0;  // 1+2, {}, 0+1

    TestExecutor::free_on_device(e);
    andes_test_free_global_allocator();
    cudaDeviceSynchronize();
    return ok;
}
