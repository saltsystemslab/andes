// Edge-parallel CSR neighbor iteration: for_each_csr_neighbor calls body(ctx,u,v)
// for every edge, spreading work per-edge (not per-vertex) so hub vertices don't
// serialize -- the pattern 16 graph benchmarks otherwise hand-roll.
#include <andes/andes.cuh>   // for_each_csr_neighbor + device_buffer via umbrella
#include <cstdio>
#include <vector>

using namespace andes;
using Exec = Executor<GpuTaskBase*>;

// Sum each vertex's out-neighbor ids (a stand-in for a real gather/relax body).
struct SumNeighbors {
    int* out;
    template<typename Ctx>
    __device__ void operator()(Ctx& ctx, int u, int v) const {
        atomicAdd(&out[u], v);
    }
};

int main() {
    scoped_runtime rt(8ULL << 30);
    auto* exec = Exec::generate_on_device(32, 4096, 128, 128);
    if (!exec) { std::printf("executor build failed\n"); return 1; }

    // 4 vertices; vertex 2 is a hub (3 neighbors), vertex 3 has none.
    //   0->{1,3}  1->{2}  2->{0,1,3}  3->{}
    std::vector<int> row_off = {0, 2, 3, 6, 6};
    std::vector<int> col_idx = {1, 3, 2, 0, 1, 3};
    auto ro = to_device(row_off);
    auto ci = to_device(col_idx);

    device_buffer<int> out(4);
    out.fill_zero();

    for_each_csr_neighbor(exec, ro.data(), ci.data(), /*num_vertices=*/4,
                          SumNeighbors{out.data()});

    std::vector<int> o = out.to_host();
    std::printf("neighbor-id sums: %d %d %d %d (expected 4 2 4 0)\n",
                o[0], o[1], o[2], o[3]);   // 1+3, 2, 0+1+3, {}

    bool ok = o[0] == 4 && o[1] == 2 && o[2] == 4 && o[3] == 0;
    std::printf("verify: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
