// Borůvka MST using wave() — self-relaunching kernel, no executor round-trip
// Each wave = one Borůvka phase. Phases cycle: Reset(0) → FindMin(1) → Merge(2) → Compress(3)
// After Compress, check convergence (changed flag from previous iteration).

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <andes/andes.cuh>
#include <argparse/argparse.hpp>
#include <fstream>
#include <string>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>
#include <gpu_error/progress_bar.cuh>

using namespace andes;

#define TRACK_EDGE_WEIGHTS 1

struct MSTData {
    uint32_t n_verts;
    uint32_t n_edges;
    uint32_t* row_offsets;
    uint32_t* col_indices;
    uint32_t* weights;
    unsigned long long* col_weight;
    uint32_t* parent;
    unsigned long long* min_edge;
    unsigned long long* mst_weight;
    float* mst_weight_f;
    uint32_t* mst_edge_count;
    uint32_t* changed;
};

__device__ MSTData d_mst;

static constexpr uint32_t EDGE_GRAIN = 128;
static constexpr uint32_t COMPRESS_GRAIN = 64;
static constexpr uint32_t MERGE_GRAIN = 64;
static constexpr uint32_t RESET_GRAIN = 256;

__device__ __forceinline__ uint32_t find_root(uint32_t* parent, uint32_t x) {
    while (true) {
        uint32_t p = parent[x];
        if (p == x) return x;
        uint32_t gp = parent[p];
        parent[x] = gp;
        x = gp;
    }
}

__device__ __forceinline__ uint32_t find_root_ro(const uint32_t* parent, uint32_t x) {
    while (true) {
        uint32_t p = __ldg(&parent[x]);
        if (p == x) return x;
        x = p;
    }
}

__device__ __forceinline__ uint32_t find_source_vertex(const uint32_t* row_offsets, uint32_t n_verts, uint32_t edge_idx) {
    uint32_t lo = 0, hi = n_verts;
    while (lo < hi) {
        uint32_t mid = (lo + hi) / 2;
        if (__ldg(&row_offsets[mid + 1]) <= edge_idx) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint32_t edge_weight_dev(uint32_t u, uint32_t v) {
    uint32_t lo = min(u, v), hi = max(u, v);
    uint32_t h = lo * 2654435761u ^ hi * 2246822519u;
    return (h & 0x00FFFFFF) + 1;
}

// Wave functor: dispatches based on phase, just does work.
struct BoruvkaWave {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t phase) {
        uint32_t tid = ctx.get_task_id();

        if (phase == 255) {
            // Setup — do nothing, selector will start real work
        }
        else if (phase == 0) {
            uint32_t v_start = tid * RESET_GRAIN;
            uint32_t v_end = min(v_start + RESET_GRAIN, d_mst.n_verts);
            for (uint32_t v = v_start; v < v_end; v++)
                d_mst.min_edge[v] = ULLONG_MAX;
            if (tid == 0) *d_mst.changed = 0;
        }
        else if (phase == 1) {
            uint32_t e_start = tid * EDGE_GRAIN;
            uint32_t e_end = min(e_start + EDGE_GRAIN, d_mst.n_edges);
            if (e_start < d_mst.n_edges) {
                const uint32_t* __restrict__ row_offs = d_mst.row_offsets;
                const unsigned long long* __restrict__ cw = d_mst.col_weight;
                uint32_t cur_src = find_source_vertex(row_offs, d_mst.n_verts, e_start);
                uint32_t cur_src_end = __ldg(&row_offs[cur_src + 1]);
                uint32_t comp_v = __ldg(&d_mst.parent[cur_src]);
                unsigned long long local_min = ULLONG_MAX;
                for (uint32_t e = e_start; e < e_end; e++) {
                    if (e >= cur_src_end) {
                        if (local_min != ULLONG_MAX) {
                            atomicMin(&d_mst.min_edge[comp_v], local_min);
                            local_min = ULLONG_MAX;
                        }
                        cur_src++;
                        while (cur_src < d_mst.n_verts && __ldg(&row_offs[cur_src]) == __ldg(&row_offs[cur_src + 1])) cur_src++;
                        if (cur_src >= d_mst.n_verts) break;
                        cur_src_end = __ldg(&row_offs[cur_src + 1]);
                        comp_v = __ldg(&d_mst.parent[cur_src]);
                    }
                    unsigned long long packed = __ldg(&cw[e]);
                    uint32_t dst = (uint32_t)(packed & 0xFFFFFFFFULL);
                    uint32_t comp_dst = find_root_ro(d_mst.parent, dst);
                    if (comp_v != comp_dst && packed < local_min)
                        local_min = packed;
                }
                if (local_min != ULLONG_MAX)
                    atomicMin(&d_mst.min_edge[comp_v], local_min);
            }
        }
        else if (phase == 2) {
            uint32_t v_start = tid * MERGE_GRAIN;
            uint32_t v_end = min(v_start + MERGE_GRAIN, d_mst.n_verts);
            for (uint32_t v = v_start; v < v_end; v++) {
                if (d_mst.parent[v] != v) continue;
                unsigned long long packed = d_mst.min_edge[v];
                if (packed == ULLONG_MAX) continue;
                uint32_t weight = (uint32_t)(packed >> 32);
                uint32_t other_comp = (uint32_t)(packed & 0xFFFFFFFFULL);
                uint32_t root_me = find_root(d_mst.parent, v);
                uint32_t root_other = find_root(d_mst.parent, other_comp);
                if (root_me != root_other) {
                    uint32_t lo = min(root_me, root_other);
                    uint32_t hi = max(root_me, root_other);
                    uint32_t old = atomicCAS(&d_mst.parent[hi], hi, lo);
                    if (old == hi) {
                        #if TRACK_EDGE_WEIGHTS
                        atomicAdd(d_mst.mst_weight, (unsigned long long)weight);
                        atomicAdd(d_mst.mst_weight_f, __uint_as_float(weight));
                        atomicAdd(d_mst.mst_edge_count, 1u);
                        #endif
                        *d_mst.changed = 1U;
                    }
                }
            }
        }
        else if (phase == 3) {
            uint32_t v_start = tid * COMPRESS_GRAIN;
            uint32_t v_end = min(v_start + COMPRESS_GRAIN, d_mst.n_verts);
            for (uint32_t v = v_start; v < v_end; v++)
                d_mst.parent[v] = find_root(d_mst.parent, v);
        }

        ctx.kill_task();
        return wrap();
    }
};

// Selector: advances phase, returns next thread count.
// Runs on 1 thread after all blocks complete — safe to read changed flag.
struct BoruvkaSelector {
    __device__ uint32_t operator()(uint32_t& phase) {
        if (phase == 255) {
            // Setup: first real phase is Reset
            phase = 0;
            return (d_mst.n_verts + RESET_GRAIN - 1) / RESET_GRAIN;
        } else if (phase == 0) {
            phase = 1;
            return (d_mst.n_edges + EDGE_GRAIN - 1) / EDGE_GRAIN;
        } else if (phase == 1) {
            phase = 2;
            return (d_mst.n_verts + MERGE_GRAIN - 1) / MERGE_GRAIN;
        } else if (phase == 2) {
            phase = 3;
            return (d_mst.n_verts + COMPRESS_GRAIN - 1) / COMPRESS_GRAIN;
        } else {
            // Phase 3 done — check convergence
            if (*d_mst.changed) {
                phase = 0;
                return (d_mst.n_verts + RESET_GRAIN - 1) / RESET_GRAIN;
            }
            return 0;  // converged
        }
    }
};

// ============================================================================
// Graph loading (same as original)
// ============================================================================

static std::size_t count_lines(std::istream& is) {
    if (!is || is.bad()) return 0;
    auto state = is.rdstate(); is.clear(); auto pos = is.tellg(); is.seekg(0);
    size_t cnt = std::count(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>(), '\n');
    is.clear(); is.seekg(pos); is.setstate(state);
    return cnt;
}

__host__ __device__ uint32_t edge_weight(uint32_t u, uint32_t v) {
    uint32_t lo = min(u, v), hi = max(u, v);
    uint32_t h = lo * 2654435761u ^ hi * 2246822519u;
    return (h & 0x00FFFFFF) + 1;
}

MSTData load_snap_graph(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Failed to open file: " + filename);
    uint64_t line_count = count_lines(file);
    struct DirEdge { uint32_t src, dst; };
    std::vector<DirEdge> dir_edges;
    dir_edges.reserve(line_count * 2);
    std::string line; uint32_t u, v, max_vertex = 0;
    gpu_error::progress_bar bar("Load graph", line_count, 0.01);
    while (std::getline(file, line)) {
        bar.increment();
        if (line.empty() || line[0] == '#') continue;
        if (sscanf(line.c_str(), "%u %u", &u, &v) != 2) continue;
        if (u == v) continue;
        dir_edges.push_back({u, v});
        dir_edges.push_back({v, u});
        max_vertex = std::max(max_vertex, std::max(u, v));
    }
    std::sort(dir_edges.begin(), dir_edges.end(), [](const DirEdge& a, const DirEdge& b) {
        return a.src < b.src || (a.src == b.src && a.dst < b.dst);
    });
    auto last = std::unique(dir_edges.begin(), dir_edges.end(), [](const DirEdge& a, const DirEdge& b) {
        return a.src == b.src && a.dst == b.dst;
    });
    dir_edges.erase(last, dir_edges.end());
    uint32_t n_verts = max_vertex;
    uint32_t n_edges = (uint32_t)dir_edges.size();
    printf("Graph: %u vertices, %u directed edges\n", n_verts, n_edges);
    std::vector<uint32_t> h_row(n_verts + 1, 0), h_col(n_edges), h_w(n_edges);
    std::vector<unsigned long long> h_cw(n_edges);
    for (uint32_t i = 0; i < n_edges; i++) h_row[dir_edges[i].src - 1 + 1]++;
    for (uint32_t i = 1; i <= n_verts; i++) h_row[i] += h_row[i - 1];
    std::vector<uint32_t> cursor(n_verts, 0);
    for (uint32_t i = 0; i < n_edges; i++) {
        uint32_t s = dir_edges[i].src - 1, d = dir_edges[i].dst - 1;
        uint32_t pos = h_row[s] + cursor[s]++;
        h_col[pos] = d;
        uint32_t w = edge_weight(s, d);
        h_w[pos] = w;
        h_cw[pos] = ((unsigned long long)w << 32) | (unsigned long long)d;
    }
    MSTData mst; mst.n_verts = n_verts; mst.n_edges = n_edges;
    cudaMalloc(&mst.row_offsets, (n_verts + 1) * sizeof(uint32_t));
    cudaMalloc(&mst.col_indices, n_edges * sizeof(uint32_t));
    cudaMalloc(&mst.weights, n_edges * sizeof(uint32_t));
    cudaMalloc(&mst.col_weight, n_edges * sizeof(unsigned long long));
    cudaMalloc(&mst.parent, n_verts * sizeof(uint32_t));
    cudaMalloc(&mst.min_edge, n_verts * sizeof(unsigned long long));
    cudaMalloc(&mst.mst_weight, sizeof(unsigned long long));
    cudaMalloc(&mst.mst_weight_f, sizeof(float));
    cudaMalloc(&mst.mst_edge_count, sizeof(uint32_t));
    cudaMalloc(&mst.changed, sizeof(uint32_t));
    cudaMemcpy(mst.row_offsets, h_row.data(), (n_verts + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(mst.col_indices, h_col.data(), n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(mst.weights, h_w.data(), n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(mst.col_weight, h_cw.data(), n_edges * sizeof(unsigned long long), cudaMemcpyHostToDevice);
    return mst;
}

int main(int argc, char** argv) {
    argparse::ArgumentParser program("graph_mst_wave");
    program.add_argument("--graph_filename", "-g").required();

    try { program.parse_args(argc, argv); }
    catch (const std::exception& e) { std::cerr << e.what() << "\n" << program; return 1; }

    auto graph_filename = program.get<std::string>("--graph_filename");

    andes::init_global_allocator(30ULL * 1024 * 1024 * 1024, 42);
    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    ExecutorType* executor = ExecutorType::generate_on_device(32, 100'000'000, 25'000ULL, 16384);
    cudaDeviceSynchronize();

    auto mst = load_snap_graph(graph_filename);
    uint32_t n_verts = mst.n_verts;

    std::vector<uint32_t> h_parent(n_verts);
    std::iota(h_parent.begin(), h_parent.end(), 0);
    cudaMemcpy(mst.parent, h_parent.data(), n_verts * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemset(mst.mst_weight, 0, sizeof(unsigned long long));
    cudaMemset(mst.mst_weight_f, 0, sizeof(float));
    cudaMemset(mst.mst_edge_count, 0, sizeof(uint32_t));
    cudaMemcpyToSymbol(d_mst, &mst, sizeof(MSTData));
    cudaDeviceSynchronize();

    // Start with Reset phase (phase=0), prev_changed=1 to force first iteration
    uint32_t n_reset_tasks = (n_verts + RESET_GRAIN - 1) / RESET_GRAIN;

    auto mst_flow = flow(executor)
        .wave(BoruvkaWave{}, BoruvkaSelector{})
        .finalize();

    mst_flow.submit(255U);  // phase=255 (setup — selector will start Reset)

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaDeviceSynchronize();

    cudaEventRecord(start);
    executor->launch_tasks();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);

    unsigned long long gpu_weight;
    float gpu_weight_f;
    uint32_t gpu_edge_count;
    cudaMemcpy(&gpu_weight, mst.mst_weight, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gpu_weight_f, mst.mst_weight_f, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gpu_edge_count, mst.mst_edge_count, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    printf("\n=== GPU Boruvka MST (wave) ===\n");
    printf("  Vertices:   %u\n", n_verts);
    printf("  Edges:      %u\n", mst.n_edges);
    printf("  MST weight: %llu (float: %f)\n", (unsigned long long)gpu_weight, gpu_weight_f);
    printf("  MST edges:  %u (expected %u)\n", gpu_edge_count, n_verts - 1);
    printf("  Time:       %.3f ms\n", ms);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(mst.row_offsets); cudaFree(mst.col_indices); cudaFree(mst.weights);
    cudaFree(mst.col_weight); cudaFree(mst.parent); cudaFree(mst.min_edge);
    cudaFree(mst.mst_weight); cudaFree(mst.mst_weight_f); cudaFree(mst.mst_edge_count);
    cudaFree(mst.changed);
    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
    return 0;
}
