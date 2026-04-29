#include <cuda_runtime.h>
#include <cstdio>
#include <andes/andes.cuh>
#include <argparse/argparse.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <gpu_error/progress_bar.cuh>

using namespace andes;

constexpr uint32_t GRAIN = 8;

struct GraphCSR {
    uint32_t n_verts;
    uint64_t n_edges;
    uint32_t* row_offsets;
    uint32_t* col_indices;
    uint32_t* round_found;
};

std::size_t count_line(std::istream& is) {
    if (!is || is.bad()) return 0;
    auto state = is.rdstate();
    is.clear();
    auto pos = is.tellg();
    is.seekg(0);
    size_t cnt = std::count(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>(), '\n');
    if (is.tellg() != 0) { is.unget(); if (is.get() != '\n') ++cnt; }
    is.clear(); is.seekg(pos); is.setstate(state);
    return cnt;
}

GraphCSR load_snap_graph(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Failed to open file");
    uint64_t line_count = count_line(file);
    std::vector<uint32_t> src_vec, dst_vec;
    std::string line; uint32_t u, v, max_vertex = 0;
    gpu_error::progress_bar bar("Load graph", line_count, .01);
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        sscanf(line.c_str(), "%u %u", &u, &v);
        if (u < v) { src_vec.push_back(u); dst_vec.push_back(v); }
        max_vertex = std::max(max_vertex, std::max(u, v));
        bar.increment();
    }
    uint32_t n_verts = max_vertex;
    uint64_t n_edges = src_vec.size();
    printf("Graph: %u vertices, %llu edges\n", n_verts, (unsigned long long)n_edges);
    std::vector<uint32_t> order(n_edges);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return src_vec[a] < src_vec[b] || (src_vec[a] == src_vec[b] && dst_vec[a] < dst_vec[b]);
    });
    std::vector<uint32_t> h_row(n_verts + 1, 0), h_col(n_edges);
    for (uint64_t i = 0; i < n_edges; i++) h_row[src_vec[order[i]] - 1 + 1]++;
    for (uint32_t i = 1; i <= n_verts; i++) h_row[i] += h_row[i - 1];
    std::vector<uint32_t> cursor(n_verts, 0);
    for (uint64_t i = 0; i < n_edges; i++) {
        uint32_t s = src_vec[order[i]] - 1;
        h_col[h_row[s] + cursor[s]++] = dst_vec[order[i]] - 1;
    }
    GraphCSR g; g.n_verts = n_verts; g.n_edges = n_edges;
    cudaMalloc(&g.row_offsets, (n_verts + 1) * sizeof(uint32_t));
    cudaMalloc(&g.col_indices, n_edges * sizeof(uint32_t));
    cudaMalloc(&g.round_found, n_verts * sizeof(uint32_t));
    cudaMemcpy(g.row_offsets, h_row.data(), (n_verts + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(g.col_indices, h_col.data(), n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemset(g.round_found, 0xFF, n_verts * sizeof(uint32_t));
    return g;
}

__device__ GraphCSR d_graph;

// SSSP functor — coarse-grained with __ldg and early exit
// Each frontier entry = one thread processing [start, end) edges
// Graph accessed via __device__ global to minimize frontier entry size
struct SSSPFrontier {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t start, uint32_t end, uint32_t round) {
        for (uint32_t i = start; i < end; i++) {
            uint32_t neighbor = __ldg(&d_graph.col_indices[i]);
            if (__ldg(&d_graph.round_found[neighbor]) != ~0U) continue;
            bool claimed = atomicCAS(&d_graph.round_found[neighbor], ~0U, round) == ~0U;
            if (claimed) {
                uint32_t nstart = __ldg(&d_graph.row_offsets[neighbor]);
                uint32_t nend = __ldg(&d_graph.row_offsets[neighbor + 1]);
                uint32_t nstride = nend - nstart;
                if (nstride > 0) {
                    uint32_t n_threads = (nstride + GRAIN - 1) / GRAIN;
                    uint32_t base = ctx.reserve(n_threads);
                    for (uint32_t t = 0; t < n_threads; t++) {
                        uint32_t t_start = nstart + t * GRAIN;
                        uint32_t t_end = min(t_start + GRAIN, nend);
                        ctx.write(base + t, t_start, t_end, round + 1);
                    }
                }
            }
        }

        ctx.kill_task();
        return wrap();
    }
};

// Capacity functor — determines frontier buffer size from initial args
struct SSSPCapacity {
    __device__ uint32_t operator()(uint32_t start, uint32_t end, uint32_t round) {
        return (uint32_t)((d_graph.n_edges + GRAIN - 1) / GRAIN);
    }
};

// Graph-in-args variant: GraphCSR passed per frontier entry
struct SSSPFrontierWithGraph {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, GraphCSR graph, uint32_t start, uint32_t end, uint32_t round) {
        for (uint32_t i = start; i < end; i++) {
            uint32_t neighbor = __ldg(&graph.col_indices[i]);
            if (__ldg(&graph.round_found[neighbor]) != ~0U) continue;
            bool claimed = atomicCAS(&graph.round_found[neighbor], ~0U, round) == ~0U;
            if (claimed) {
                uint32_t nstart = __ldg(&graph.row_offsets[neighbor]);
                uint32_t nend = __ldg(&graph.row_offsets[neighbor + 1]);
                uint32_t nstride = nend - nstart;
                if (nstride > 0) {
                    uint32_t n_threads = (nstride + GRAIN - 1) / GRAIN;
                    uint32_t base = ctx.reserve(n_threads);
                    for (uint32_t t = 0; t < n_threads; t++) {
                        uint32_t t_start = nstart + t * GRAIN;
                        uint32_t t_end = min(t_start + GRAIN, nend);
                        ctx.write(base + t, graph, t_start, t_end, round + 1);
                    }
                }
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

struct SSSPCapacityWithGraph {
    __device__ uint32_t operator()(GraphCSR graph, uint32_t start, uint32_t end, uint32_t round) {
        return (uint32_t)((graph.n_edges + GRAIN - 1) / GRAIN);
    }
};

int main(int argc, char** argv) {
    argparse::ArgumentParser program("sssp_frontier");
    program.add_argument("--graph_filename", "-g").required();

    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    auto graph_filename = program.get<std::string>("--graph_filename");

    andes::init_global_allocator(30ULL * 1024 * 1024 * 1024, 42);

    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    ExecutorType* executor = ExecutorType::generate_on_device(32, 100'000'000, 500'000ULL, 1024, 128);
    cudaDeviceSynchronize();

    auto graph = load_snap_graph(graph_filename);
    cudaDeviceSynchronize();

    // Seed: vertex 0 discovered, expand its neighbors
    uint32_t v0_offsets[2];
    cudaMemcpy(v0_offsets, graph.row_offsets, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint32_t v0_start = v0_offsets[0];
    uint32_t v0_end = v0_offsets[1];

    printf("Vertex 0: %u edges\n", v0_end - v0_start);

    auto sssp_flow = flow(executor)
        .frontier(SSSPFrontier{}, SSSPCapacity{})
        .finalize();

    // Reset and seed
    cudaMemset(graph.round_found, 0xFF, graph.n_verts * sizeof(uint32_t));
    uint32_t zero = 0;
    cudaMemcpy(graph.round_found, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_graph, &graph, sizeof(GraphCSR));
    cudaDeviceSynchronize();

    // Submit with just (start, end, round) — graph is in device global
    sssp_flow.submit(v0_start, v0_end, 1U);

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
    printf("SSSP frontier: %.3f ms\n", ms);

    // Verify
    std::vector<uint32_t> h_round(graph.n_verts);
    cudaMemcpy(h_round.data(), graph.round_found, graph.n_verts * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint32_t discovered = 0, max_round = 0;
    for (uint32_t i = 0; i < graph.n_verts; i++) {
        if (h_round[i] != ~0U) { discovered++; max_round = std::max(max_round, h_round[i]); }
    }
    printf("Discovered: %u / %u vertices, max round: %u\n", discovered, graph.n_verts, max_round);

    // Test 2: graph passed in args (larger frontier entries)
    {
        auto sssp_flow2 = flow(executor)
            .frontier(SSSPFrontierWithGraph{}, SSSPCapacityWithGraph{})
            .finalize();

        cudaMemset(graph.round_found, 0xFF, graph.n_verts * sizeof(uint32_t));
        uint32_t zero2 = 0;
        cudaMemcpy(graph.round_found, &zero2, sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaMemcpyToSymbol(d_graph, &graph, sizeof(GraphCSR));
        cudaDeviceSynchronize();

        sssp_flow2.submit(graph, v0_start, v0_end, 1U);

        cudaEvent_t s2, e2;
        cudaEventCreate(&s2);
        cudaEventCreate(&e2);
        cudaDeviceSynchronize();

        cudaEventRecord(s2);
        executor->launch_tasks();
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);

        float ms2 = 0;
        cudaEventElapsedTime(&ms2, s2, e2);
        printf("SSSP frontier (graph in args): %.3f ms\n", ms2);

        std::vector<uint32_t> h_round2(graph.n_verts);
        cudaMemcpy(h_round2.data(), graph.round_found, graph.n_verts * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        uint32_t disc2 = 0, mr2 = 0;
        for (uint32_t i = 0; i < graph.n_verts; i++) {
            if (h_round2[i] != ~0U) { disc2++; mr2 = std::max(mr2, h_round2[i]); }
        }
        printf("Discovered: %u / %u vertices, max round: %u\n", disc2, graph.n_verts, mr2);

        cudaEventDestroy(s2);
        cudaEventDestroy(e2);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    ExecutorType::free_on_device(executor);
    cudaFree(graph.row_offsets);
    cudaFree(graph.col_indices);
    cudaFree(graph.round_found);
    andes::free_global_allocator();
    return 0;
}
