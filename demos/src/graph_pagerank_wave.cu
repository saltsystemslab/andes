// PageRank using wave() — self-relaunching kernel, no executor round-trip
// Each wave = one full PageRank iteration across all vertices.
// Convergence checked inside the wave; terminates when diff < epsilon.

#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <andes/andes.cuh>
#include <argparse/argparse.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <gpu_error/progress_bar.cuh>

using namespace andes;
namespace cg = cooperative_groups;

struct PageRankGraph {
    uint32_t  n_verts;
    uint64_t  n_edges;
    uint32_t* row_offsets;
    uint32_t* col_indices;
    float*    ranks;
    float*    new_ranks;
    float*    contributions;
    float*    new_contributions;
    float*    inv_degrees;
};

__device__ PageRankGraph d_pr;
__device__ uint32_t d_pr_iters;
__device__ float* d_pr_diff;  // pointer to device-allocated diff values [0]=prev, [1]=curr

constexpr float DAMPING = 0.85f;
constexpr uint32_t PR_GRAIN = 32;

static std::size_t count_lines(std::istream& is) {
    if (!is || is.bad()) return 0;
    auto state = is.rdstate(); is.clear(); auto pos = is.tellg(); is.seekg(0);
    size_t cnt = std::count(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>(), '\n');
    if (is.tellg() != 0) { is.unget(); if (is.get() != '\n') ++cnt; }
    is.clear(); is.seekg(pos); is.setstate(state);
    return cnt;
}

static PageRankGraph load_directed_snap_graph(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Cannot open " + filename);
    uint64_t line_count = count_lines(file);
    std::vector<std::pair<uint32_t,uint32_t>> edges;
    edges.reserve(line_count);
    std::string line; uint32_t u, v, max_vertex = 0;
    gpu_error::progress_bar bar("Load edges", line_count, 0.01);
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') { bar.increment(); continue; }
        if (sscanf(line.c_str(), "%u %u", &u, &v) != 2) { bar.increment(); continue; }
        if (u == v) { bar.increment(); continue; }
        edges.emplace_back(u, v);
        max_vertex = std::max(max_vertex, std::max(u, v));
        bar.increment();
    }
    uint32_t n_verts = max_vertex;
    std::sort(edges.begin(), edges.end());
    edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
    uint64_t n_edges = edges.size();
    printf("Graph: %u vertices, %llu edges\n", n_verts, (unsigned long long)n_edges);

    std::vector<uint32_t> h_row(n_verts + 1, 0), h_col(n_edges);
    for (uint64_t i = 0; i < n_edges; i++) h_row[edges[i].first - 1 + 1]++;
    for (uint32_t i = 1; i <= n_verts; i++) h_row[i] += h_row[i - 1];
    std::vector<uint32_t> cursor(n_verts, 0);
    for (uint64_t i = 0; i < n_edges; i++) {
        uint32_t s = edges[i].first - 1;
        h_col[h_row[s] + cursor[s]++] = edges[i].second - 1;
    }

    std::vector<float> h_ranks(n_verts, 1.0f / n_verts);
    std::vector<float> h_inv_deg(n_verts);
    std::vector<float> h_contribs(n_verts);
    for (uint32_t i = 0; i < n_verts; i++) {
        uint32_t deg = h_row[i + 1] - h_row[i];
        h_inv_deg[i] = 1.0f / fmaxf((float)deg, 1.0f);
        h_contribs[i] = h_ranks[i] * h_inv_deg[i];
    }

    PageRankGraph g; g.n_verts = n_verts; g.n_edges = n_edges;
    cudaMalloc(&g.row_offsets, (n_verts + 1) * sizeof(uint32_t));
    cudaMalloc(&g.col_indices, n_edges * sizeof(uint32_t));
    cudaMalloc(&g.ranks, n_verts * sizeof(float));
    cudaMalloc(&g.new_ranks, n_verts * sizeof(float));
    cudaMalloc(&g.contributions, n_verts * sizeof(float));
    cudaMalloc(&g.new_contributions, n_verts * sizeof(float));
    cudaMalloc(&g.inv_degrees, n_verts * sizeof(float));
    cudaMemcpy(g.row_offsets, h_row.data(), (n_verts + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(g.col_indices, h_col.data(), n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(g.ranks, h_ranks.data(), n_verts * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(g.new_ranks, 0, n_verts * sizeof(float));
    cudaMemcpy(g.contributions, h_contribs.data(), n_verts * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(g.new_contributions, 0, n_verts * sizeof(float));
    cudaMemcpy(g.inv_degrees, h_inv_deg.data(), n_verts * sizeof(float), cudaMemcpyHostToDevice);
    return g;
}

// Wave functor: each thread processes PR_GRAIN vertices with block<16> cooperative gather.
// Just does computation — no control flow.
struct PageRankWave {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, uint32_t n_verts, uint32_t iteration) {
        if (iteration == 0) {
            // Setup — do nothing, selector will start real work
            ctx.kill_task();
            return wrap();
        }

        auto team = ctx.get_block_team();
        uint32_t lane = ctx.get_block_rank();
        uint32_t base = ctx.get_task_id() * PR_GRAIN;

        const float* __restrict__ contribs = d_pr.contributions;
        const uint32_t* __restrict__ cols = d_pr.col_indices;

        float local_max_diff = 0.0f;

        for (uint32_t g = 0; g < PR_GRAIN; g++) {
            uint32_t v = base + g;
            if (v >= n_verts) break;

            uint32_t start = __ldg(&d_pr.row_offsets[v]);
            uint32_t end   = __ldg(&d_pr.row_offsets[v + 1]);

            float sum = 0.0f;
            for (uint32_t i = start + lane; i < end; i += Ctx::block_size)
                sum += __ldg(&contribs[__ldg(&cols[i])]);

            sum = cg::reduce(team, sum, cg::plus<float>());

            if (lane == 0) {
                float new_rank = (1.0f - DAMPING) / (float)n_verts + DAMPING * sum;
                d_pr.new_ranks[v] = new_rank;
                d_pr.new_contributions[v] = new_rank * __ldg(&d_pr.inv_degrees[v]);
                local_max_diff = fmaxf(local_max_diff, fabsf(new_rank - d_pr.ranks[v]));
            }
        }

        // Accumulate this round's diff via atomicMax
        if (lane == 0 && local_max_diff > 0.0f) {
            int int_val = __float_as_int(local_max_diff);
            int_val = (int_val >= 0) ? int_val : int_val ^ 0x7FFFFFFF;
            atomicMax((int*)&d_pr_diff[1], int_val);
        }

        ctx.kill_task();
        return wrap();
    }
};

// Selector: runs on 1 thread after ALL blocks complete.
// Swaps buffers, reads diff safely, checks convergence.
// Returns 0 to stop, >0 = next thread count.
struct PageRankSelector {
    float epsilon;
    uint32_t max_iters;

    __device__ uint32_t operator()(uint32_t& n_verts, uint32_t& iteration) {
        if (iteration == 0) {
            // Setup: start first real iteration
            iteration = 1;
            return (n_verts + PR_GRAIN - 1) / PR_GRAIN;
        }

        // Swap rank/contribution buffers
        float* tmp = d_pr.ranks;
        d_pr.ranks = d_pr.new_ranks;
        d_pr.new_ranks = tmp;
        tmp = d_pr.contributions;
        d_pr.contributions = d_pr.new_contributions;
        d_pr.new_contributions = tmp;

        d_pr_iters = iteration;

        // Read this round's diff (safe — all blocks done)
        int raw = atomicExch((int*)&d_pr_diff[1], 0);
        float diff = __int_as_float((raw >= 0) ? raw : raw ^ 0x7FFFFFFF);
        d_pr_diff[0] = diff;  // store for host readback

        iteration++;

        if (diff < epsilon || iteration > max_iters) return 0;
        return (n_verts + PR_GRAIN - 1) / PR_GRAIN;
    }
};

int main(int argc, char** argv) {
    argparse::ArgumentParser program("graph_pagerank_wave");
    program.add_argument("--graph_filename", "-g").required();
    program.add_argument("--max_iters", "-m").default_value(100).scan<'i', int>();
    program.add_argument("--epsilon", "-e").default_value(1e-6f).scan<'g', float>();

    try { program.parse_args(argc, argv); }
    catch (const std::exception& e) { std::cerr << e.what() << "\n" << program; return 1; }

    auto graph_filename = program.get<std::string>("--graph_filename");
    int max_iters = program.get<int>("--max_iters");
    float epsilon = program.get<float>("--epsilon");

    printf("=== PageRank Wave Benchmark ===\n");
    printf("Graph: %s, max_iters: %d, epsilon: %e\n\n", graph_filename.c_str(), max_iters, epsilon);

    andes::init_global_allocator(30ULL * 1024 * 1024 * 1024, 42);

    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    ExecutorType* executor = ExecutorType::generate_on_device(32, 100'000'000, 25'000ULL, 16384);
    cudaDeviceSynchronize();

    auto graph = load_directed_snap_graph(graph_filename);
    cudaMemcpyToSymbol(d_pr, &graph, sizeof(PageRankGraph));
    uint32_t zero = 0;
    cudaMemcpyToSymbol(d_pr_iters, &zero, sizeof(uint32_t));

    // Allocate diff double-buffer: [0]=prev (init to large), [1]=curr (init to 0)
    float* h_diff_ptr;
    float h_diff_init[2] = {1.0f, 0.0f};
    cudaMalloc(&h_diff_ptr, 2 * sizeof(float));
    cudaMemcpy(h_diff_ptr, h_diff_init, 2 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpyToSymbol(d_pr_diff, &h_diff_ptr, sizeof(float*));
    cudaDeviceSynchronize();

    uint32_t n_tasks = (graph.n_verts + PR_GRAIN - 1) / PR_GRAIN;

    auto pr_flow = flow(executor)
        .wave(PageRankWave{}, wave_sync(PageRankSelector{epsilon, (uint32_t)max_iters})).block<16>()
        .finalize();

    pr_flow.submit(graph.n_verts, 0U);  // iteration 0 = setup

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

    uint32_t iters;
    cudaMemcpyFromSymbol(&iters, d_pr_iters, sizeof(uint32_t));
    cudaMemcpyFromSymbol(&graph, d_pr, sizeof(PageRankGraph));

    printf("Iterations: %u\n", iters);
    printf("Total time: %.3f ms\n", ms);
    printf("Avg/iter:   %.3f ms\n", ms / fmaxf((float)iters, 1.0f));
    printf("Throughput: %.2f M-edges/s/iter\n",
           (double)graph.n_edges / (ms / fmaxf((float)iters, 1.0f)) / 1000.0);

    // Top-10
    std::vector<float> h_ranks(graph.n_verts);
    cudaMemcpy(h_ranks.data(), graph.ranks, graph.n_verts * sizeof(float), cudaMemcpyDeviceToHost);
    std::vector<uint32_t> idx(graph.n_verts);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
        [&](uint32_t a, uint32_t b) { return h_ranks[a] > h_ranks[b]; });
    printf("\nTop-10:\n");
    for (int i = 0; i < 10 && i < (int)graph.n_verts; i++)
        printf("  Vertex %7u : PR = %.8f\n", idx[i] + 1, h_ranks[idx[i]]);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(graph.row_offsets);
    cudaFree(graph.col_indices);
    cudaFree(graph.ranks);
    cudaFree(graph.new_ranks);
    cudaFree(graph.contributions);
    cudaFree(graph.new_contributions);
    cudaFree(graph.inv_degrees);
    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
    return 0;
}
