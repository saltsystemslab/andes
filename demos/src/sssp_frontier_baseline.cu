#include <cuda_runtime.h>
#include <cstdio>
#include <argparse/argparse.hpp>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <gpu_error/progress_bar.cuh>
#include <andes/utils/global_allocator.cuh>

// Standalone double-buffered frontier SSSP — no Andes executor overhead.
// This establishes the performance ceiling for a frontier-based recurse optimization.

constexpr uint32_t GRAIN = 8;
constexpr uint32_t BLOCK_SIZE = 256;

struct GraphCSR {
    uint32_t n_verts;
    uint64_t n_edges;
    uint32_t* row_offsets;
    uint32_t* col_indices;
    uint32_t* round_found;
};

// Each frontier entry: the args that would be passed to the functor
struct FrontierEntry {
    uint32_t start;
    uint32_t end;
    uint32_t round;
};

// Double-buffered frontier
struct FrontierState {
    FrontierEntry* buffers[2];
    uint32_t* counts;       // counts[0], counts[1] — device-side atomic counters
    uint32_t capacity;
    uint32_t active;        // which buffer is current (host-tracked for kernel launch)
};

std::size_t count_line(std::istream& is) {
    if (!is || is.bad()) return 0;
    auto state_backup = is.rdstate();
    is.clear();
    auto pos_backup = is.tellg();
    is.seekg(0);
    size_t lf_cnt = std::count(std::istreambuf_iterator<char>(is), std::istreambuf_iterator<char>(), '\n');
    size_t line_cnt = lf_cnt;
    if (is.tellg() != 0) { is.unget(); if (is.get() != '\n') ++line_cnt; }
    is.clear();
    is.seekg(pos_backup);
    is.setstate(state_backup);
    return line_cnt;
}

GraphCSR load_snap_graph(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) throw std::runtime_error("Failed to open file");

    uint64_t line_count = count_line(file);
    std::vector<uint32_t> src_vec, dst_vec;
    std::string line;
    uint32_t u, v, max_vertex = 0;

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

    std::vector<uint32_t> h_row_offsets(n_verts + 1, 0);
    std::vector<uint32_t> h_col_indices(n_edges);

    for (uint64_t i = 0; i < n_edges; i++)
        h_row_offsets[src_vec[order[i]] - 1 + 1]++;
    for (uint32_t i = 1; i <= n_verts; i++)
        h_row_offsets[i] += h_row_offsets[i - 1];

    std::vector<uint32_t> cursor(n_verts, 0);
    for (uint64_t i = 0; i < n_edges; i++) {
        uint32_t s = src_vec[order[i]] - 1;
        h_col_indices[h_row_offsets[s] + cursor[s]++] = dst_vec[order[i]] - 1;
    }

    GraphCSR g;
    g.n_verts = n_verts;
    g.n_edges = n_edges;
    cudaMalloc(&g.row_offsets, (n_verts + 1) * sizeof(uint32_t));
    cudaMalloc(&g.col_indices, n_edges * sizeof(uint32_t));
    cudaMalloc(&g.round_found, n_verts * sizeof(uint32_t));
    cudaMemcpy(g.row_offsets, h_row_offsets.data(), (n_verts + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(g.col_indices, h_col_indices.data(), n_edges * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemset(g.round_found, ~0, n_verts * sizeof(uint32_t));
    return g;
}

// The SSSP kernel — reads from current frontier, writes children to next frontier.
// Equivalent to V_CoarseLdgEarlyExit<8>.
__global__ void sssp_frontier_kernel(
    GraphCSR graph,
    FrontierEntry* current,
    uint32_t n_entries,
    FrontierEntry* next,
    uint32_t* next_count,
    uint32_t next_capacity
) {
    uint64_t global_tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;

    // Each frontier entry has (start, end, round) and covers ceil((end-start)/GRAIN) threads
    // We need to map global_tid -> (entry_index, local_tid)
    // But entries have variable thread counts, so we use a flat approach:
    // each thread scans to find its entry. For simplicity, we use one thread per GRAIN elements
    // within each entry, and entries are expanded at submission time.

    // Simpler: each frontier entry = one "task" with n_threads = ceil((end-start)/GRAIN)
    // We launch enough threads to cover all tasks. Each thread figures out which entry it belongs to.
    // But that requires prefix sums...

    // Simplest viable approach: each frontier entry gets exactly 1 thread.
    // That thread processes GRAIN neighbors (coarse-grained).
    // The frontier stores per-thread work items, not per-task.
    if (global_tid >= n_entries) return;

    FrontierEntry entry = current[global_tid];
    uint32_t start = entry.start;
    uint32_t end = entry.end;
    uint32_t round = entry.round;

    for (uint32_t i = start; i < end; i++) {
        uint32_t neighbor = __ldg(&graph.col_indices[i]);
        if (__ldg(&graph.round_found[neighbor]) != ~0U) continue;
        bool claimed = atomicCAS(&graph.round_found[neighbor], ~0U, round) == ~0U;
        if (claimed) {
            uint32_t nstart = __ldg(&graph.row_offsets[neighbor]);
            uint32_t nend = __ldg(&graph.row_offsets[neighbor + 1]);
            uint32_t nstride = nend - nstart;
            if (nstride > 0) {
                // Expand into per-thread work items (GRAIN neighbors each)
                uint32_t n_threads = (nstride + GRAIN - 1) / GRAIN;
                uint32_t base = atomicAdd(next_count, n_threads);
                for (uint32_t t = 0; t < n_threads; t++) {
                    uint32_t t_start = nstart + t * GRAIN;
                    uint32_t t_end = min(t_start + GRAIN, nend);
                    if (base + t < next_capacity) {
                        next[base + t] = FrontierEntry{t_start, t_end, round + 1};
                    }
                }
            }
        }
    }
}

// Forward declaration for mutual recursion
__global__ void sssp_frontier_kernel_cdp(
    GraphCSR graph, FrontierEntry* buf0, FrontierEntry* buf1,
    uint32_t* counts, uint32_t capacity, uint32_t active);

// Controller kernel — runs after all work threads complete, decides relaunch
__global__ void sssp_frontier_controller(
    GraphCSR graph,
    FrontierEntry* buf0,
    FrontierEntry* buf1,
    uint32_t* counts,
    uint32_t capacity,
    uint32_t active     // buffer that was just processed
) {
    uint32_t next_idx = active ^ 1;
    counts[active] = 0;

    uint32_t next_n = counts[next_idx];
    if (next_n > 0) {
        uint32_t n_blocks = (next_n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        sssp_frontier_kernel_cdp<<<n_blocks, BLOCK_SIZE, 0, cudaStreamTailLaunch>>>(
            graph, buf0, buf1, counts, capacity, next_idx);
    }
}

// Self-relaunching version via CDP2
__global__ void sssp_frontier_kernel_cdp(
    GraphCSR graph,
    FrontierEntry* buf0,
    FrontierEntry* buf1,
    uint32_t* counts,  // counts[0] for buf0, counts[1] for buf1
    uint32_t capacity,
    uint32_t active     // which buffer is current
) {
    uint32_t n_entries = counts[active];
    FrontierEntry* current = active == 0 ? buf0 : buf1;
    FrontierEntry* next = active == 0 ? buf1 : buf0;
    uint32_t next_idx = active ^ 1;

    uint64_t global_tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;

    if (global_tid < n_entries) {
        FrontierEntry entry = current[global_tid];

        for (uint32_t i = entry.start; i < entry.end; i++) {
            uint32_t neighbor = __ldg(&graph.col_indices[i]);
            if (__ldg(&graph.round_found[neighbor]) != ~0U) continue;
            bool claimed = atomicCAS(&graph.round_found[neighbor], ~0U, entry.round) == ~0U;
            if (claimed) {
                uint32_t nstart = __ldg(&graph.row_offsets[neighbor]);
                uint32_t nend = __ldg(&graph.row_offsets[neighbor + 1]);
                uint32_t nstride = nend - nstart;
                if (nstride > 0) {
                    uint32_t n_threads = (nstride + GRAIN - 1) / GRAIN;
                    uint32_t base = atomicAdd(&counts[next_idx], n_threads);
                    for (uint32_t t = 0; t < n_threads; t++) {
                        uint32_t t_start = nstart + t * GRAIN;
                        uint32_t t_end = min(t_start + GRAIN, nend);
                        if (base + t < capacity) {
                            next[base + t] = FrontierEntry{t_start, t_end, entry.round + 1};
                        }
                    }
                }
            }
        }
    }

    // Tail-launch controller — runs after ALL blocks of this kernel complete
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sssp_frontier_controller<<<1, 1, 0, cudaStreamTailLaunch>>>(
            graph, buf0, buf1, counts, capacity, active);
    }
}

// ============================================================================
// Variant: one thread per vertex (no GRAIN expansion)
// Each frontier entry = one vertex's full edge range.
// Simpler model — maps directly to how frontier() would work.
// ============================================================================

// Forward declaration
__global__ void sssp_vertex_kernel_cdp(
    GraphCSR graph, FrontierEntry* buf0, FrontierEntry* buf1,
    uint32_t* counts, uint32_t capacity, uint32_t active);

__global__ void sssp_vertex_controller(
    GraphCSR graph,
    FrontierEntry* buf0,
    FrontierEntry* buf1,
    uint32_t* counts,
    uint32_t capacity,
    uint32_t active
) {
    uint32_t next_idx = active ^ 1;
    counts[active] = 0;
    uint32_t next_n = counts[next_idx];
    if (next_n > 0) {
        uint32_t n_blocks = (next_n + BLOCK_SIZE - 1) / BLOCK_SIZE;
        sssp_vertex_kernel_cdp<<<n_blocks, BLOCK_SIZE, 0, cudaStreamTailLaunch>>>(
            graph, buf0, buf1, counts, capacity, next_idx);
    }
}

__global__ void sssp_vertex_kernel_cdp(
    GraphCSR graph,
    FrontierEntry* buf0,
    FrontierEntry* buf1,
    uint32_t* counts,
    uint32_t capacity,
    uint32_t active
) {
    uint32_t n_entries = counts[active];
    FrontierEntry* current = active == 0 ? buf0 : buf1;
    FrontierEntry* next = active == 0 ? buf1 : buf0;
    uint32_t next_idx = active ^ 1;

    uint64_t global_tid = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (global_tid >= n_entries) return;

    FrontierEntry entry = current[global_tid];

    // One thread processes ALL edges of this vertex range
    for (uint32_t i = entry.start; i < entry.end; i++) {
        uint32_t neighbor = __ldg(&graph.col_indices[i]);
        if (__ldg(&graph.round_found[neighbor]) != ~0U) continue;
        bool claimed = atomicCAS(&graph.round_found[neighbor], ~0U, entry.round) == ~0U;
        if (claimed) {
            uint32_t nstart = __ldg(&graph.row_offsets[neighbor]);
            uint32_t nend = __ldg(&graph.row_offsets[neighbor + 1]);
            if (nend != nstart) {
                // One entry per claimed vertex — no GRAIN expansion
                uint32_t base = atomicAdd(&counts[next_idx], 1);
                if (base < capacity) {
                    next[base] = FrontierEntry{nstart, nend, entry.round + 1};
                }
            }
        }
    }

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        sssp_vertex_controller<<<1, 1, 0, cudaStreamTailLaunch>>>(
            graph, buf0, buf1, counts, capacity, active);
    }
}

// Device kernel to allocate frontier buffers via Gallatin
__global__ void alloc_frontier_buffers(FrontierEntry** buf0, FrontierEntry** buf1, uint32_t** counts, uint32_t capacity) {
    *buf0 = (FrontierEntry*)andes::global_malloc(capacity * sizeof(FrontierEntry));
    *buf1 = (FrontierEntry*)andes::global_malloc(capacity * sizeof(FrontierEntry));
    *counts = (uint32_t*)andes::global_malloc(2 * sizeof(uint32_t));
    (*counts)[0] = 0;
    (*counts)[1] = 0;
}

__global__ void free_frontier_buffers(FrontierEntry* buf0, FrontierEntry* buf1, uint32_t* counts) {
    andes::global_free(buf0);
    andes::global_free(buf1);
    andes::global_free(counts);
}

// Device kernel to seed initial frontier
__global__ void seed_frontier(FrontierEntry* buf0, uint32_t* counts, uint32_t v0_start, uint32_t v0_end, uint32_t grain) {
    uint32_t n_initial = (v0_end - v0_start + grain - 1) / grain;
    for (uint32_t t = 0; t < n_initial; t++) {
        uint32_t s = v0_start + t * grain;
        uint32_t e = min(s + grain, v0_end);
        buf0[t] = FrontierEntry{s, e, 1};
    }
    counts[0] = n_initial;
    counts[1] = 0;
}

int main(int argc, char** argv) {
    argparse::ArgumentParser program("sssp_frontier_baseline");
    program.add_argument("--graph_filename", "-g").required();
    program.add_argument("--mode", "-m").default_value(std::string("cdp"))
        .help("Mode: 'host', 'cdp', 'vertex', or 'all'");

    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    auto graph_filename = program.get<std::string>("--graph_filename");
    auto mode = program.get<std::string>("--mode");

    andes::init_global_allocator(30ULL * 1024 * 1024 * 1024, 42);

    auto graph = load_snap_graph(graph_filename);
    cudaDeviceSynchronize();

    // Frontier entries are coarse-grained (GRAIN edges each), so worst case
    // is all edges active in one round: n_edges / GRAIN entries
    uint32_t frontier_capacity = (uint32_t)((graph.n_edges + GRAIN - 1) / GRAIN);

    // Seed info
    uint32_t v0_offsets[2];
    cudaMemcpy(v0_offsets, graph.row_offsets, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    uint32_t v0_start = v0_offsets[0];
    uint32_t v0_end = v0_offsets[1];
    uint32_t v0_stride = v0_end - v0_start;
    uint32_t n_initial = (v0_stride + GRAIN - 1) / GRAIN;

    printf("Initial frontier: %u entries (vertex 0 has %u edges)\n", n_initial, v0_stride);

    // Pre-allocate buffers for host-loop (outside timed section — not what we're measuring)
    FrontierEntry* h_buf0;
    FrontierEntry* h_buf1;
    uint32_t* h_counts_dev;
    cudaMalloc(&h_buf0, frontier_capacity * sizeof(FrontierEntry));
    cudaMalloc(&h_buf1, frontier_capacity * sizeof(FrontierEntry));
    cudaMalloc(&h_counts_dev, 2 * sizeof(uint32_t));

    // Device pointers for Gallatin-allocated buffers (cdp path)
    FrontierEntry** d_buf0_ptr;
    FrontierEntry** d_buf1_ptr;
    uint32_t** d_counts_ptr;
    cudaMalloc(&d_buf0_ptr, sizeof(FrontierEntry*));
    cudaMalloc(&d_buf1_ptr, sizeof(FrontierEntry*));
    cudaMalloc(&d_counts_ptr, sizeof(uint32_t*));

    if (mode == "host" || mode == "all") {
        // Reset graph
        cudaMemset(graph.round_found, 0xFF, graph.n_verts * sizeof(uint32_t));
        cudaDeviceSynchronize();
        uint32_t zero = 0;
        cudaMemcpy(graph.round_found, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        // Build initial frontier on host
        std::vector<FrontierEntry> h_initial(n_initial);
        for (uint32_t t = 0; t < n_initial; t++) {
            uint32_t s = v0_start + t * GRAIN;
            uint32_t e = std::min(s + GRAIN, v0_end);
            h_initial[t] = {s, e, 1};
        }
        cudaMemcpy(h_buf0, h_initial.data(), n_initial * sizeof(FrontierEntry), cudaMemcpyHostToDevice);
        uint32_t init_counts[2] = {n_initial, 0};
        cudaMemcpy(h_counts_dev, init_counts, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);

        {
            uint32_t active = 0;
            uint32_t hc[2] = {n_initial, 0};
            uint32_t round_num = 0;

            while (hc[active] > 0) {
                uint32_t n = hc[active];
                uint32_t n_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
                uint32_t next_idx = active ^ 1;

                uint32_t z = 0;
                cudaMemcpy(h_counts_dev + next_idx, &z, sizeof(uint32_t), cudaMemcpyHostToDevice);

                FrontierEntry* cur = (active == 0) ? h_buf0 : h_buf1;
                FrontierEntry* nxt = (active == 0) ? h_buf1 : h_buf0;

                sssp_frontier_kernel<<<n_blocks, BLOCK_SIZE>>>(
                    graph, cur, n, nxt, h_counts_dev + next_idx, frontier_capacity);
                cudaDeviceSynchronize();

                cudaMemcpy(&hc[next_idx], h_counts_dev + next_idx, sizeof(uint32_t), cudaMemcpyDeviceToHost);
                hc[active] = 0;
                active = next_idx;
                round_num++;
            }
            printf("  Rounds: %u\n", round_num);
        }

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        printf("%-30s %.3f ms\n", "host-loop", ms);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        std::vector<uint32_t> h_round(graph.n_verts);
        cudaMemcpy(h_round.data(), graph.round_found, graph.n_verts * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        uint32_t discovered = 0, max_round = 0;
        for (uint32_t i = 0; i < graph.n_verts; i++) {
            if (h_round[i] != ~0U) { discovered++; max_round = std::max(max_round, h_round[i]); }
        }
        printf("  Discovered: %u / %u vertices, max round: %u\n", discovered, graph.n_verts, max_round);
    }

    if (mode == "cdp" || mode == "all") {
        // Reset graph
        cudaMemset(graph.round_found, 0xFF, graph.n_verts * sizeof(uint32_t));
        cudaDeviceSynchronize();
        uint32_t zero = 0;
        cudaMemcpy(graph.round_found, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);

        // Allocate via Gallatin (inside timed section)
        alloc_frontier_buffers<<<1, 1>>>(d_buf0_ptr, d_buf1_ptr, d_counts_ptr, frontier_capacity);
        cudaDeviceSynchronize();

        FrontierEntry* buf0;
        FrontierEntry* buf1;
        uint32_t* counts;
        cudaMemcpy(&buf0, d_buf0_ptr, sizeof(FrontierEntry*), cudaMemcpyDeviceToHost);
        cudaMemcpy(&buf1, d_buf1_ptr, sizeof(FrontierEntry*), cudaMemcpyDeviceToHost);
        cudaMemcpy(&counts, d_counts_ptr, sizeof(uint32_t*), cudaMemcpyDeviceToHost);

        // Seed frontier
        seed_frontier<<<1, 1>>>(buf0, counts, v0_start, v0_end, GRAIN);
        cudaDeviceSynchronize();

        uint32_t n_blocks = (n_initial + BLOCK_SIZE - 1) / BLOCK_SIZE;
        sssp_frontier_kernel_cdp<<<n_blocks, BLOCK_SIZE>>>(
            graph, buf0, buf1, counts, frontier_capacity, 0);
        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("CDP kernel error: %s\n", cudaGetErrorString(err));
        }

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        printf("%-30s %.3f ms\n", "cdp-self-relaunch", ms);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        std::vector<uint32_t> h_round(graph.n_verts);
        cudaMemcpy(h_round.data(), graph.round_found, graph.n_verts * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        uint32_t discovered = 0, max_round = 0;
        for (uint32_t i = 0; i < graph.n_verts; i++) {
            if (h_round[i] != ~0U) { discovered++; max_round = std::max(max_round, h_round[i]); }
        }
        printf("  Discovered: %u / %u vertices, max round: %u\n", discovered, graph.n_verts, max_round);

        free_frontier_buffers<<<1, 1>>>(buf0, buf1, counts);
        cudaDeviceSynchronize();
    }

    if (mode == "vertex" || mode == "all") {
        // Reset graph
        cudaMemset(graph.round_found, 0xFF, graph.n_verts * sizeof(uint32_t));
        cudaDeviceSynchronize();
        uint32_t zero = 0;
        cudaMemcpy(graph.round_found, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaEventRecord(start);

        // Allocate via Gallatin
        alloc_frontier_buffers<<<1, 1>>>(d_buf0_ptr, d_buf1_ptr, d_counts_ptr, frontier_capacity);
        cudaDeviceSynchronize();

        FrontierEntry* buf0;
        FrontierEntry* buf1;
        uint32_t* counts;
        cudaMemcpy(&buf0, d_buf0_ptr, sizeof(FrontierEntry*), cudaMemcpyDeviceToHost);
        cudaMemcpy(&buf1, d_buf1_ptr, sizeof(FrontierEntry*), cudaMemcpyDeviceToHost);
        cudaMemcpy(&counts, d_counts_ptr, sizeof(uint32_t*), cudaMemcpyDeviceToHost);

        // Seed: 1 entry = vertex 0's full edge range (no GRAIN expansion)
        FrontierEntry h_seed = {v0_start, v0_end, 1};
        cudaMemcpy(buf0, &h_seed, sizeof(FrontierEntry), cudaMemcpyHostToDevice);
        uint32_t h_counts[2] = {1, 0};
        cudaMemcpy(counts, h_counts, 2 * sizeof(uint32_t), cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();

        sssp_vertex_kernel_cdp<<<1, BLOCK_SIZE>>>(
            graph, buf0, buf1, counts, frontier_capacity, 0);
        cudaDeviceSynchronize();
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            printf("Vertex kernel error: %s\n", cudaGetErrorString(err));
        }

        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0;
        cudaEventElapsedTime(&ms, start, stop);
        printf("%-30s %.3f ms\n", "cdp-vertex-per-thread", ms);
        cudaEventDestroy(start);
        cudaEventDestroy(stop);

        std::vector<uint32_t> h_round(graph.n_verts);
        cudaMemcpy(h_round.data(), graph.round_found, graph.n_verts * sizeof(uint32_t), cudaMemcpyDeviceToHost);
        uint32_t discovered = 0, max_round = 0;
        for (uint32_t i = 0; i < graph.n_verts; i++) {
            if (h_round[i] != ~0U) { discovered++; max_round = std::max(max_round, h_round[i]); }
        }
        printf("  Discovered: %u / %u vertices, max round: %u\n", discovered, graph.n_verts, max_round);

        free_frontier_buffers<<<1, 1>>>(buf0, buf1, counts);
        cudaDeviceSynchronize();
    }

    cudaFree(h_buf0);
    cudaFree(h_buf1);
    cudaFree(h_counts_dev);
    cudaFree(d_buf0_ptr);
    cudaFree(d_buf1_ptr);
    cudaFree(d_counts_ptr);
    cudaFree(graph.row_offsets);
    cudaFree(graph.col_indices);
    cudaFree(graph.round_found);
    andes::free_global_allocator();
    return 0;
}
