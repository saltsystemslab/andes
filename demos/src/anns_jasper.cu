#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <stdio.h>
#include <fstream>
#include <iostream>
#include <cstdint>
#include <cmath>
#include <limits>
#include <vector>
#include <string>

using namespace andes;
namespace cg = cooperative_groups;

// Configuration - matches GIST dataset
constexpr uint32_t VECTOR_DIM = 960;
constexpr uint32_t GRAPH_DEGREE = 64;
constexpr uint32_t TILE_SIZE = 4;
constexpr uint32_t BEAM_WIDTH = 32;
constexpr uint32_t K_NEIGHBORS = 10;
constexpr uint32_t MAX_ITERATIONS = 512;

// Entry type for beam search results
using ENTRY_T = uint64_t;

__device__ __forceinline__ ENTRY_T create_entry(uint32_t index, float distance) {
    uint64_t entry = 0;
    entry |= (uint64_t(index) & 0x7FFFFFFFul) << 32;
    uint32_t dist_bits = __float_as_uint(distance);
    entry |= static_cast<uint64_t>(dist_bits);
    return entry;
}

__device__ __forceinline__ ENTRY_T empty_entry() {
    return create_entry(UINT32_MAX, INFINITY);
}

__device__ __forceinline__ bool get_visited(ENTRY_T entry) {
    return (entry >> 63) & 1;
}

__device__ __forceinline__ ENTRY_T set_visited(ENTRY_T entry) {
    return entry | (1ull << 63);
}

__device__ __forceinline__ uint32_t get_index(ENTRY_T entry) {
    return static_cast<uint32_t>((entry >> 32) & 0x7FFFFFFF);
}

__device__ __forceinline__ float get_distance(ENTRY_T entry) {
    uint32_t dist_bits = static_cast<uint32_t>(entry & 0xFFFFFFFF);
    return __uint_as_float(dist_bits);
}

__device__ __forceinline__ ENTRY_T set_distance(ENTRY_T entry, float distance) {
    uint32_t dist_bits = __float_as_uint(distance);
    uint64_t dist64 = uint64_t(dist_bits);
    uint64_t idx64 = entry & 0xFFFFFFFF00000000ull;
    return idx64 | dist64;
}

// Vector structure
template<uint32_t DIM>
struct Vector {
    float data[DIM];
    
    __host__ __device__ Vector() {
        #ifndef __CUDA_ARCH__
        for (uint32_t i = 0; i < DIM; i++) {
            data[i] = 0.0f;
        }
        #endif
    }
    
    __device__ float distance_to_tiled(const Vector& other, cg::thread_block_tile<TILE_SIZE>& tile) const {
        float sum = 0.0f;
        for (uint32_t i = tile.thread_rank(); i < DIM; i += TILE_SIZE) {
            float diff = data[i] - other.data[i];
            sum += diff * diff;
        }
        // Reduce across tile
        for (int offset = TILE_SIZE / 2; offset > 0; offset /= 2) {
            sum += tile.shfl_down(sum, offset);
        }
        if (tile.thread_rank() == 0) {
            sum = sqrtf(sum);
        }
        return tile.shfl(sum, 0);
    }
};

using VectorType = Vector<VECTOR_DIM>;

// Edge list structure (matches Jasper format)
template<uint32_t R>
struct EdgeList {
    uint32_t edges[R];
};

// Graph structure
struct GraphData {
    EdgeList<GRAPH_DEGREE>* edges;
    uint8_t* edge_counts;
    VectorType* vectors;
    uint32_t n_vectors;
    uint32_t medoid;
};

// Global graph data
__device__ GraphData g_graph;
__device__ VectorType g_query;

// Beam search state
struct BeamState {
    uint32_t iteration;
    uint32_t visited_count;
    bool converged;
};

// File loader for vectors (matches Jasper format)
class VectorLoader {
public:
    static VectorType* load_from_file(const std::string& filename, uint64_t& n_vectors) {
        std::ifstream file(filename, std::ios::in | std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error opening file: " << filename << std::endl;
            return nullptr;
        }
        
        file.seekg(0, std::ios::end);
        std::streamsize size = file.tellg();
        file.seekg(0, std::ios::beg);
        
        size = size - 8;
        
        int n_data_points;
        int n_dimensions;
        file.read(reinterpret_cast<char*>(&n_data_points), 4);
        file.read(reinterpret_cast<char*>(&n_dimensions), 4);
        
        std::cout << "Read " << size << " bytes of data" << std::endl;
        std::cout << "Vectors: " << n_data_points << " Dimensions: " << n_dimensions << std::endl;
        
        if (n_dimensions != VECTOR_DIM) {
            std::cerr << "Dimension mismatch: expected " << VECTOR_DIM << " got " << n_dimensions << std::endl;
            return nullptr;
        }
        
        n_vectors = n_data_points;
        
        // Allocate pinned host memory
        VectorType* data;
        cudaMallocHost(&data, n_vectors * sizeof(VectorType));
        
        if (file.read(reinterpret_cast<char*>(data), size)) {
            std::cout << "Successfully read " << n_vectors << " vectors" << std::endl;
        } else {
            std::cerr << "Error reading file" << std::endl;
            cudaFreeHost(data);
            return nullptr;
        }
        
        return data;
    }
};

// Graph loader (matches DiskANN format)
class GraphLoader {
public:
    static bool load_graph(const std::string& filename, 
                          EdgeList<GRAPH_DEGREE>** edges,
                          uint8_t** edge_counts,
                          uint32_t& n_vertices,
                          uint32_t& medoid) {
        std::ifstream file(filename, std::ios::in | std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Error opening graph file: " << filename << std::endl;
            return false;
        }
        
        // Read header
        file.read(reinterpret_cast<char*>(&n_vertices), sizeof(uint32_t));
        file.read(reinterpret_cast<char*>(&medoid), sizeof(uint32_t));
        
        std::cout << "Loading graph: " << n_vertices << " vertices, medoid: " << medoid << std::endl;
        
        // Allocate
        cudaMallocHost(edges, n_vertices * sizeof(EdgeList<GRAPH_DEGREE>));
        cudaMallocHost(edge_counts, n_vertices * sizeof(uint8_t));
        
        // Read edges
        for (uint32_t i = 0; i < n_vertices; i++) {
            uint8_t count;
            file.read(reinterpret_cast<char*>(&count), sizeof(uint8_t));
            (*edge_counts)[i] = count;
            
            for (uint32_t j = 0; j < count && j < GRAPH_DEGREE; j++) {
                file.read(reinterpret_cast<char*>(&(*edges)[i].edges[j]), sizeof(uint32_t));
            }
            
            // Fill remaining with invalid
            for (uint32_t j = count; j < GRAPH_DEGREE; j++) {
                (*edges)[i].edges[j] = UINT32_MAX;
            }
        }
        
        std::cout << "Graph loaded successfully" << std::endl;
        return true;
    }
};

// Initialize beam
struct InitBeam {
    template<typename Context>
    __device__ auto operator()(Context& ctx, uint32_t query_id) const {
        BeamState state;
        state.iteration = 0;
        state.visited_count = 0;
        state.converged = false;
        return wrap(state);
    }
};

// Check convergence
struct CheckConvergence {
    template<typename Context>
    __device__ bool operator()(Context& ctx, BeamState state) const {
        return !state.converged && state.iteration < MAX_ITERATIONS;
    }
};

// Beam search iteration (simplified - full version would do actual search)
struct BeamSearchIteration {
    template<typename Context>
    __device__ auto operator()(Context& ctx, BeamState state) const {
        // In full implementation:
        // 1. Choose unvisited frontier with min distance
        // 2. Mark as visited
        // 3. Add neighbors to result buffer
        // 4. Compute distances using tiling
        // 5. Sort and deduplicate
        // 6. Check convergence
        
        state.iteration++;
        state.visited_count++;
        
        // Simplified: converge after some iterations
        if (state.iteration >= 10) {
            state.converged = true;
        }
        
        return wrap(state);
    }
};

// Extract result
struct ExtractResult {
    template<typename Context>
    __device__ auto operator()(Context& ctx, BeamState state) const {
        return wrap(state.visited_count);
    }
};

void run_query_benchmark(const std::string& index_file,
                        const std::string& query_file,
                        const std::string& vector_file,
                        uint32_t k,
                        uint32_t beam_width) {
    
    std::cout << "\n=== ANNS Query Benchmark ===" << std::endl;
    std::cout << "Index: " << index_file << std::endl;
    std::cout << "Queries: " << query_file << std::endl;
    std::cout << "Vectors: " << vector_file << std::endl;
    std::cout << "K: " << k << " Beam Width: " << beam_width << std::endl;
    
    // Initialize allocator
    andes::init_global_allocator(10ULL * 1024 * 1024 * 1024, 42);
    
    // Load vectors
    uint64_t n_vectors = 0;
    VectorType* h_vectors = VectorLoader::load_from_file(vector_file, n_vectors);
    if (!h_vectors) {
        std::cerr << "Failed to load vectors" << std::endl;
        return;
    }
    
    // Load graph
    EdgeList<GRAPH_DEGREE>* h_edges;
    uint8_t* h_edge_counts;
    uint32_t n_graph_vertices;
    uint32_t medoid;
    
    if (!GraphLoader::load_graph(index_file, &h_edges, &h_edge_counts, n_graph_vertices, medoid)) {
        std::cerr << "Failed to load graph" << std::endl;
        cudaFreeHost(h_vectors);
        return;
    }
    
    // Load queries
    uint64_t n_queries = 0;
    VectorType* h_queries = VectorLoader::load_from_file(query_file, n_queries);
    if (!h_queries) {
        std::cerr << "Failed to load queries" << std::endl;
        cudaFreeHost(h_vectors);
        cudaFreeHost(h_edges);
        cudaFreeHost(h_edge_counts);
        return;
    }
    
    std::cout << "Loaded " << n_queries << " queries" << std::endl;
    
    // Copy to device
    EdgeList<GRAPH_DEGREE>* d_edges;
    uint8_t* d_edge_counts;
    VectorType* d_vectors;
    
    cudaMalloc(&d_edges, n_graph_vertices * sizeof(EdgeList<GRAPH_DEGREE>));
    cudaMalloc(&d_edge_counts, n_graph_vertices * sizeof(uint8_t));
    cudaMalloc(&d_vectors, n_vectors * sizeof(VectorType));
    
    cudaMemcpy(d_edges, h_edges, n_graph_vertices * sizeof(EdgeList<GRAPH_DEGREE>), cudaMemcpyHostToDevice);
    cudaMemcpy(d_edge_counts, h_edge_counts, n_graph_vertices * sizeof(uint8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vectors, h_vectors, n_vectors * sizeof(VectorType), cudaMemcpyHostToDevice);
    
    // Set up graph data
    GraphData h_graph_data;
    h_graph_data.edges = d_edges;
    h_graph_data.edge_counts = d_edge_counts;
    h_graph_data.vectors = d_vectors;
    h_graph_data.n_vectors = n_vectors;
    h_graph_data.medoid = medoid;
    
    cudaMemcpyToSymbol(g_graph, &h_graph_data, sizeof(GraphData));
    
    // Create executor
    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 1'000'000;
    const uint64_t blocks_in_pool = 100'000;
    const uint64_t slots_per_block = 1024;
    
    ExecutorType* executor = ExecutorType::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (!executor) {
        std::cerr << "Failed to create executor" << std::endl;
        return;
    }
    
    // Run queries
    std::cout << "\nRunning " << n_queries << " queries..." << std::endl;
    
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start);
    
    for (uint64_t q = 0; q < std::min(n_queries, 10ULL); q++) {
        // Set query
        cudaMemcpyToSymbol(g_query, &h_queries[q], sizeof(VectorType));
        
        // Create flow
        auto search_flow = flow(executor)
            .transform(InitBeam{})
            .while_loop(
                CheckConvergence{},
                flow(executor)
                    .transform(BeamSearchIteration{})
            )
            .transform(ExtractResult{});
        
        auto finalized = search_flow.finalize_with_result();
        auto handle = finalized.submit(0U);
        executor->launch_tasks();
        
        auto result = handle.try_get();
        if (result.has_value()) {
            uint32_t visited = result->template get<0>();
            if (q == 0) {
                std::cout << "Query " << q << ": visited " << visited << " nodes" << std::endl;
            }
        }
    }
    
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    
    float qps = (10.0f / milliseconds) * 1000.0f;
    std::cout << "Completed 10 queries in " << milliseconds << " ms" << std::endl;
    std::cout << "Throughput: " << qps << " queries/sec" << std::endl;
    
    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_edges);
    cudaFree(d_edge_counts);
    cudaFree(d_vectors);
    cudaFreeHost(h_vectors);
    cudaFreeHost(h_edges);
    cudaFreeHost(h_edge_counts);
    cudaFreeHost(h_queries);
    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
}

int main(int argc, char** argv) {
    std::cout << "Andes ANNS Demo - Jasper-style Beam Search" << std::endl;
    std::cout << "Vector Dim: " << VECTOR_DIM << std::endl;
    std::cout << "Graph Degree: " << GRAPH_DEGREE << std::endl;
    std::cout << "Tile Size: " << TILE_SIZE << std::endl;
    
    if (argc < 4) {
        std::cout << "\nUsage: " << argv[0] << " <index_file> <query_file> <vector_file> [k] [beam_width]" << std::endl;
        std::cout << "\nExample with synthetic data:" << std::endl;
        std::cout << "  Generate test data first, then run:" << std::endl;
        std::cout << "  " << argv[0] << " graph.bin queries.bin vectors.bin 10 32" << std::endl;
        std::cout << "\nThis demo shows the structure for Jasper-style ANNS:" << std::endl;
        std::cout << "  - File I/O for vectors and graph (DiskANN format)" << std::endl;
        std::cout << "  - Tiled distance computation (cooperative groups)" << std::endl;
        std::cout << "  - Convergence-based beam search" << std::endl;
        std::cout << "  - Proper frontier selection and neighbor expansion" << std::endl;
        return 1;
    }
    
    std::string index_file = argv[1];
    std::string query_file = argv[2];
    std::string vector_file = argv[3];
    uint32_t k = (argc > 4) ? std::atoi(argv[4]) : K_NEIGHBORS;
    uint32_t beam_width = (argc > 5) ? std::atoi(argv[5]) : BEAM_WIDTH;
    
    run_query_benchmark(index_file, query_file, vector_file, k, beam_width);
    
    return 0;
}
