#include <cuda_runtime.h>
#include <cstdio>
#include <andes/andes.cuh>
#include <argparse/argparse.hpp>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <numeric>
#include <cstdlib>
#include <gpu_error/progress_bar.cuh>
#include <gpu_error/transfer.cuh>
#include <ctime>

using namespace andes;
namespace cg = cooperative_groups;

float * random_seq(uint32_t length){
    float * seq = gpu_error::get_host_version(length);
    for (uint32_t i = 0; i < length; i++) seq[i] = rand() % 4;
    return seq;
}

float * mutated_seq(float * seq1, uint32_t length, double prob_match){
    uint32_t prob_int = prob_match*100;
    float * seq = gpu_error::get_host_version(length);
    for (uint32_t i = 0; i < length; i++){
        seq[i] = (rand() % 100 < prob_int) ? seq1[i] : (float)(rand() % 4);
    }
    return seq;
}

#define MATCH_SCORE 2
#define MISMATCH_SCORE -1
#define GAP_PENALTY -1
#define TILE_SIZE 32

__device__ __forceinline__ int lookup(int * matrix, uint32_t seq_size, uint32_t l, uint32_t r){
    return matrix[l*seq_size+r];
}

__device__ __forceinline__ void set(int * matrix, uint32_t seq_size, uint32_t l, uint32_t r, int val){
    matrix[l*seq_size+r] = val;
}

__device__ __forceinline__ int match_score(float a, float b){
    return (a == b) ? MATCH_SCORE : MISMATCH_SCORE;
}

// wave() functor: just processes the tile, no control flow
struct swTileWave {
    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, float * seq1, float * seq2, int * matrix,
                                       uint32_t seq_size, uint32_t n_tiles, uint32_t waveId){
        auto team = ctx.get_block_team();
        uint32_t tid = ctx.get_block_rank();
        uint32_t tile_idx = ctx.get_task_id();

        uint32_t tileRow, tileCol;
        if (waveId < n_tiles) {
            tileRow = waveId - tile_idx;
            tileCol = tile_idx;
        } else {
            tileRow = n_tiles - 1 - tile_idx;
            tileCol = waveId - tileRow;
        }

        uint32_t baseRow = tileRow * TILE_SIZE;
        uint32_t baseCol = tileCol * TILE_SIZE;

        float * s1 = (float *)ctx.allocate(TILE_SIZE * sizeof(float), team);
        float * s2 = (float *)ctx.allocate(TILE_SIZE * sizeof(float), team);

        if (tid < TILE_SIZE) {
            uint32_t r = baseRow + tid;
            s1[tid] = (r < seq_size) ? seq1[r] : 0.0f;
            uint32_t c = baseCol + tid;
            s2[tid] = (c < seq_size) ? seq2[c] : 0.0f;
        }
        team.sync();

        int nWaves = TILE_SIZE * 2 - 1;
        for (int w = 0; w < nWaves; w++) {
            int row = w - tid;
            int col = tid;

            if (row >= 0 && row < TILE_SIZE && col < TILE_SIZE) {
                uint32_t gRow = baseRow + row;
                uint32_t gCol = baseCol + col;

                if (gRow < seq_size && gCol < seq_size) {
                    int score = 0;
                    if (gRow > 0)
                        score = max(score, lookup(matrix, seq_size, gRow-1, gCol) + GAP_PENALTY);
                    if (gCol > 0)
                        score = max(score, lookup(matrix, seq_size, gRow, gCol-1) + GAP_PENALTY);
                    if (gRow > 0 && gCol > 0)
                        score = max(score, lookup(matrix, seq_size, gRow-1, gCol-1) + match_score(s1[row], s2[col]));
                    else if (gRow == 0 && gCol == 0)
                        score = max(score, match_score(s1[0], s2[0]));
                    set(matrix, seq_size, gRow, gCol, score);
                }
            }
            team.sync();
        }

        ctx.kill_task();
        return wrap();
    }
};

// Selector: runs on 1 thread after all blocks complete.
// Increments waveId, returns next wave size (0 = done).
struct swSelector {
    __device__ uint32_t operator()(float*& seq1, float*& seq2, int*& matrix,
                                    uint32_t& seq_size, uint32_t& n_tiles, uint32_t& waveId) {
        waveId++;
        uint32_t n_tile_waves = 2 * n_tiles - 1;
        if (waveId >= n_tile_waves) return 0;
        return (waveId < n_tiles) ? waveId + 1 : n_tile_waves - waveId;
    }
};

int cpu_smith_waterman(float * seq1, float * seq2, uint32_t length, int * cpu_matrix){
    int max_score = 0;
    for (uint32_t i = 0; i < length; i++){
        for (uint32_t j = 0; j < length; j++){
            int score = 0;
            if (i > 0) score = max(score, cpu_matrix[(i-1)*length + j] + GAP_PENALTY);
            if (j > 0) score = max(score, cpu_matrix[i*length + (j-1)] + GAP_PENALTY);
            if (i > 0 && j > 0)
                score = max(score, cpu_matrix[(i-1)*length + (j-1)] + ((seq1[i] == seq2[j]) ? MATCH_SCORE : MISMATCH_SCORE));
            else if (i == 0 && j == 0)
                score = max(score, (seq1[0] == seq2[0]) ? MATCH_SCORE : MISMATCH_SCORE);
            cpu_matrix[i*length + j] = score;
            max_score = max(max_score, score);
        }
    }
    return max_score;
}

int main(int argc, char** argv) {
    argparse::ArgumentParser program("smith_waterman_wave");

    program.add_argument("--length", "-l").scan<'u', uint32_t>().default_value(100'000U);
    program.add_argument("--match_similarity", "-m").scan<'g', float>().default_value(.7f);
    program.add_argument("--verify", "-v").default_value(false).implicit_value(true);

    try {
        program.parse_args(argc, argv);
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    auto length = program.get<uint32_t>("--length");
    auto match_sim = program.get<float>("--match_similarity");
    auto verify = program.get<bool>("--verify");

    std::srand(std::time(0));

    float * seq1 = random_seq(length);
    float * seq2 = mutated_seq(seq1, length, match_sim);

    printf("seq1: ");
    for (uint32_t i = 0; i < 10; i++) printf("%f ", seq1[i]);
    printf("\nseq2: ");
    for (uint32_t i = 0; i < 10; i++) printf("%f ", seq2[i]);
    printf("\n");

    andes::init_global_allocator(30ULL * 1024 * 1024 * 1024, 42);

    using ExecutorType = Executor<GpuTaskBase*, TestContext>;
    const uint32_t n_queues = 32;
    const uint32_t tasks_per_queue = 100'000'000;
    const uint64_t blocks_in_pool = 500'000ULL;
    const uint64_t slots_per_block = 1024;
    ExecutorType* executor = ExecutorType::generate_on_device(n_queues, tasks_per_queue, blocks_in_pool, slots_per_block);
    if (executor == nullptr) { printf("Failed to create executor\n"); return 1; }
    cudaDeviceSynchronize();

    float * seq1_dev = gpu_error::copy_to_device(seq1, length);
    float * seq2_dev = gpu_error::copy_to_device(seq2, length);

    int * matrix;
    cudaMalloc((void **)&matrix, sizeof(int)*length*length);
    cudaMemset(matrix, 0, sizeof(int)*length*length);

    uint32_t n_tiles = (length + TILE_SIZE - 1) / TILE_SIZE;

    auto smith_waterman_flow = flow(executor).wave(swTileWave{}, swSelector{}).block<TILE_SIZE>().finalize();
    smith_waterman_flow.submit(seq1_dev, seq2_dev, matrix, length, n_tiles, (uint32_t)0);

    {
        cudaEvent_t start, stop;
        cudaEventCreate(&start);
        cudaEventCreate(&stop);
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        executor->launch_tasks();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float milliseconds = 0;
        cudaEventElapsedTime(&milliseconds, start, stop);
        printf("SW on GPU (wave): %.3f ms\n", milliseconds);

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    if (verify) {
        int * gpu_matrix = (int *)malloc(sizeof(int)*length*length);
        cudaMemcpy(gpu_matrix, matrix, sizeof(int)*length*length, cudaMemcpyDeviceToHost);
        int * cpu_matrix = (int *)calloc(length*length, sizeof(int));
        auto cpu_start = std::clock();
        int cpu_max = cpu_smith_waterman(seq1, seq2, length, cpu_matrix);
        double cpu_ms = (std::clock() - cpu_start) * 1000.0 / CLOCKS_PER_SEC;
        printf("SW on CPU: %.3f ms\n", cpu_ms);

        int gpu_max = 0;
        for (uint64_t i = 0; i < (uint64_t)length*length; i++)
            gpu_max = std::max(gpu_max, gpu_matrix[i]);

        printf("CPU max score: %d\n", cpu_max);
        printf("GPU max score: %d\n", gpu_max);

        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < length && mismatches < 10; i++)
            for (uint32_t j = 0; j < length && mismatches < 10; j++)
                if (gpu_matrix[i*length+j] != cpu_matrix[i*length+j]){
                    printf("Mismatch at (%u,%u): GPU=%d CPU=%d\n", i, j, gpu_matrix[i*length+j], cpu_matrix[i*length+j]);
                    mismatches++;
                }

        if (mismatches == 0) printf("PASS\n");
        else printf("FAIL: %u mismatches\n", mismatches);

        free(gpu_matrix);
        free(cpu_matrix);
    }

    ExecutorType::free_on_device(executor);
    andes::free_global_allocator();
    cudaFreeHost(seq1);
    cudaFreeHost(seq2);
    cudaFree(seq1_dev);
    cudaFree(seq2_dev);
    cudaFree(matrix);
    return 0;
}
