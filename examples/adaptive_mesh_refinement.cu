// 2D Adaptive Mesh Refinement (quadtree).
//
// A single root cell covering the unit square is recursively subdivided by
// `recurse()` wherever the analytic field has a steep gradient. Each task
// samples 5 points in its cell, decides whether to fan out into 4 children,
// and at leaves paints its rectangle directly into the output image — so the
// PPM ends up showing both the field colour AND the quadtree structure.
//
// Field has three sharp features so the refinement pattern is visible:
//   • a tanh "wall" along a wavy curve  (band of fine cells)
//   • concentric rings off-centre        (concentric refinement bands)
//   • a sharp Gaussian peak              (cluster of tiny cells)
//
// Output: amr.ppm in the current working directory.
//
// Run: ./adaptive_mesh_refinement [width] [max_depth] [grad_threshold]

#include <andes/andes.cuh>

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <fstream>

using namespace andes;
using AmrExecutor = andes::Executor<andes::GpuTaskBase*>;

// ──────────────────────────────────────────────────────────────────────
// Analytic 2D field. Range is roughly [0, ~2.5] — palette is tuned to that.
// ──────────────────────────────────────────────────────────────────────
__host__ __device__ inline float field(float x, float y) {
    // Tanh ridge along a wavy curve y = ridge_curve(x).
    float ridge_curve = 0.5f + 0.18f * sinf(8.0f * x);
    float ridge = 0.5f * (1.0f + tanhf(40.0f * (y - ridge_curve)));

    // Concentric rings centred at (0.72, 0.72).
    float dx = x - 0.72f, dy = y - 0.72f;
    float r  = sqrtf(dx*dx + dy*dy);
    float rings = 0.5f * (1.0f + tanhf(30.0f * sinf(28.0f * r)));

    // Sharp Gaussian peak in the lower-left.
    float pdx = x - 0.22f, pdy = y - 0.28f;
    float peak = expf(-220.0f * (pdx*pdx + pdy*pdy));

    // Soft background tilt.
    float bg = 0.3f * (x + y);

    return 0.5f * ridge + 0.4f * rings + 1.6f * peak + 0.15f * bg;
}

__device__ inline void palette(float u, uint8_t& r, uint8_t& g, uint8_t& b) {
    // Map [0, ~2] -> [0, 1] for the ramp, then a smooth blue→cyan→yellow→red.
    float t = __saturatef(u * 0.55f);
    r = (uint8_t)(255.0f * __saturatef(1.6f * t - 0.30f));
    g = (uint8_t)(255.0f * __saturatef(2.0f * t * (1.0f - t) + 0.10f));
    b = (uint8_t)(255.0f * __saturatef(1.6f * (1.0f - t)));
}

struct AmrParams {
    int width, height;
    int min_depth;          // always split below this — guarantees coarse sampling
    int max_depth;
    float grad_thresh;
    uint8_t* image;                         // width*height*3, managed
    int* leaf_count;                        // device atomic
    int* depth_histogram;                   // 32 buckets
    unsigned long long* task_counter;
};

struct RefineCell {
    AmrParams p;

    template <typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx,
                                      float x0, float y0, float x1, float y1,
                                      int depth) const {
        atomicAdd(p.task_counter, 1ULL);

        // 5-point variance probe (corners + centre).
        float xm = 0.5f * (x0 + x1);
        float ym = 0.5f * (y0 + y1);
        float u00 = field(x0, y0);
        float u10 = field(x1, y0);
        float u01 = field(x0, y1);
        float u11 = field(x1, y1);
        float uc  = field(xm, ym);
        float lo = fminf(fminf(u00, u10), fminf(u01, u11));
        float hi = fmaxf(fmaxf(u00, u10), fmaxf(u01, u11));
        lo = fminf(lo, uc); hi = fmaxf(hi, uc);

        float h = x1 - x0;
        float metric = (hi - lo) / fmaxf(h, 1e-6f);

        // Always refine below min_depth so the 5-point probe sees features
        // smaller than the cell. After that, the gradient metric decides.
        bool below_min = depth < p.min_depth;
        bool needs_split = depth < p.max_depth &&
                           (below_min || metric > p.grad_thresh);

        if (needs_split) {
            ctx.subtask(RefineCell{p}, x0, y0, xm, ym, depth + 1);
            ctx.subtask(RefineCell{p}, xm, y0, x1, ym, depth + 1);
            ctx.subtask(RefineCell{p}, x0, ym, xm, y1, depth + 1);
            ctx.subtask(RefineCell{p}, xm, ym, x1, y1, depth + 1);
            ctx.kill_task();
            return wrap();
        }

        // Leaf: bookkeeping + paint the rectangle.
        atomicAdd(p.leaf_count, 1);
        if (depth < 32) atomicAdd(&p.depth_histogram[depth], 1);

        int px0 = (int)(x0 * p.width);
        int py0 = (int)(y0 * p.height);
        int px1 = (int)(x1 * p.width);
        int py1 = (int)(y1 * p.height);
        if (px1 > p.width)  px1 = p.width;
        if (py1 > p.height) py1 = p.height;

        uint8_t r, g, b;
        palette(uc, r, g, b);

        // Subtle dark border 1 px around each cell so the quadtree is
        // visible. Skip the border for cells smaller than 3 px (would erase
        // them entirely).
        bool draw_border = (px1 - px0) >= 3 && (py1 - py0) >= 3;
        uint8_t br = (uint8_t)(r * 0.35f);
        uint8_t bg = (uint8_t)(g * 0.35f);
        uint8_t bb = (uint8_t)(b * 0.35f);

        for (int py = py0; py < py1; ++py) {
            for (int px = px0; px < px1; ++px) {
                bool border = draw_border && (px == px0 || px == px1 - 1 ||
                                              py == py0 || py == py1 - 1);
                int idx = (py * p.width + px) * 3;
                p.image[idx + 0] = border ? br : r;
                p.image[idx + 1] = border ? bg : g;
                p.image[idx + 2] = border ? bb : b;
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

int main(int argc, char** argv) {
    int   width        = (argc > 1) ? atoi(argv[1]) : 1024;
    int   max_depth    = (argc > 2) ? atoi(argv[2]) : 10;
    float grad_thresh  = (argc > 3) ? (float)atof(argv[3]) : 4.0f;
    int   min_depth    = (argc > 4) ? atoi(argv[4]) : 4;        // 16x16 base mesh
    int   height       = width;  // square domain

    andes::scoped_runtime rt(8ULL << 30);
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    uint8_t* d_image = nullptr;
    cudaMallocManaged(&d_image, (size_t)width * height * 3);
    cudaMemset(d_image, 0, (size_t)width * height * 3);

    int* d_leaf_count = nullptr;
    cudaMallocManaged(&d_leaf_count, sizeof(int));
    *d_leaf_count = 0;

    int* d_depth_hist = nullptr;
    cudaMallocManaged(&d_depth_hist, 32 * sizeof(int));
    for (int i = 0; i < 32; ++i) d_depth_hist[i] = 0;

    unsigned long long* d_task_counter = nullptr;
    cudaMallocManaged(&d_task_counter, sizeof(unsigned long long));
    *d_task_counter = 0;

    AmrParams p{
        width, height, min_depth, max_depth, grad_thresh,
        d_image, d_leaf_count, d_depth_hist, d_task_counter,
    };

    // Worst-case leaf count = 4^max_depth, but the field has only a couple
    // of refinement zones so we usually finish with <<that. Cap at 4 M.
    uint32_t pool_cap = 4u * 1024u * 1024u;
    auto* executor = AmrExecutor::builder()
        .max_threads_per_task(64)
        .tasks_per_queue(pool_cap)
        .pool_capacity(pool_cap)
        .build();

    auto chain = flow(executor).recurse(RefineCell{p});
    auto finalized = chain.finalize();

    auto t0 = std::chrono::high_resolution_clock::now();
    finalized.submit(0.0f, 0.0f, 1.0f, 1.0f, /*depth*/0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();

    int leaves = *d_leaf_count;
    unsigned long long tasks = *d_task_counter;
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double uniform_cells = (double)(1ULL << (2 * max_depth));

    printf("2D Adaptive Mesh Refinement (quadtree)\n");
    printf("  image:           %dx%d\n", width, height);
    printf("  min depth:       %d  (forced)\n", min_depth);
    printf("  max depth:       %d\n", max_depth);
    printf("  grad threshold:  %.3f\n", grad_thresh);
    printf("  on-device tasks: %llu  (refine + leaf)\n", tasks);
    printf("  leaf cells:      %d  (vs %.0f uniform-fine — %.1fx fewer)\n",
           leaves, uniform_cells, uniform_cells / (double)leaves);
    printf("  refinement time: %.2f ms\n", ms);
    printf("  leaves per depth:");
    int max_used = 0;
    for (int i = 0; i < 32; ++i) if (d_depth_hist[i] > 0) max_used = i;
    for (int i = 0; i <= max_used; ++i) {
        printf("  d%d=%d", i, d_depth_hist[i]);
    }
    printf("\n");

    std::ofstream f("amr.ppm", std::ios::binary);
    f << "P6\n" << width << ' ' << height << "\n255\n";
    f.write(reinterpret_cast<char*>(d_image), (size_t)width * height * 3);
    f.close();
    printf("  wrote amr.ppm\n");

    cudaFree(d_image);
    cudaFree(d_leaf_count);
    cudaFree(d_depth_hist);
    cudaFree(d_task_counter);
    return 0;
}
