// Adaptive Mandelbrot — recurse subdivides tiles where the escape-time
// landscape has variance; uniform tiles are flood-filled with a single
// colour. The whole task tree is built and consumed on-device: the host
// submits ONE root tile and the GPU spawns the subdivision dynamically.
//
// Output: mandelbrot.ppm in the current working directory.
//
// Run: ./adaptive_mandelbrot [width] [max_iters]

#include <andes/andes.cuh>

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <fstream>

using namespace andes;
using MandelExecutor = andes::Executor<andes::GpuTaskBase*>;

// Tunables passed to the device functor.
struct MandelParams {
    int width;
    int height;
    int max_iters;
    int min_tile;          // leaf size — render every pixel below this
    int max_uniform_tile;  // largest tile allowed to flood-fill; bigger tiles must subdivide
    int variance_thresh;   // (max_iters_in_corners - min_iters_in_corners) below this -> uniform
    uint8_t* image;        // managed-memory RGB buffer, width*height*3 bytes
    unsigned long long* task_counter;  // for reporting how the tree grew
};

__device__ inline int mandel_escape(float cx, float cy, int max_iters) {
    float zx = 0.0f, zy = 0.0f;
    int i = 0;
    while (i < max_iters) {
        float zx2 = zx * zx;
        float zy2 = zy * zy;
        if (zx2 + zy2 > 4.0f) break;
        float new_zx = zx2 - zy2 + cx;
        zy = 2.0f * zx * zy + cy;
        zx = new_zx;
        ++i;
    }
    return i;
}

__device__ inline void palette(int iters, int max_iters, uint8_t& r, uint8_t& g, uint8_t& b) {
    if (iters >= max_iters) { r = 0; g = 0; b = 0; return; }
    float t = (float)iters / (float)max_iters;
    // Smooth blue->cyan->yellow->red ramp.
    r = (uint8_t)(255.0f * __saturatef(1.5f * t - 0.25f));
    g = (uint8_t)(255.0f * __saturatef(2.0f * t * (1.0f - t) + 0.1f));
    b = (uint8_t)(255.0f * __saturatef(1.5f * (1.0f - t)));
}

struct MandelTile {
    MandelParams p;

    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx,
                                      float x0, float y0, float x1, float y1,
                                      int px, int py, int size) const {
        atomicAdd(p.task_counter, 1ULL);

        // Five-point variance probe: four corners + centre.
        float mx = 0.5f * (x0 + x1);
        float my = 0.5f * (y0 + y1);
        int i0 = mandel_escape(x0, y0, p.max_iters);
        int i1 = mandel_escape(x1, y0, p.max_iters);
        int i2 = mandel_escape(x0, y1, p.max_iters);
        int i3 = mandel_escape(x1, y1, p.max_iters);
        int ic = mandel_escape(mx, my, p.max_iters);
        int lo = min(min(min(i0, i1), min(i2, i3)), ic);
        int hi = max(max(max(i0, i1), max(i2, i3)), ic);

        // The 5-point variance check is unreliable when ALL samples saturate
        // to max_iters (e.g. a deep-zoom viewport landing inside a bulb of the
        // set). Only trust the flood-fill optimisation at small tile sizes,
        // where the corners are tightly spaced in the complex plane.
        bool corners_agree = (hi - lo) < p.variance_thresh;
        bool small_enough  = size <= p.max_uniform_tile;
        bool uniform = corners_agree && small_enough;
        bool at_min  = size <= p.min_tile;

        if (!uniform && !at_min) {
            // Subdivide into 4 quadrants. Subtask args mirror the body args.
            int hs = size / 2;
            ctx.subtask(MandelTile{p}, x0, y0, mx, my,    px,       py,       hs);
            ctx.subtask(MandelTile{p}, mx, y0, x1, my,    px + hs,  py,       hs);
            ctx.subtask(MandelTile{p}, x0, my, mx, y1,    px,       py + hs,  hs);
            ctx.subtask(MandelTile{p}, mx, my, x1, y1,    px + hs,  py + hs,  hs);
            ctx.kill_task();
            return wrap();
        }

        // Paint the tile in place.
        float dx = (x1 - x0) / (float)size;
        float dy = (y1 - y0) / (float)size;
        for (int j = 0; j < size; ++j) {
            int gy = py + j;
            if (gy >= p.height) break;
            for (int i = 0; i < size; ++i) {
                int gx = px + i;
                if (gx >= p.width) break;
                int iters;
                if (uniform) {
                    iters = ic;  // flood-fill with centre's escape time
                } else {
                    float cx = x0 + ((float)i + 0.5f) * dx;
                    float cy = y0 + ((float)j + 0.5f) * dy;
                    iters = mandel_escape(cx, cy, p.max_iters);
                }
                uint8_t r, g, b;
                palette(iters, p.max_iters, r, g, b);
                int idx = (gy * p.width + gx) * 3;
                p.image[idx + 0] = r;
                p.image[idx + 1] = g;
                p.image[idx + 2] = b;
            }
        }
        ctx.kill_task();
        return wrap();
    }
};

static int next_pow2(int x) {
    int v = 1;
    while (v < x) v <<= 1;
    return v;
}

int main(int argc, char** argv) {
    int width      = (argc > 1) ? atoi(argv[1]) : 1024;
    int max_iters  = (argc > 2) ? atoi(argv[2]) : 512;
    int height     = width;

    // Root tile must be square and pow2 so quadrant splits stay aligned.
    int root_size = next_pow2(max(width, height));

    // Classic view of the full set.
    float x0 = -2.5f, y0 = -1.75f, x1 = 1.0f, y1 = 1.75f;
    // Shrink the imag range so the image aspect matches the visible plane.
    float aspect = (float)height / (float)width;
    float midy = 0.5f * (y0 + y1);
    float half = 0.5f * (x1 - x0) * aspect;
    y0 = midy - half;
    y1 = midy + half;

    andes::scoped_runtime rt(8ULL << 30);  // 8 GiB pool; freed at scope exit
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    uint8_t* image = nullptr;
    cudaMallocManaged(&image, (size_t)width * height * 3);
    cudaMemset(image, 0, (size_t)width * height * 3);

    unsigned long long* task_counter = nullptr;
    cudaMallocManaged(&task_counter, sizeof(unsigned long long));
    *task_counter = 0;

    MandelParams p{ width, height, max_iters,
                    /*min_tile*/4, /*max_uniform_tile*/32, /*variance_thresh*/2,
                    image, task_counter };

    auto* executor = MandelExecutor::builder()
        .max_threads_per_task(64)
        .tasks_per_queue(4 * 1024 * 1024)
        .pool_capacity(4 * 1024 * 1024)
        .build();  // auto-registered with rt; freed on scope exit

    auto chain = flow(executor).recurse(MandelTile{p});
    auto finalized = chain.finalize();

    auto t0 = std::chrono::high_resolution_clock::now();
    finalized.submit(x0, y0, x1, y1, /*px*/0, /*py*/0, /*size*/root_size);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    unsigned long long tasks = *task_counter;
    double naive_tasks = (double)root_size * (double)root_size / (double)(p.min_tile * p.min_tile);
    printf("Adaptive Mandelbrot: %dx%d, %d iters, root=%d\n", width, height, max_iters, root_size);
    printf("  on-device tasks spawned: %llu\n", tasks);
    printf("  naive leaf-only count:   %.0f  (%.1fx fewer with adaptive subdivision)\n",
           naive_tasks, naive_tasks / (double)tasks);
    printf("  render time:             %.2f ms\n", ms);

    // Write PPM (P6 binary).
    std::ofstream f("mandelbrot.ppm", std::ios::binary);
    f << "P6\n" << width << ' ' << height << "\n255\n";
    f.write(reinterpret_cast<char*>(image), (size_t)width * height * 3);
    f.close();
    printf("  wrote mandelbrot.ppm\n");

    cudaFree(image);
    cudaFree(task_counter);
    return 0;
}
