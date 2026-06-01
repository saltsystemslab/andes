// Game of Life — Conway's CA, simulated entirely inside one Andes `.wave()`
// chain. Each generation is a single wave: one thread per grid cell counts
// its 8 alive neighbors in the previous generation's slice, applies the
// rule, and writes its new (alive/dead + age) into the current slice. The
// wave's selector advances the generation counter and tail-launches the
// next wave with no executor round-trip — so the whole N-generation run is
// one launch_tasks() call on the host.
//
// Output: PPM per generation under mandel_frames_wave equivalent, then host
// dumps them as gol_frames/frame_NNNNNN.ppm.
//
// Run: ./game_of_life [grid_size] [n_gens] [out_dir]

#include <andes/andes.cuh>
#include <andes/core/wave.cuh>

#include <cuda_runtime.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

using namespace andes;
using Exec = andes::Executor<andes::GpuTaskBase*>;

struct GolConfig {
    int W, H;
    int n_gens;
    int seed_density_q;     // 0..255; cell starts alive if hash(x,y) % 256 < this
    uint8_t* gens;          // n_gens * W * H — gens[g*WH + y*W + x] = age (0 = dead)
};

__device__ __host__ inline uint32_t splitmix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352dU;
    x = (x ^ (x >> 15)) * 0x846ca68bU;
    return x ^ (x >> 16);
}

// One wave runs one generation. The first wave fires with 1 thread (the
// launching task's thread count) and we treat any out-of-range gen as a
// no-op; the selector then advances to gen 0 and asks for W*H threads, so
// the actual evolution starts on the second wave.
struct WaveBody {
    GolConfig cfg;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int gen) const {
        if (gen < 0 || gen >= cfg.n_gens) {
            ctx.kill_task();
            return wrap();
        }
        uint64_t pid = ctx.get_task_id();
        uint64_t n_cells = (uint64_t)cfg.W * cfg.H;
        if (pid >= n_cells) {
            ctx.kill_task();
            return wrap();
        }

        int W = cfg.W, H = cfg.H;
        int x = (int)(pid % W);
        int y = (int)(pid / W);
        size_t cur_off  = (size_t)gen * W * H;

        uint8_t new_age;
        if (gen == 0) {
            // Initial seed from a hash — gives roughly seed_density_q/256
            // alive density. ~90/256 ≈ 35% works well for visual variety.
            uint32_t h = splitmix((uint32_t)(y * (uint32_t)W + (uint32_t)x));
            uint8_t alive0 = ((h & 0xff) < (uint32_t)cfg.seed_density_q) ? 1 : 0;
            new_age = alive0;
        } else {
            const uint8_t* prev = cfg.gens + (size_t)(gen - 1) * W * H;
            int count = 0;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = y + dy;
                if (ny < 0) ny += H;
                else if (ny >= H) ny -= H;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int nx = x + dx;
                    if (nx < 0) nx += W;
                    else if (nx >= W) nx -= W;
                    if (prev[ny * W + nx] != 0) ++count;
                }
            }
            uint8_t prev_age = prev[y * W + x];
            bool was_alive = (prev_age != 0);
            bool survives = was_alive && (count == 2 || count == 3);
            bool born     = !was_alive && (count == 3);
            if (survives)      new_age = (prev_age < 200) ? prev_age + 1 : 200;
            else if (born)     new_age = 1;
            else               new_age = 0;
        }
        cfg.gens[cur_off + (size_t)y * W + x] = new_age;
        ctx.kill_task();
        return wrap();
    }
};

struct WaveSelector {
    uint32_t n_cells;
    int n_gens;
    __device__ uint32_t operator()(int& gen) const {
        ++gen;
        return (gen < n_gens) ? n_cells : 0u;
    }
};

// Age → RGB. Newborns are bright yellow, mid-age is cyan, long-lived is
// cool white-blue. Dead is black.
static inline void age_to_rgb(uint8_t age, uint8_t& r, uint8_t& g, uint8_t& b) {
    if (age == 0) { r = 0; g = 0; b = 0; return; }
    if (age <= 2) {
        r = 255; g = 230; b = 90;        // bright yellow flash for births
    } else if (age <= 16) {
        float t = (age - 2) / 14.0f;
        r = (uint8_t)(255 * (1.0f - t * 0.4f));
        g = (uint8_t)(230 * (1.0f - t * 0.3f) + 80 * t);
        b = (uint8_t)(90 + (220 - 90) * t);
    } else {
        float t = std::min((age - 16) / 100.0f, 1.0f);
        r = (uint8_t)(153 + (180 - 153) * t);
        g = (uint8_t)(161 + (220 - 161) * t);
        b = (uint8_t)(220 + (255 - 220) * t);
    }
}

int main(int argc, char** argv) {
    int grid_size = (argc > 1) ? atoi(argv[1]) : 512;
    int n_gens    = (argc > 2) ? atoi(argv[2]) : 600;
    const char* out_dir = (argc > 3) ? argv[3] : "gol_frames";
    int W = grid_size, H = grid_size;

    mkdir(out_dir, 0755);

    andes::scoped_runtime rt(8ULL << 30);
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    size_t bytes = (size_t)n_gens * W * H;
    uint8_t* gens = nullptr;
    cudaMallocManaged(&gens, bytes);
    cudaMemset(gens, 0, bytes);

    GolConfig cfg{ W, H, n_gens, /*seed_density_q*/90, gens };

    uint32_t n_cells = (uint32_t)((uint64_t)W * H);
    uint32_t mtt = 1u; while (mtt < n_cells) mtt <<= 1;

    auto* executor = Exec::builder()
        .max_threads_per_task(mtt)
        .tasks_per_queue(1024)
        .pool_capacity(16 * 1024)
        .build();

    auto main_flow = flow(executor)
        .wave(WaveBody{cfg}, wave_sync(WaveSelector{n_cells, n_gens}));

    printf("Game of Life: %dx%d, %d generations (%.1f MB managed)\n",
           W, H, n_gens, (double)bytes / (1024.0 * 1024.0));

    auto t0 = std::chrono::high_resolution_clock::now();
    main_flow.finalize().submit(-1);   // sentinel — selector advances to gen 0
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    double secs = std::chrono::duration<double>(t1 - t0).count();
    printf("Simulated %d generations in %.2f s (%.0f gen/s, %.2e cell-updates/s)\n",
           n_gens, secs, (double)n_gens / secs,
           (double)n_gens * (double)n_cells / secs);

    // Population stats across the run.
    uint64_t total_live = 0; int peak_g = 0; int peak_live = 0;
    for (int g = 0; g < n_gens; ++g) {
        int live = 0;
        const uint8_t* slice = gens + (size_t)g * W * H;
        for (size_t i = 0; i < (size_t)W * H; ++i) live += (slice[i] != 0);
        total_live += live;
        if (live > peak_live) { peak_live = live; peak_g = g; }
    }
    printf("  peak population: %d at gen %d  (%.1f%% of grid)\n",
           peak_live, peak_g, 100.0 * peak_live / ((double)W*H));
    printf("  mean population: %.0f cells/gen\n", (double)total_live / n_gens);

    // Write PPMs.
    auto w0 = std::chrono::high_resolution_clock::now();
    std::vector<uint8_t> frame((size_t)W * H * 3);
    for (int g = 0; g < n_gens; ++g) {
        const uint8_t* slice = gens + (size_t)g * W * H;
        for (size_t i = 0; i < (size_t)W * H; ++i) {
            age_to_rgb(slice[i], frame[3*i], frame[3*i+1], frame[3*i+2]);
        }
        char path[512];
        std::snprintf(path, sizeof(path), "%s/frame_%06d.ppm", out_dir, g);
        std::ofstream f(path, std::ios::binary);
        f << "P6\n" << W << ' ' << H << "\n255\n";
        f.write(reinterpret_cast<char*>(frame.data()), frame.size());
    }
    auto w1 = std::chrono::high_resolution_clock::now();
    printf("Wrote PPMs in %.2f s\n", std::chrono::duration<double>(w1 - w0).count());

    cudaFree(gens);
    return 0;
}
