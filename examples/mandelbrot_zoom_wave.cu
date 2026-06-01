// Mandelbrot Zoom — `.wave()` variant, no adaptive subdivision.
//
// Each frame is one wave: W*H threads, one pixel per thread, no flood-fill
// shortcuts (so no tile-grid artifacts). The wave's selector advances the
// frame counter and decides whether to relaunch — the whole 60 s animation
// is a single self-tail-launching kernel chain with zero executor round-
// trips and zero per-frame allocation.
//
// Frame state propagates through the selector via `apply_mut`: it bumps the
// frame_id in the wave's stored args, then returns n_pixels (continue) or 0
// (terminate).
//
// Run: ./mandelbrot_zoom_wave [width] [n_frames] [out_dir]

#include <andes/andes.cuh>
#include <andes/core/wave.cuh>

#include <cuda_runtime.h>
#include <sys/stat.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <fstream>

using namespace andes;
using Exec = andes::Executor<andes::GpuTaskBase*>;

struct ZoomConfig {
    int width, height;
    int n_frames;
    int max_iters_base;
    int max_iters_extra;
    double tx, ty;
    double hw_start, hw_end;
    uint8_t* all_frames;  // n_frames * W * H * 3
};

// Double precision: lets us zoom past float32's ~1e-6 mantissa floor.
__device__ inline int mandel_escape(double cx, double cy, int max_iters) {
    double zx = 0.0, zy = 0.0;
    int i = 0;
    while (i < max_iters) {
        double zx2 = zx * zx, zy2 = zy * zy;
        if (zx2 + zy2 > 4.0) break;
        double nz = zx2 - zy2 + cx;
        zy = 2.0 * zx * zy + cy;
        zx = nz;
        ++i;
    }
    return i;
}

__device__ inline void palette(int iters, int max_iters, uint8_t& r, uint8_t& g, uint8_t& b) {
    if (iters >= max_iters) { r = 0; g = 0; b = 0; return; }
    float t = (float)iters / (float)max_iters;
    r = (uint8_t)(255.0f * __saturatef(1.5f * t - 0.25f));
    g = (uint8_t)(255.0f * __saturatef(2.0f * t * (1.0f - t) + 0.1f));
    b = (uint8_t)(255.0f * __saturatef(1.5f * (1.0f - t)));
}

// One thread = one pixel. Each wave renders exactly one frame.
//
// The very first wave fires with the launching task's thread count (1)
// because we kicked things off with submit(-1); we treat negative frame_id
// as a sentinel and just skip. The selector then advances to frame 0 and
// asks for n_pixels threads for the next wave.
struct WaveBody {
    ZoomConfig cfg;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int frame_id) const {
        if (frame_id < 0 || frame_id >= cfg.n_frames) {
            ctx.kill_task();
            return wrap();
        }

        uint64_t pid = ctx.get_task_id();
        uint64_t n_pixels = (uint64_t)cfg.width * cfg.height;
        if (pid >= n_pixels) {
            ctx.kill_task();
            return wrap();
        }

        int W = cfg.width;
        int py = (int)(pid / W);
        int px = (int)(pid % W);

        double t = (cfg.n_frames > 1) ? (double)frame_id / (double)(cfg.n_frames - 1) : 0.0;
        double hw = cfg.hw_start * exp(t * log(cfg.hw_end / cfg.hw_start));
        int max_iters = cfg.max_iters_base + (int)(t * t * cfg.max_iters_extra);
        double x0 = cfg.tx - hw, y0 = cfg.ty - hw;
        double dx = 2.0 * hw / (double)cfg.width;

        double cx = x0 + ((double)px + 0.5) * dx;
        double cy = y0 + ((double)py + 0.5) * dx;
        int iters = mandel_escape(cx, cy, max_iters);

        uint8_t r, g, b;
        palette(iters, max_iters, r, g, b);
        size_t idx = ((size_t)frame_id * cfg.height + py) * cfg.width + px;
        cfg.all_frames[idx * 3 + 0] = r;
        cfg.all_frames[idx * 3 + 1] = g;
        cfg.all_frames[idx * 3 + 2] = b;

        ctx.kill_task();
        return wrap();
    }
};

// Selector: ++frame_id; return n_pixels if more frames left, else 0.
// `apply_mut` passes args by reference so this mutation persists into the
// next wave's args.
struct WaveSelector {
    uint32_t n_pixels;
    int n_frames;
    __device__ uint32_t operator()(int& frame_id) const {
        ++frame_id;
        return (frame_id < n_frames) ? n_pixels : 0u;
    }
};

int main(int argc, char** argv) {
    int width    = (argc > 1) ? atoi(argv[1]) : 1080;
    int n_frames = (argc > 2) ? atoi(argv[2]) : 3600;   // 120 s @ 30 fps
    const char* out_dir = (argc > 3) ? argv[3] : "mandel_frames_wave";
    int height   = width;
    mkdir(out_dir, 0755);

    andes::scoped_runtime rt(8ULL << 30);
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    size_t all_bytes = (size_t)n_frames * width * height * 3;
    uint8_t* all_frames = nullptr;
    cudaMallocManaged(&all_frames, all_bytes);

    ZoomConfig cfg{
        width, height, n_frames,
        /*max_iters_base */512,
        /*max_iters_extra*/3584,            // peak ~4096 iters at deepest zoom
        // Classic Seahorse Valley deep target — verified on the boundary
        // limit set, stays fractal all the way down to ~1e-13.
        -0.743643887037151, 0.131825904205330,
        1.7, 1.0e-12,                       // float32 floor was ~1e-6; double gives ~1e-12 cleanly
        all_frames,
    };

    uint32_t n_pixels = (uint32_t)((uint64_t)width * height);
    // First "real" wave needs queue_id = next_pow2_bit(n_pixels); the sentinel
    // wave is 1 thread but the relaunched waves are full-width.
    uint32_t mtt = 1u; while (mtt < n_pixels) mtt <<= 1;

    auto* executor = Exec::builder()
        .max_threads_per_task(mtt)
        .tasks_per_queue(1024)
        .pool_capacity(16 * 1024)
        .build();

    auto main_flow = flow(executor)
        .wave(WaveBody{cfg}, wave_sync(WaveSelector{n_pixels, n_frames}));

    printf("Rendering %d frames at %dx%d (%.1f MB managed)\n",
           n_frames, width, height, (double)all_bytes / (1024.0 * 1024.0));

    auto t0 = std::chrono::high_resolution_clock::now();
    main_flow.finalize().submit(-1);  // sentinel — selector advances to 0
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    double secs = std::chrono::duration<double>(t1 - t0).count();
    printf("Rendered in %.2f s (%.1f fps)\n", secs, (double)n_frames / secs);

    auto w0 = std::chrono::high_resolution_clock::now();
    for (int f = 0; f < n_frames; ++f) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/frame_%06d.ppm", out_dir, f);
        std::ofstream of(path, std::ios::binary);
        of << "P6\n" << width << ' ' << height << "\n255\n";
        of.write(reinterpret_cast<char*>(all_frames + (size_t)f * width * height * 3),
                 (size_t)width * height * 3);
    }
    auto w1 = std::chrono::high_resolution_clock::now();
    printf("Wrote PPMs in %.2f s\n", std::chrono::duration<double>(w1 - w0).count());
    printf("Frames in: %s/\n", out_dir);

    cudaFree(all_frames);
    return 0;
}
