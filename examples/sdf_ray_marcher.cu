// SDF Ray Marcher — one task per pixel marches a primary ray through a
// signed-distance-field scene. The flow is `for_each(W*H) → transform`:
// adjacent stages fuse, so the whole render is a single launch over the
// pixel grid.
//
// Scene: smooth-min blend of a warm sphere with a smaller orb, a cyan torus,
// and a tinted box, all sitting on a checkered ground plane. Lit by a single
// directional light with a soft shadow term and 5-tap ambient occlusion.
//
// Output: raymarch.ppm in the current working directory.
//
// Run: ./sdf_ray_marcher [width] [height]

#include <andes/andes.cuh>

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <fstream>

using namespace andes;
using Exec = andes::Executor<>;

// ──────────────────────────────────────────────────────────────────────
// vec3 + tiny math helpers
// ──────────────────────────────────────────────────────────────────────
struct vec3 { float x, y, z; };
__device__ inline vec3 operator+(vec3 a, vec3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ inline vec3 operator-(vec3 a, vec3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ inline vec3 operator*(vec3 a, float s) { return {a.x*s, a.y*s, a.z*s}; }
__device__ inline float dot3(vec3 a, vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ inline float length3(vec3 a) { return sqrtf(dot3(a, a)); }
__device__ inline vec3 normalize3(vec3 a) { float l = length3(a); return a * (1.0f / l); }

// Polynomial smooth-min — fuses two SDFs into one continuous distance.
__device__ inline float smin(float a, float b, float k) {
    float h = fmaxf(k - fabsf(a - b), 0.0f) / k;
    return fminf(a, b) - h * h * k * 0.25f;
}

// ──────────────────────────────────────────────────────────────────────
// SDF primitives
// ──────────────────────────────────────────────────────────────────────
__device__ inline float sdf_sphere(vec3 p, vec3 c, float r) { return length3(p - c) - r; }
__device__ inline float sdf_plane(vec3 p) { return p.y; }

__device__ inline float sdf_torus(vec3 p, vec3 c, float R, float r) {
    vec3 q = p - c;
    float qxz = sqrtf(q.x*q.x + q.z*q.z) - R;
    return sqrtf(qxz*qxz + q.y*q.y) - r;
}

__device__ inline float sdf_box(vec3 p, vec3 c, vec3 half) {
    vec3 q = { fabsf(p.x - c.x) - half.x,
               fabsf(p.y - c.y) - half.y,
               fabsf(p.z - c.z) - half.z };
    vec3 m = { fmaxf(q.x, 0.0f), fmaxf(q.y, 0.0f), fmaxf(q.z, 0.0f) };
    return length3(m) + fminf(fmaxf(q.x, fmaxf(q.y, q.z)), 0.0f);
}

// ──────────────────────────────────────────────────────────────────────
// Scene — distance + material id (kept paired so we only pay one traversal).
// Mat 0 = ground checker, 1 = warm orb cluster, 2 = cyan torus, 3 = green box.
// ──────────────────────────────────────────────────────────────────────
struct SdfHit { float d; int mat; };

__device__ inline SdfHit scene(vec3 p) {
    SdfHit h;
    h.d   = sdf_plane(p);
    h.mat = 0;

    // Smooth-blended orb cluster (sphere + smaller dollop).
    float d_main = sdf_sphere(p, {0.0f, 1.0f, 0.0f}, 1.0f);
    float d_blob = sdf_sphere(p, {0.7f, 1.45f, 0.35f}, 0.45f);
    float d_orbs = smin(d_main, d_blob, 0.4f);
    if (d_orbs < h.d) { h.d = d_orbs; h.mat = 1; }

    float d_tor = sdf_torus(p, {-1.9f, 0.55f, 1.3f}, 0.55f, 0.18f);
    if (d_tor < h.d) { h.d = d_tor; h.mat = 2; }

    float d_box = sdf_box(p, {2.1f, 0.65f, -0.6f}, {0.55f, 0.65f, 0.55f});
    if (d_box < h.d) { h.d = d_box; h.mat = 3; }

    return h;
}

__device__ inline float scene_dist(vec3 p) { return scene(p).d; }

// ──────────────────────────────────────────────────────────────────────
// March / normal / shadow / AO
// ──────────────────────────────────────────────────────────────────────
__device__ inline float march(vec3 ro, vec3 rd, int max_steps, float t_max) {
    float t = 0.0f;
    for (int i = 0; i < max_steps; ++i) {
        vec3 p = ro + rd * t;
        float d = scene_dist(p);
        if (d < 1e-3f) return t;
        if (t > t_max) break;
        t += d;
    }
    return -1.0f;
}

__device__ inline vec3 normal_at(vec3 p) {
    const float h = 1e-3f;
    float dx = scene_dist({p.x + h, p.y, p.z}) - scene_dist({p.x - h, p.y, p.z});
    float dy = scene_dist({p.x, p.y + h, p.z}) - scene_dist({p.x, p.y - h, p.z});
    float dz = scene_dist({p.x, p.y, p.z + h}) - scene_dist({p.x, p.y, p.z - h});
    // At silhouette edges where the central-difference stencil straddles a
    // non-smooth primitive boundary (e.g. ground ↔ box ↔ torus min), the
    // gradient can be near-zero. Use a small-but-nonzero fallback pointed
    // away from the camera so those pixels shade as "dark grazing" rather
    // than "peak sun" — picking +y as fallback put them at maximum diffuse.
    float len2 = dx*dx + dy*dy + dz*dz;
    if (len2 < 1e-12f) return {0.0f, 0.0f, -1.0f};
    float inv = rsqrtf(len2);
    return {dx * inv, dy * inv, dz * inv};
}

__device__ inline float soft_shadow(vec3 ro, vec3 rd, float k) {
    float res = 1.0f, t = 0.05f;
    for (int i = 0; i < 32; ++i) {
        vec3 p = ro + rd * t;
        float d = scene_dist(p);
        if (d < 1e-3f) return 0.0f;
        res = fminf(res, k * d / fmaxf(t, 1e-3f));
        t += d;
        if (t > 20.0f) break;
    }
    return fmaxf(res, 0.0f);
}

// 5-tap screen-space–style AO: short steps along the normal, accumulate the
// "penetration" of nearby geometry into the half-space above the surface.
__device__ inline float ambient_occlusion(vec3 p, vec3 n) {
    float occ = 0.0f, sca = 1.0f;
    for (int i = 0; i < 5; ++i) {
        float h = 0.01f + 0.12f * (float)i;
        float d = scene_dist(p + n * h);
        occ += (h - d) * sca;
        sca *= 0.85f;
    }
    // If the normal happens to point into geometry, the penetrating samples
    // can push occ above 1/1.5 and the unclamped `1 - 1.5*occ` goes negative.
    // Saturate to [0,1] so AO can never invert the lighting.
    return __saturatef(1.0f - 1.5f * occ);
}

// ──────────────────────────────────────────────────────────────────────
// Flow stages
// ──────────────────────────────────────────────────────────────────────
struct RenderParams {
    int width, height;
    int max_march_steps;
    float t_max;
    uint8_t* image;
};

struct SpawnPixels {
    RenderParams p;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        return DIMS<1>((uint32_t)((uint64_t)p.width * p.height));
    }
};

struct RenderPixel {
    RenderParams p;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int) const {
        int tid = (int)ctx.get_task_id();
        int px = tid % p.width;
        int py = tid / p.width;

        // Pinhole camera — slightly elevated, framed to catch all primitives.
        const vec3 cam  = {4.0f, 3.0f, 6.0f};
        const vec3 look = {0.0f, 0.7f, 0.3f};
        vec3 fwd = normalize3(look - cam);
        vec3 right = normalize3({fwd.z, 0.0f, -fwd.x});
        vec3 vup = { right.z*fwd.y - right.y*fwd.z,
                     right.x*fwd.z - right.z*fwd.x,
                     right.y*fwd.x - right.x*fwd.y };
        float aspect = (float)p.width / (float)p.height;
        float u = (((float)px + 0.5f) / (float)p.width  - 0.5f) * aspect;
        float v = 0.5f - ((float)py + 0.5f) / (float)p.height;
        vec3 dir = normalize3(fwd + right * u + vup * v);

        float t = march(cam, dir, p.max_march_steps, p.t_max);
        if (t < 0.0f) return wrap();  // sky stays as the pre-cleared gradient

        vec3 hit = cam + dir * t;
        SdfHit h = scene(hit);
        vec3 n = normal_at(hit);

        // If the FD-computed normal accidentally points the same way as the
        // viewing ray (the central-difference stencil flipped sign across a
        // primitive boundary), invert it — the surface we just hit must face
        // back toward the camera.
        if (dot3(n, dir) > 0.0f) n = vec3{-n.x, -n.y, -n.z};

        // Material: (albedo, spec_strength, shininess, metallic).
        // metallic=1 zeroes the diffuse and tints the spec by albedo (so the
        // torus reflects its own colour); metallic=0 is plastic-like.
        vec3 albedo;
        float spec_strength;
        float shininess;
        float metallic;
        float reflectivity;  // strength of the mirror-bounce contribution
        if (h.mat == 0) {                                  // matte checker floor
            int cx = (int)floorf(hit.x);
            int cz = (int)floorf(hit.z);
            float c = (((cx + cz) & 1) ? 0.82f : 0.22f);
            albedo = {c, c, c};
            spec_strength = 0.05f; shininess = 8.0f;  metallic = 0.0f; reflectivity = 0.06f;
        } else if (h.mat == 1) {                           // glossy orange orb
            albedo = {0.92f, 0.55f, 0.28f};
            spec_strength = 0.55f; shininess = 64.0f; metallic = 0.0f; reflectivity = 0.0f;
        } else if (h.mat == 2) {                           // metallic cyan torus
            albedo = {0.50f, 0.85f, 0.95f};
            spec_strength = 0.95f; shininess = 192.0f; metallic = 1.0f; reflectivity = 0.55f;
        } else {                                            // semi-gloss green box
            albedo = {0.55f, 0.85f, 0.40f};
            spec_strength = 0.30f; shininess = 24.0f; metallic = 0.0f; reflectivity = 0.0f;
        }

        // Lighting. Clamp dot products to [0,1] so a slightly bad normal at
        // a silhouette can't push the BRDF past 1 and burn the pixel white.
        const vec3 sun = normalize3({0.55f, 1.0f, 0.40f});
        float diff = __saturatef(dot3(n, sun));
        float shad = soft_shadow(hit + n * 1e-2f, sun, 10.0f);
        float occ  = 0.20f + 0.80f * ambient_occlusion(hit, n);

        // Sky ambient that fades with how "up-facing" the surface is.
        float sky_w = __saturatef(0.5f + 0.5f * n.y);
        vec3 sky_col = {0.45f, 0.62f, 0.85f};

        // Diffuse goes to zero on metals — they don't have a Lambertian term.
        float diff_w = (1.0f - metallic);
        vec3 lit;
        lit.x = albedo.x * (0.18f * sky_col.x * sky_w + 0.85f * diff * shad * diff_w) * occ;
        lit.y = albedo.y * (0.18f * sky_col.y * sky_w + 0.85f * diff * shad * diff_w) * occ;
        lit.z = albedo.z * (0.18f * sky_col.z * sky_w + 0.85f * diff * shad * diff_w) * occ;

        // Blinn-Phong specular. Spec colour is white for dielectrics and
        // tinted by albedo for metals (Schlick-style Fresnel proxy).
        vec3 view = {-dir.x, -dir.y, -dir.z};
        vec3 half = normalize3({view.x + sun.x, view.y + sun.y, view.z + sun.z});
        float spec_dot = __saturatef(dot3(n, half));
        float spec = powf(spec_dot, shininess) * spec_strength * shad;
        vec3 spec_col = { 1.0f - metallic + metallic * albedo.x,
                          1.0f - metallic + metallic * albedo.y,
                          1.0f - metallic + metallic * albedo.z };
        lit.x += spec * spec_col.x;
        lit.y += spec * spec_col.y;
        lit.z += spec * spec_col.z;

        // Single-bounce reflection ray for shiny surfaces. Cheap: just sample
        // the scene at the reflected hit (one extra march; if the bounce
        // misses, we sample the sky gradient).
        if (reflectivity > 0.0f) {
            float vn = dot3(dir, n);
            vec3 rdir = { dir.x - 2.0f * vn * n.x,
                          dir.y - 2.0f * vn * n.y,
                          dir.z - 2.0f * vn * n.z };
            rdir = normalize3(rdir);
            vec3 rorigin = hit + n * 2e-3f;
            float tr = march(rorigin, rdir, 96, 30.0f);
            vec3 refl_col;
            if (tr < 0.0f) {
                float sky_t = __saturatef(0.5f + 0.5f * rdir.y);
                refl_col = { 0.55f + 0.30f * sky_t,
                             0.75f + 0.15f * sky_t,
                             0.95f - 0.05f * sky_t };
            } else {
                vec3 rhit = rorigin + rdir * tr;
                SdfHit rh = scene(rhit);
                vec3 ralb;
                if (rh.mat == 0) {
                    int cx = (int)floorf(rhit.x);
                    int cz = (int)floorf(rhit.z);
                    float c = (((cx + cz) & 1) ? 0.82f : 0.22f);
                    ralb = {c, c, c};
                } else if (rh.mat == 1) ralb = {0.92f, 0.55f, 0.28f};
                else if (rh.mat == 2)   ralb = {0.50f, 0.85f, 0.95f};
                else                    ralb = {0.55f, 0.85f, 0.40f};
                // Quick lambert against the same sun, with shadow.
                vec3 rn = normal_at(rhit);
                if (dot3(rn, rdir) > 0.0f) rn = vec3{-rn.x, -rn.y, -rn.z};
                float rdiff = __saturatef(dot3(rn, sun));
                float rshad = soft_shadow(rhit + rn * 1e-2f, sun, 10.0f);
                float rsky  = __saturatef(0.5f + 0.5f * rn.y);
                refl_col.x = ralb.x * (0.18f * sky_col.x * rsky + 0.85f * rdiff * rshad);
                refl_col.y = ralb.y * (0.18f * sky_col.y * rsky + 0.85f * rdiff * rshad);
                refl_col.z = ralb.z * (0.18f * sky_col.z * rsky + 0.85f * rdiff * rshad);
            }
            // Tint reflection by metal albedo (so the cyan torus reflects with
            // a cyan cast); dielectrics get a more neutral mirror.
            vec3 refl_tint = { 1.0f - metallic + metallic * albedo.x,
                               1.0f - metallic + metallic * albedo.y,
                               1.0f - metallic + metallic * albedo.z };
            lit.x += reflectivity * refl_col.x * refl_tint.x;
            lit.y += reflectivity * refl_col.y * refl_tint.y;
            lit.z += reflectivity * refl_col.z * refl_tint.z;
        }

        // Subtle rim from the opposing direction.
        vec3 rim_dir = {-sun.x, sun.y * 0.3f, -sun.z};
        float rim = __saturatef(dot3(n, normalize3(rim_dir)));
        rim = rim * rim;
        lit.x += 0.06f * rim;
        lit.y += 0.07f * rim;
        lit.z += 0.10f * rim;

        // Reinhard tonemap maps [0, ∞) → [0, 1) smoothly — no chance of any
        // channel saturating to 255 even if the lighting model peaks above 1.
        // Then gamma 2.2 via sqrt.
        auto encode = [](float c) {
            c = fmaxf(c, 0.0f);
            c = c / (1.0f + c);            // tonemap
            return (uint8_t)(255.0f * sqrtf(c));
        };
        int idx = (py * p.width + px) * 3;
        p.image[idx + 0] = encode(lit.x);
        p.image[idx + 1] = encode(lit.y);
        p.image[idx + 2] = encode(lit.z);
        return wrap();
    }
};

int main(int argc, char** argv) {
    int width  = (argc > 1) ? atoi(argv[1]) : 1280;
    int height = (argc > 2) ? atoi(argv[2]) : 960;

    andes::scoped_runtime rt(8ULL << 30);
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    uint8_t* image = nullptr;
    cudaMallocManaged(&image, (size_t)width * height * 3);

    // Sky gradient — missed rays leave this through.
    for (int y = 0; y < height; ++y) {
        float t = (float)y / (float)height;
        uint8_t r = (uint8_t)(255.0f * (0.55f + 0.30f * t));
        uint8_t g = (uint8_t)(255.0f * (0.75f + 0.15f * t));
        uint8_t b = (uint8_t)(255.0f * (0.95f - 0.05f * t));
        for (int x = 0; x < width; ++x) {
            int idx = (y * width + x) * 3;
            image[idx + 0] = r; image[idx + 1] = g; image[idx + 2] = b;
        }
    }

    RenderParams p{ width, height, /*max_march_steps*/256, /*t_max*/60.0f, image };

    uint32_t n_pixels = (uint32_t)((uint64_t)width * height);
    uint32_t mtt = 1u;
    while (mtt < n_pixels) mtt <<= 1;
    auto* executor = Exec::builder()
        .max_threads_per_task(mtt)
        .tasks_per_queue(n_pixels + 1024)
        .pool_capacity((uint64_t)n_pixels * 4 + 1024)
        .build();

    auto chain = flow(executor)
        .for_each(SpawnPixels{ p })
        .transform(RenderPixel{ p });

    auto finalized = chain.finalize();

    auto t0 = std::chrono::high_resolution_clock::now();
    finalized.submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double mpix = (double)width * height / 1e6;
    printf("SDF Ray Marcher: %dx%d (%.2f Mpix)\n", width, height, mpix);
    printf("  render time:   %.2f ms\n", ms);
    printf("  throughput:    %.1f Mpix/s\n", mpix / (ms * 1e-3));

    std::ofstream f("raymarch.ppm", std::ios::binary);
    f << "P6\n" << width << ' ' << height << "\n255\n";
    f.write(reinterpret_cast<char*>(image), (size_t)width * height * 3);
    f.close();
    printf("  wrote raymarch.ppm\n");

    cudaFree(image);
    return 0;
}
