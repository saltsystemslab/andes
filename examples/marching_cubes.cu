// Marching Cubes — extract an isosurface from a 3D scalar field as a
// triangle mesh.
//
// Field: 5 metaballs (smooth blobby surface). For each cube of the grid
// we evaluate the field at its 8 corners, build an 8-bit "case index",
// look up the standard Paul Bourke edge + triangle tables, interpolate
// edge crossings, and emit up to 5 triangles into a managed vertex buffer
// via atomic append.
//
// Flow is just `.for_each(NX*NY*NZ) → .transform(MarchCube)` — every cube
// is independent so a single launch handles the whole volume.
//
// Output: mesh.obj — open in macOS Preview / Blender / MeshLab.
//
// Run: ./marching_cubes [grid_size]

#include <andes/andes.cuh>

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <fstream>

#include "marching_cubes_tables.cuh"

using namespace andes;
using Exec = andes::Executor<andes::GpuTaskBase*>;

struct Vec3 { float x, y, z; };
struct Tri  { Vec3 a, b, c; };

struct McParams {
    int   nx, ny, nz;            // cubes per axis
    float x0, y0, z0;            // domain origin
    float dx, dy, dz;            // cube size
    float isolevel;
    Tri*  tri_buffer;
    int   tri_capacity;
    int*  tri_count;             // device atomic
};

// ──────────────────────────────────────────────────────────────────────
// Scalar field — 5 metaballs blended additively. The isosurface F = 1.0
// is a blobby genus-? shape (depends on placement).
// ──────────────────────────────────────────────────────────────────────
__device__ inline float field(float x, float y, float z) {
    const float cx[5] = { -0.35f,  0.35f,  0.00f,  0.00f,  0.10f };
    const float cy[5] = {  0.00f,  0.10f,  0.35f, -0.35f,  0.05f };
    const float cz[5] = {  0.00f,  0.00f,  0.15f, -0.15f,  0.40f };
    const float r2[5] = {  0.18f,  0.16f,  0.14f,  0.13f,  0.10f };
    float v = 0.0f;
    #pragma unroll
    for (int i = 0; i < 5; ++i) {
        float ex = x - cx[i], ey = y - cy[i], ez = z - cz[i];
        float d2 = ex*ex + ey*ey + ez*ez;
        v += r2[i] / fmaxf(d2, 1e-5f);
    }
    return v;
}

// ──────────────────────────────────────────────────────────────────────
// Geometry tables (cube-local)
// ──────────────────────────────────────────────────────────────────────
// Corner offsets in (x,y,z) within a unit cube, indices 0..7 matching the
// Paul Bourke convention (z-major, then y, then x).
__device__ const float corner_off[8][3] = {
    {0,0,0}, {1,0,0}, {1,1,0}, {0,1,0},
    {0,0,1}, {1,0,1}, {1,1,1}, {0,1,1}
};

// Edges 0..11: each connects two corners.
__device__ const int edge_corners[12][2] = {
    {0,1},{1,2},{2,3},{3,0},
    {4,5},{5,6},{6,7},{7,4},
    {0,4},{1,5},{2,6},{3,7}
};

__device__ inline Vec3 interp_edge(Vec3 p0, Vec3 p1, float v0, float v1, float iso) {
    // Guard the divide; if the two corners somehow agree, just pick p0.
    float denom = v1 - v0;
    if (fabsf(denom) < 1e-6f) return p0;
    float t = (iso - v0) / denom;
    return Vec3{ p0.x + t * (p1.x - p0.x),
                 p0.y + t * (p1.y - p0.y),
                 p0.z + t * (p1.z - p0.z) };
}

// ──────────────────────────────────────────────────────────────────────
// Flow stages
// ──────────────────────────────────────────────────────────────────────
struct SpawnCubes {
    McParams p;
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int) const {
        uint64_t n = (uint64_t)p.nx * p.ny * p.nz;
        return DIMS<1>((uint32_t)n);
    }
};

struct MarchCube {
    McParams p;
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int) const {
        uint64_t tid = ctx.get_task_id();
        int nxny = p.nx * p.ny;
        int cz = (int)(tid / nxny);
        int r  = (int)(tid - (uint64_t)cz * nxny);
        int cy = r / p.nx;
        int cx = r - cy * p.nx;

        float ox = p.x0 + cx * p.dx;
        float oy = p.y0 + cy * p.dy;
        float oz = p.z0 + cz * p.dz;

        Vec3  corner_p[8];
        float corner_v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            corner_p[i] = Vec3{ ox + corner_off[i][0] * p.dx,
                                oy + corner_off[i][1] * p.dy,
                                oz + corner_off[i][2] * p.dz };
            corner_v[i] = field(corner_p[i].x, corner_p[i].y, corner_p[i].z);
        }

        // 8-bit case index: a corner is "inside" if field >= iso.
        int idx = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (corner_v[i] >= p.isolevel) idx |= (1 << i);
        }

        int em = mc_edge_table[idx];
        if (em == 0) return wrap();   // all in / all out — no surface

        Vec3 vlist[12];
        #pragma unroll
        for (int e = 0; e < 12; ++e) {
            if (em & (1 << e)) {
                int c0 = edge_corners[e][0];
                int c1 = edge_corners[e][1];
                vlist[e] = interp_edge(corner_p[c0], corner_p[c1],
                                       corner_v[c0], corner_v[c1], p.isolevel);
            }
        }

        for (int t = 0; mc_tri_table[idx][t] != -1; t += 3) {
            int o = atomicAdd(p.tri_count, 1);
            if (o < p.tri_capacity) {
                p.tri_buffer[o] = Tri{
                    vlist[mc_tri_table[idx][t  ]],
                    vlist[mc_tri_table[idx][t+1]],
                    vlist[mc_tri_table[idx][t+2]],
                };
            }
        }
        return wrap();
    }
};

int main(int argc, char** argv) {
    int grid = (argc > 1) ? atoi(argv[1]) : 128;
    int nx = grid, ny = grid, nz = grid;

    // Domain [-0.7, 0.7]^3 — comfortably contains the metaballs.
    const float lo = -0.7f, hi = 0.7f;
    float dx = (hi - lo) / nx;
    float dy = (hi - lo) / ny;
    float dz = (hi - lo) / nz;

    // 5 triangles per cube is the MC worst case, but in practice <<5 emit
    // per cube. Cap at 2 M (108 MB at 9 floats each).
    int tri_cap = 2 * 1024 * 1024;

    andes::scoped_runtime rt(8ULL << 30);
    cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);

    Tri* d_tris = nullptr;
    cudaMallocManaged(&d_tris, (size_t)tri_cap * sizeof(Tri));

    int* d_count = nullptr;
    cudaMallocManaged(&d_count, sizeof(int));
    *d_count = 0;

    McParams p{ nx, ny, nz, lo, lo, lo, dx, dy, dz,
                /*isolevel*/1.0f, d_tris, tri_cap, d_count };

    uint64_t n_cubes = (uint64_t)nx * ny * nz;
    uint32_t mtt = 1u; while (mtt < (uint32_t)n_cubes) mtt <<= 1;
    auto* executor = Exec::builder()
        .max_threads_per_task(mtt)
        .tasks_per_queue((uint32_t)(n_cubes + 1024))
        .pool_capacity(n_cubes * 4 + 1024)
        .build();

    auto chain = flow(executor)
        .for_each(SpawnCubes{ p })
        .transform(MarchCube{ p });

    auto t0 = std::chrono::high_resolution_clock::now();
    chain.finalize().submit(0);
    executor->launch_tasks();
    cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }

    int n_tris = *d_count;
    if (n_tris > tri_cap) {
        printf("WARN: triangle buffer overflowed (%d > %d) — bump tri_cap\n",
               n_tris, tri_cap);
        n_tris = tri_cap;
    }

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("Marching Cubes: %dx%dx%d cubes (%llu cells)\n",
           nx, ny, nz, (unsigned long long)n_cubes);
    printf("  triangles:    %d\n", n_tris);
    printf("  active fraction: %.2f%%\n", 100.0 * n_tris / (double)n_cubes / 5.0);
    printf("  extraction time: %.2f ms  (%.1f Mcubes/s)\n",
           ms, (double)n_cubes / (ms * 1e3));

    // Write OBJ (every triangle gets its own three vertices; no dedupe,
    // which keeps the writer cheap and the mesh "fully unindexed").
    std::ofstream f("mesh.obj");
    f << "# marching cubes mesh, " << n_tris << " triangles, "
      << "grid " << nx << 'x' << ny << 'x' << nz << '\n';
    for (int i = 0; i < n_tris; ++i) {
        const Tri& t = d_tris[i];
        f << "v " << t.a.x << ' ' << t.a.y << ' ' << t.a.z << '\n';
        f << "v " << t.b.x << ' ' << t.b.y << ' ' << t.b.z << '\n';
        f << "v " << t.c.x << ' ' << t.c.y << ' ' << t.c.z << '\n';
    }
    for (int i = 0; i < n_tris; ++i) {
        int b = i * 3 + 1;
        f << "f " << b << ' ' << b+1 << ' ' << b+2 << '\n';
    }
    f.close();
    printf("  wrote mesh.obj\n");

    cudaFree(d_tris);
    cudaFree(d_count);
    return 0;
}
