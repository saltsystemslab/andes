// compression_demo.cu
// Demonstrates GPU decompression of compressed objects using Andes dynamic task parallelism.
//
// Pattern: CPU compresses objects → compressed data transferred to GPU →
//          GPU decompresses in parallel via Andes flows
//
// Algorithms:
//   RLE     - run-length encoding        (sparse uint8,       seq decomp, ~4-8x ratio)
//   DELTA16 - delta coding + int16 store  (monotone int32,     warp scan,   ~2x ratio)
//   NIBBLE  - 4-bit nibble packing        (uint8 range 0..15,  parallel,    ~2x ratio)
//   LZ4L    - simplified LZ4 block format (repetitive bytes,   seq decomp,  ~2-4x ratio)
//
// Each algorithm runs as a separate Andes flow where one task decompresses one object.
// Parallel algorithms (DELTA16, NIBBLE) use .block<32>() to assign a warp per object.

#include <andes/andes.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <chrono>

using namespace andes;
using ExecutorT = andes::Executor<andes::GpuTaskBase*, andes::TestContext>;

// ============================================================
// Configuration
// ============================================================
static constexpr int N_BLOCKS    = 256;               // objects to compress/decompress
static constexpr int BLOCK_BYTES = 4096;              // bytes per object (4 KB)
static constexpr int BLOCK_I32   = BLOCK_BYTES / 4;  // 1024 int32 per block
static constexpr int MAX_COMP    = BLOCK_BYTES * 2;  // worst-case compressed size

// n_queues: must cover log2(total_threads) + 1 where total_threads = N_BLOCKS * max_block_size
// Derived at compile time so it stays correct if N_BLOCKS or the block<> size changes.
static constexpr int MAX_BLOCK_SIZE = 32;  // largest .block<N>() used in this demo
namespace detail {
    constexpr int ceil_log2(int n, int l = 0) { return (1 << l) >= n ? l : ceil_log2(n, l + 1); }
}
static constexpr int N_QUEUES = detail::ceil_log2(N_BLOCKS * MAX_BLOCK_SIZE) + 1;

// Sanity checks on the block configuration
static_assert(BLOCK_BYTES % 4 == 0,
    "BLOCK_BYTES must be a multiple of 4 (required by DELTA16 int32 packing)");
static_assert(BLOCK_I32 % MAX_BLOCK_SIZE == 0,
    "BLOCK_I32 must be a multiple of MAX_BLOCK_SIZE so warp-scan loops cover complete chunks");

// Estimated PCIe 4.0 x16 bandwidth for "savings" reporting
static constexpr double PCIE_GBS = 16.0;

// ============================================================
// Device globals (set from host before each test via cudaMemcpyToSymbol)
// ============================================================
struct BlockMeta {
    uint32_t comp_size;  // bytes used in compressed pool
    uint32_t orig_size;  // original bytes
};

__device__ BlockMeta* d_meta;
__device__ uint8_t*   d_comp;   // [N_BLOCKS * MAX_COMP]  - compressed input
__device__ uint8_t*   d_out;    // [N_BLOCKS * BLOCK_BYTES] - decompressed output

static void set_device_globals(BlockMeta* meta, uint8_t* comp, uint8_t* out) {
    cudaMemcpyToSymbol(d_meta, &meta, sizeof(BlockMeta*));
    cudaMemcpyToSymbol(d_comp, &comp, sizeof(uint8_t*));
    cudaMemcpyToSymbol(d_out,  &out,  sizeof(uint8_t*));
}

// ============================================================
// Andes helper: spawn N tasks from one initial value
// ============================================================
struct SpawnN {
    template<typename Ctx>
    __device__ DIMS<1> operator()(Ctx& ctx, int n) const {
        return DIMS<1>(n);
    }
};

// ============================================================
// ALGORITHM 1: RLE (Run-Length Encoding)
//
// Format: [(run_len: uint8, value: uint8) * ...]
// Good for: sparse or repetitive byte data
// GPU decomp: sequential per object (one task = one thread)
// ============================================================

static size_t rle_compress_cpu(const uint8_t* src, size_t n, uint8_t* dst) {
    size_t out = 0;
    for (size_t i = 0; i < n; ) {
        uint8_t v   = src[i];
        uint8_t run = 1;
        while (i + run < n && src[i + run] == v && run < 255) ++run;
        dst[out++] = run;
        dst[out++] = v;
        i += run;
    }
    return out;
}

struct RLEDecompress {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int n) const {
        int              idx  = (int)ctx.get_task_id();
        const BlockMeta& meta = d_meta[idx];
        const uint8_t*   src  = d_comp + (size_t)idx * MAX_COMP;
        uint8_t*         dst  = d_out  + (size_t)idx * BLOCK_BYTES;

        uint32_t out = 0;
        for (uint32_t i = 0; i + 1 < meta.comp_size && out < meta.orig_size; i += 2) {
            uint8_t  cnt = src[i];
            uint8_t  val = src[i + 1];
            uint32_t end = out + cnt;
            if (end > meta.orig_size) end = meta.orig_size;
            while (out < end) dst[out++] = val;
        }
        ctx.kill_task();
        return wrap();
    }
};

// ============================================================
// ALGORITHM 2: DELTA16
//
// Format: [first: int32] [delta[1]: int16] [delta[2]: int16] ...
//   where delta[i] = orig[i] - orig[i-1]
// First element stored as int32 to avoid truncation (values can exceed int16 range).
// Good for: monotone or slowly-changing int32 sequences (~2x compression)
// GPU decomp: warp-parallel prefix sum via Hillis-Steele scan
//   - block<32>: 32 threads cooperate per object using warp shuffles
//   - each thread k contributes delta[k] to the scan; dst[k] = first + prefix_sum[k]
// ============================================================

static size_t delta16_compress_cpu(const int32_t* src, size_t n_ints, uint8_t* dst_bytes) {
    // Store first element as int32, then (n_ints-1) int16 deltas
    *reinterpret_cast<int32_t*>(dst_bytes) = src[0];
    int16_t* deltas = reinterpret_cast<int16_t*>(dst_bytes + 4);
    for (size_t i = 1; i < n_ints; ++i)
        deltas[i - 1] = (int16_t)(src[i] - src[i - 1]);
    return 4 + (n_ints - 1) * sizeof(int16_t);
}

struct Delta16Decompress {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int n) const {
        int      idx  = (int)ctx.get_task_id();
        uint32_t rank = ctx.get_block_rank();   // 0..31 within warp team
        auto     team = ctx.get_block_team();   // tiled_partition<32>

        const BlockMeta& meta    = d_meta[idx];
        const uint8_t*   raw     = d_comp + (size_t)idx * MAX_COMP;
        int32_t*         dst     = reinterpret_cast<int32_t*>(d_out + (size_t)idx * BLOCK_BYTES);
        uint32_t         n_ints  = meta.orig_size / 4;

        // First element stored as int32; followed by (n_ints-1) int16 deltas
        int32_t        first  = *reinterpret_cast<const int32_t*>(raw);
        const int16_t* deltas = reinterpret_cast<const int16_t*>(raw + 4);

        // dst[0]   = first
        // dst[i]   = first + sum(deltas[0..i-1])  for i >= 1
        //
        // Each thread k contributes to the warp scan:
        //   d = 0           when ei == 0  (element 0 has no delta)
        //   d = deltas[ei-1] when ei > 0
        // After inclusive scan: d = sum of contributions from rank 0..k
        // Then dst[ei] = first + d + running  where running = sum from previous chunks
        int32_t running = 0;
        for (uint32_t base = 0; base < n_ints; base += 32) {
            uint32_t ei = base + rank;
            int32_t  d;
            if (ei == 0)
                d = 0;                           // element 0: base value, no delta
            else if (ei < n_ints)
                d = (int32_t)deltas[ei - 1];     // delta for element ei
            else
                d = 0;                           // padding beyond array end

            // Hillis-Steele inclusive warp scan
            for (uint32_t off = 1; off < 32; off <<= 1) {
                int32_t other = team.shfl_up(d, off);
                if (rank >= off) d += other;
            }
            d += running;
            if (ei < n_ints) dst[ei] = first + d;
            running = team.shfl(d, 31);
        }
        ctx.kill_task();
        return wrap();
    }
};

// ============================================================
// ALGORITHM 3: NIBBLE PACK
//
// Format: byte[i/2] = (val[i*2] & 0xF) | ((val[i*2+1] & 0xF) << 4)
// Good for: uint8 data with values in range 0..15 (2x compression)
// GPU decomp: embarrassingly parallel - each of 32 threads handles its stride
// ============================================================

static size_t nibble_compress_cpu(const uint8_t* src, size_t n, uint8_t* dst) {
    for (size_t i = 0; i < n; i += 2) {
        uint8_t lo = src[i] & 0xF;
        uint8_t hi = (i + 1 < n) ? (src[i + 1] & 0xF) : 0;
        dst[i / 2]  = lo | (uint8_t)(hi << 4);
    }
    return (n + 1) / 2;
}

struct NibbleDecompress {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int n) const {
        int      idx    = (int)ctx.get_task_id();
        uint32_t rank   = ctx.get_block_rank();  // 0..31

        const BlockMeta& meta   = d_meta[idx];
        const uint8_t*   src    = d_comp + (size_t)idx * MAX_COMP;
        uint8_t*         dst    = d_out  + (size_t)idx * BLOCK_BYTES;
        uint32_t         orig   = meta.orig_size;
        uint32_t         packed = meta.comp_size;

        // Each thread handles every 32nd packed byte (two output bytes each)
        for (uint32_t k = rank; k < packed; k += 32) {
            uint8_t  b    = src[k];
            uint32_t o0   = k * 2;
            uint32_t o1   = o0 + 1;
            if (o0 < orig) dst[o0] = b & 0xF;
            if (o1 < orig) dst[o1] = (b >> 4) & 0xF;
        }
        ctx.kill_task();
        return wrap();
    }
};

// ============================================================
// ALGORITHM 4: LZ4-LITE
//
// Simplified LZ4 block format:
//   Token: (lit_count: high 4 bits) | (match_code: low 4 bits)
//   Followed by lit_count literal bytes
//   If match_code > 0: 1 byte offset; match_len = match_code + 3 (range 4..18)
//
// Good for: repetitive binary data with patterns > 4 bytes (2-4x compression)
// GPU decomp: sequential per object (back-references require serial order)
// ============================================================

static size_t lz4lite_compress_cpu(const uint8_t* src, size_t n, uint8_t* dst) {
    size_t out = 0, i = 0;
    while (i < n) {
        // Greedy search for best match within 255-byte window
        int    best_len = 0, best_off = 0;
        size_t wstart   = (i >= 255) ? (i - 255) : 0;
        for (size_t j = wstart; j < i; ++j) {
            int ml = 0;
            while (ml < 18 && i + ml < n && src[j + ml] == src[i + ml]) ++ml;
            if (ml > best_len) { best_len = ml; best_off = (int)(i - j); }
        }

        if (best_len >= 4) {
            // Emit token with 0 literals + match
            dst[out++] = (uint8_t)(best_len - 3);      // match_code = len-3 (1..15)
            dst[out++] = (uint8_t)best_off;
            i += best_len;
        } else {
            // Emit token with 1 literal, no match
            dst[out++] = (uint8_t)(1 << 4);  // lit_count=1, match_code=0
            dst[out++] = src[i++];
        }
    }
    return out;
}

__device__ void lz4lite_decompress_dev(const uint8_t* __restrict__ src, uint32_t comp,
                                        uint8_t* __restrict__ dst, uint32_t orig) {
    uint32_t in = 0, out = 0;
    while (in < comp && out < orig) {
        uint8_t  tok  = src[in++];
        uint32_t ll   = tok >> 4;    // literal count
        uint32_t mc   = tok & 0xF;   // match code

        // Copy literals
        for (uint32_t j = 0; j < ll && out < orig; ++j)
            dst[out++] = src[in++];

        // Copy back-reference match
        if (mc > 0 && in < comp) {
            uint8_t  off  = src[in++];
            uint32_t mlen = mc + 3;
            uint32_t sp   = out - (uint32_t)off;
            for (uint32_t j = 0; j < mlen && out < orig; ++j)
                dst[out++] = dst[sp + j];
        }
    }
}

struct LZ4LDecompress {
    template<typename Ctx>
    __device__ CudaTuple<> operator()(Ctx& ctx, int n) const {
        int idx = (int)ctx.get_task_id();
        lz4lite_decompress_dev(
            d_comp + (size_t)idx * MAX_COMP, d_meta[idx].comp_size,
            d_out  + (size_t)idx * BLOCK_BYTES, d_meta[idx].orig_size);
        ctx.kill_task();
        return wrap();
    }
};

// ============================================================
// Test data generators
// ============================================================

static void gen_sparse_u8(uint8_t* buf, size_t n) {
    srand(42);
    for (size_t i = 0; i < n; ++i)
        buf[i] = ((rand() % 100) < 90) ? 0 : (uint8_t)(rand() % 255 + 1);
}

static void gen_monotone_i32(int32_t* buf, size_t n) {
    srand(123);
    buf[0] = 10000;
    for (size_t i = 1; i < n; ++i)
        buf[i] = buf[i - 1] + (rand() % 9 + 1);  // deltas 1..9, fit in int16
}

static void gen_nibble_u8(uint8_t* buf, size_t n) {
    srand(999);
    for (size_t i = 0; i < n; ++i) buf[i] = (uint8_t)(rand() % 16);
}

static void gen_repetitive_bytes(uint8_t* buf, size_t n) {
    srand(777);
    // 4 distinct 8-byte patterns repeated in random order.
    // Average repeat distance = 4*8 = 32 bytes, well within the 255-byte match window.
    uint8_t patterns[4][8];
    for (int p = 0; p < 4; ++p)
        for (int j = 0; j < 8; ++j) patterns[p][j] = (uint8_t)(rand() % 256);
    size_t pos = 0;
    while (pos < n) {
        int p = rand() % 4;
        for (int j = 0; j < 8 && pos < n; ++j)
            buf[pos++] = patterns[p][j];
    }
}

// ============================================================
// Generic test runner
// ============================================================

struct TestResult {
    const char* name;
    const char* data_desc;
    size_t      orig_bytes;
    size_t      comp_bytes;
    double      decomp_ms;
    bool        passed;
};

// Returns timing in ms; negative if verification failed
static TestResult run_test(
    ExecutorT*      executor,
    const char*     name,
    const char*     data_desc,
    const uint8_t*  h_orig,
    BlockMeta*      h_meta,
    const uint8_t*  h_comp_flat,
    BlockMeta*      d_meta_ptr,
    uint8_t*        d_comp_ptr,
    uint8_t*        d_out_ptr,
    void            (*launch_fn)(ExecutorT*)
) {
    // Bind device globals once (pointers don't change between runs, only contents)
    set_device_globals(d_meta_ptr, d_comp_ptr, d_out_ptr);

    // Warmup: upload and run once so JIT / kernel-launch overhead is excluded from timing
    cudaMemcpy(d_comp_ptr, h_comp_flat, (size_t)N_BLOCKS * MAX_COMP,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_meta_ptr, h_meta,      (size_t)N_BLOCKS * sizeof(BlockMeta), cudaMemcpyHostToDevice);
    cudaMemset(d_out_ptr, 0, (size_t)N_BLOCKS * BLOCK_BYTES);
    launch_fn(executor);
    cudaDeviceSynchronize();

    // Timed run
    cudaMemcpy(d_comp_ptr, h_comp_flat, (size_t)N_BLOCKS * MAX_COMP,  cudaMemcpyHostToDevice);
    cudaMemcpy(d_meta_ptr, h_meta,      (size_t)N_BLOCKS * sizeof(BlockMeta), cudaMemcpyHostToDevice);
    cudaMemset(d_out_ptr, 0, (size_t)N_BLOCKS * BLOCK_BYTES);
    auto t0 = std::chrono::high_resolution_clock::now();
    launch_fn(executor);
    auto t1 = std::chrono::high_resolution_clock::now();
    double decomp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // Copy back and verify
    std::vector<uint8_t> h_out((size_t)N_BLOCKS * BLOCK_BYTES);
    cudaMemcpy(h_out.data(), d_out_ptr, h_out.size(), cudaMemcpyDeviceToHost);

    int mismatches = 0;
    int first_bad  = -1;
    for (int i = 0; i < N_BLOCKS * BLOCK_BYTES; ++i) {
        if (h_orig[i] != h_out[i]) {
            ++mismatches;
            if (first_bad < 0) first_bad = i;
        }
    }

    // Total compressed bytes
    size_t total_comp = 0;
    for (int b = 0; b < N_BLOCKS; ++b) total_comp += h_meta[b].comp_size;

    if (mismatches > 0) {
        printf("  %-8s  FAILED: %d mismatches (first at byte %d: exp=%u got=%u)\n",
               name, mismatches, first_bad,
               (unsigned)h_orig[first_bad], (unsigned)h_out[first_bad]);
    }

    return {name, data_desc, (size_t)N_BLOCKS * BLOCK_BYTES, total_comp, decomp_ms, mismatches == 0};
}

// ============================================================
// Launch helpers (one per algorithm)
// ============================================================

static void launch_rle(ExecutorT* exec) {
    auto f   = flow(exec).for_each(SpawnN{}).transform(RLEDecompress{});
    auto fin = f.finalize();
    fin.submit(N_BLOCKS);
    exec->launch_tasks();
}

static void launch_delta16(ExecutorT* exec) {
    auto f   = flow(exec).for_each(SpawnN{}).transform(Delta16Decompress{}).block<32>();
    auto fin = f.finalize();
    fin.submit(N_BLOCKS);
    exec->launch_tasks();
}

static void launch_nibble(ExecutorT* exec) {
    auto f   = flow(exec).for_each(SpawnN{}).transform(NibbleDecompress{}).block<32>();
    auto fin = f.finalize();
    fin.submit(N_BLOCKS);
    exec->launch_tasks();
}

static void launch_lz4l(ExecutorT* exec) {
    auto f   = flow(exec).for_each(SpawnN{}).transform(LZ4LDecompress{});
    auto fin = f.finalize();
    fin.submit(N_BLOCKS);
    exec->launch_tasks();
}

// ============================================================
// Print summary table
// ============================================================

static void print_results(const std::vector<TestResult>& results) {
    printf("\n%-10s  %-18s  %-7s  %-6s  %-8s  %-12s  %-12s  %-7s\n",
           "Algorithm", "Data", "Orig MB", "Ratio", "Decomp ms",
           "Decomp GB/s", "PCIe save ms", "Status");
    printf("%-10s  %-18s  %-7s  %-6s  %-8s  %-12s  %-12s  %-7s\n",
           "─────────", "──────────────────", "───────", "──────", "─────────",
           "────────────", "────────────", "───────");

    for (auto& r : results) {
        double orig_mb  = r.orig_bytes / 1e6;
        double ratio    = (r.comp_bytes > 0) ? ((double)r.orig_bytes / r.comp_bytes) : 0.0;
        double tput_gbs = (r.orig_bytes / 1e9) / (r.decomp_ms / 1e3);

        // How long does uncompressed PCIe transfer take vs compressed?
        double direct_ms   = (r.orig_bytes  / 1e9) / PCIE_GBS * 1e3;
        double comp_xfer_ms = (r.comp_bytes  / 1e9) / PCIE_GBS * 1e3;
        double saved_ms    = direct_ms - (comp_xfer_ms + r.decomp_ms);

        printf("%-10s  %-18s  %-7.2f  %-6.2fx  %-9.2f  %-12.2f  %-12.2f  %s\n",
               r.name, r.data_desc, orig_mb, ratio,
               r.decomp_ms, tput_gbs, saved_ms,
               r.passed ? "PASS" : "FAIL");
    }

    printf("\n  PCIe save ms: time saved vs direct uncompressed transfer at %.0f GB/s\n"
           "  (positive = compressed path faster; negative = overhead too high)\n\n",
           PCIE_GBS);
}

// ============================================================
// main
// ============================================================

int main() {
    printf("╔══════════════════════════════════════════════════════════╗\n");
    printf("║        Andes GPU Compression/Decompression Demo          ║\n");
    printf("╠══════════════════════════════════════════════════════════╣\n");
    printf("║  %d objects × %d bytes = %.1f MB per algorithm          ║\n",
           N_BLOCKS, BLOCK_BYTES, N_BLOCKS * BLOCK_BYTES / 1e6);
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    andes::init_global_allocator(2ULL * 1024 * 1024 * 1024, 42);

    ExecutorT* executor = ExecutorT::generate_on_device(N_QUEUES, 4096, 100000, 64);
    if (!executor) {
        fprintf(stderr, "Failed to create Andes executor\n");
        return 1;
    }

    // Device buffers (shared across all tests)
    BlockMeta* d_meta_ptr = nullptr;
    uint8_t*   d_comp_ptr = nullptr;
    uint8_t*   d_out_ptr  = nullptr;
    if (cudaMalloc(&d_meta_ptr, (size_t)N_BLOCKS * sizeof(BlockMeta)) != cudaSuccess ||
        cudaMalloc(&d_comp_ptr, (size_t)N_BLOCKS * MAX_COMP)          != cudaSuccess ||
        cudaMalloc(&d_out_ptr,  (size_t)N_BLOCKS * BLOCK_BYTES)       != cudaSuccess) {
        fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }

    // Host buffers
    std::vector<uint8_t>   h_orig((size_t)N_BLOCKS * BLOCK_BYTES);
    std::vector<uint8_t>   h_comp((size_t)N_BLOCKS * MAX_COMP, 0);
    std::vector<BlockMeta> h_meta((size_t)N_BLOCKS);

    std::vector<TestResult> results;

    // ─────────────────────────────────────────────
    // Test 1: RLE – sparse uint8 data (~4-8x ratio)
    // ─────────────────────────────────────────────
    printf("Running RLE...\n");
    gen_sparse_u8(h_orig.data(), h_orig.size());
    std::fill(h_comp.begin(), h_comp.end(), 0);
    for (int b = 0; b < N_BLOCKS; ++b) {
        size_t cs = rle_compress_cpu(h_orig.data() + b * BLOCK_BYTES, BLOCK_BYTES,
                                      h_comp.data() + b * MAX_COMP);
        h_meta[b] = {(uint32_t)cs, (uint32_t)BLOCK_BYTES};
    }
    results.push_back(run_test(executor, "RLE", "sparse uint8 (90% 0s)",
                               h_orig.data(), h_meta.data(), h_comp.data(),
                               d_meta_ptr, d_comp_ptr, d_out_ptr, launch_rle));

    // ─────────────────────────────────────────────
    // Test 2: DELTA16 – monotone int32 (2x ratio)
    // ─────────────────────────────────────────────
    printf("Running DELTA16...\n");
    gen_monotone_i32(reinterpret_cast<int32_t*>(h_orig.data()),
                     (size_t)N_BLOCKS * BLOCK_I32);
    std::fill(h_comp.begin(), h_comp.end(), 0);
    for (int b = 0; b < N_BLOCKS; ++b) {
        size_t cs = delta16_compress_cpu(
            reinterpret_cast<int32_t*>(h_orig.data() + b * BLOCK_BYTES), BLOCK_I32,
            h_comp.data() + b * MAX_COMP);
        h_meta[b] = {(uint32_t)cs, (uint32_t)BLOCK_BYTES};
    }
    results.push_back(run_test(executor, "DELTA16", "monotone int32",
                               h_orig.data(), h_meta.data(), h_comp.data(),
                               d_meta_ptr, d_comp_ptr, d_out_ptr, launch_delta16));

    // ─────────────────────────────────────────────
    // Test 3: NIBBLE – 4-bit uint8 data (2x ratio)
    // ─────────────────────────────────────────────
    printf("Running NIBBLE...\n");
    gen_nibble_u8(h_orig.data(), h_orig.size());
    std::fill(h_comp.begin(), h_comp.end(), 0);
    for (int b = 0; b < N_BLOCKS; ++b) {
        size_t cs = nibble_compress_cpu(h_orig.data() + b * BLOCK_BYTES, BLOCK_BYTES,
                                         h_comp.data() + b * MAX_COMP);
        h_meta[b] = {(uint32_t)cs, (uint32_t)BLOCK_BYTES};
    }
    results.push_back(run_test(executor, "NIBBLE", "4-bit uint8 (0..15)",
                               h_orig.data(), h_meta.data(), h_comp.data(),
                               d_meta_ptr, d_comp_ptr, d_out_ptr, launch_nibble));

    // ─────────────────────────────────────────────
    // Test 4: LZ4L – repetitive binary data
    // ─────────────────────────────────────────────
    printf("Running LZ4LITE...\n");
    gen_repetitive_bytes(h_orig.data(), h_orig.size());
    std::fill(h_comp.begin(), h_comp.end(), 0);
    for (int b = 0; b < N_BLOCKS; ++b) {
        size_t cs = lz4lite_compress_cpu(h_orig.data() + b * BLOCK_BYTES, BLOCK_BYTES,
                                          h_comp.data() + b * MAX_COMP);
        h_meta[b] = {(uint32_t)cs, (uint32_t)BLOCK_BYTES};
    }
    results.push_back(run_test(executor, "LZ4LITE", "rep. 8B patterns",
                               h_orig.data(), h_meta.data(), h_comp.data(),
                               d_meta_ptr, d_comp_ptr, d_out_ptr, launch_lz4l));

    // ─────────────────────────────────────────────
    // Summary
    // ─────────────────────────────────────────────
    print_results(results);

    cudaFree(d_meta_ptr);
    cudaFree(d_comp_ptr);
    cudaFree(d_out_ptr);
    ExecutorT::free_on_device(executor);
    andes::free_global_allocator();

    int failed = 0;
    for (auto& r : results) if (!r.passed) ++failed;
    printf("Results: %d/%d algorithms passed.\n", (int)results.size() - failed, (int)results.size());
    return failed > 0 ? 1 : 0;
}
