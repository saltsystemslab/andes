/**
 * @file agg_phase3_unit_wrapper.cu
 * @brief Standalone unit tests for the new Phase 3 data structures.
 *
 * Each test launches one small CUDA kernel that exercises a specific
 * piece of AggOp / AggNode / AggSlot / AggChain functionality and writes
 * a result code into managed memory. No dependence on the full Andes
 * executor / cascade pipeline.
 */

#include "agg_phase3_unit_wrapper.h"
#include <andes/core/agg_phase3.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

using namespace andes;

namespace agg_p3_ut {

void ensure_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(1ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        initialized = true;
    }
}

// Anonymous-namespace kernels (forced to TU-local symbols so we don't
// collide across translation units).

__global__ void k_test_slot_tagging(int* out) {
    int score = 0;

    // INLINE round-trips
    {
        uint64_t t = agg_pack_inline_p3<int>(42);
        if ((t & AGG_KIND_MASK) != AGG_KIND_INLINE) score |= 1;
        if (agg_unpack_inline_p3<int>(t) != 42)        score |= 2;
    }
    {
        uint64_t t = agg_pack_inline_p3<int>(-7);
        if (agg_unpack_inline_p3<int>(t) != -7)        score |= 4;
    }
    {
        uint64_t t = agg_pack_inline_p3<int>(0);
        if (agg_unpack_inline_p3<int>(t) != 0)         score |= 8;
    }
    {
        uint64_t t = agg_pack_inline_p3<int>(1000000000);
        if (agg_unpack_inline_p3<int>(t) != 1000000000) score |= 16;
    }

    // LEAF pack/unpack with a real aligned buffer.
    {
        void* mem = andes::global_malloc(16);
        if (mem == nullptr) { score |= 32; *out = score; return; }
        int* buf = static_cast<int*>(mem);
        uint64_t t = agg_pack_leaf<int>(buf);
        if ((t & AGG_KIND_MASK) != AGG_KIND_LEAF)              score |= 64;
        if (reinterpret_cast<void*>(t & ~AGG_KIND_MASK) != buf) score |= 128;
        andes::global_free(buf);
    }

    // CHILD pack with a fake aligned ptr.
    {
        void* mem = andes::global_malloc(64);
        if (mem == nullptr) { score |= 256; *out = score; return; }
        auto* nodeish = static_cast<AggNode<int>*>(mem);
        uint64_t t = agg_pack_child<int>(nodeish);
        if ((t & AGG_KIND_MASK) != AGG_KIND_CHILD)                 score |= 512;
        if (reinterpret_cast<void*>(t & ~AGG_KIND_MASK) != nodeish) score |= 1024;
        andes::global_free(mem);
    }

    // CHAIN pack with a fake aligned ptr.
    {
        void* mem = andes::global_malloc(64);
        if (mem == nullptr) { score |= 2048; *out = score; return; }
        auto* chainish = static_cast<AggChain<int>*>(mem);
        uint64_t t = agg_pack_chain<int>(chainish);
        if ((t & AGG_KIND_MASK) != AGG_KIND_CHAIN)                  score |= 4096;
        if (reinterpret_cast<void*>(t & ~AGG_KIND_MASK) != chainish) score |= 8192;
        andes::global_free(mem);
    }

    // Slot kind queries.
    {
        // Use 16-aligned faux pointers for kind queries.
        void* a = andes::global_malloc(64); void* b = andes::global_malloc(64);
        void* c = andes::global_malloc(64);
        if (a == nullptr || b == nullptr || c == nullptr) {
            score |= 16384; *out = score; return;
        }
        AggSlot<int> s_leaf   {1, agg_pack_leaf<int>(static_cast<int*>(a))};
        AggSlot<int> s_child  {5, agg_pack_child<int>(static_cast<AggNode<int>*>(b))};
        AggSlot<int> s_chain  {7, agg_pack_chain<int>(static_cast<AggChain<int>*>(c))};
        AggSlot<int> s_inline {1, agg_pack_inline_p3<int>(99)};
        if (agg_slot_kind<int>(s_leaf)   != AGG_KIND_LEAF  ) score |= 32768;
        if (agg_slot_kind<int>(s_child)  != AGG_KIND_CHILD ) score |= 65536;
        if (agg_slot_kind<int>(s_chain)  != AGG_KIND_CHAIN ) score |= 131072;
        if (agg_slot_kind<int>(s_inline) != AGG_KIND_INLINE) score |= 262144;
        andes::global_free(a); andes::global_free(b); andes::global_free(c);
    }

    *out = score;
}

__global__ void k_test_node_alloc(int* out) {
    int score = 0;
    auto* node = agg_node_alloc<int>(
        /*op=*/nullptr,
        /*parent=*/nullptr,
        /*parent_slot=*/nullptr,
        /*parent_pending=*/nullptr,
        /*parent_chain=*/nullptr,
        /*fanout=*/8u,
        /*depth=*/3u);
    if (node == nullptr) { *out = 1; return; }
    if (node->fanout != 8u)             score |= 1;
    if (node->depth != 3u)              score |= 2;
    if (node->pending != 8u)            score |= 4;
    if (node->parent != nullptr)        score |= 8;
    if (node->parent_chain != nullptr)  score |= 16;
    if (node->total_elements != 0)      score |= 32;
    if (node->base_offset != 0)         score |= 64;
    AggSlot<int>* slots = node->slots();
    for (uint32_t i = 0; i < 8; ++i) {
        if (slots[i].count  != 0) score |= 128;
        if (slots[i].tagged != 0) score |= 256;
    }
    andes::global_free(node);
    *out = score;
}

__global__ void k_test_op_init(int* out) {
    int score = 0;
    void* opm = andes::global_malloc(sizeof(AggOp<int>));
    if (opm == nullptr) { *out = 1; return; }
    auto* op = static_cast<AggOp<int>*>(opm);
    agg_op_init<int>(op, /*meta=*/nullptr);

    for (uint32_t d = 0; d < AggOp<int>::MAX_DEPTH; ++d) {
        if (op->node_count[d] != 0u) score |= 1;
        for (uint32_t c = 0; c < AggOp<int>::TOP_CAPACITY; ++c) {
            if (op->chunks_array[d][c] != nullptr) { score |= 2; break; }
        }
    }
    if (op->max_depth      != 0u)      score |= 16;
    if (op->out_buf        != nullptr) score |= 32;
    if (op->total_elements != 0)       score |= 64;
    if (op->meta           != nullptr) score |= 128;

    andes::global_free(op);
    *out = score;
}

__global__ void k_test_register_basic(int* out) {
    int score = 0;
    void* opm = andes::global_malloc(sizeof(AggOp<int>));
    if (opm == nullptr) { *out = 1; return; }
    auto* op = static_cast<AggOp<int>*>(opm);
    agg_op_init<int>(op, /*meta=*/nullptr);

    auto* n0 = agg_node_alloc<int>(op, nullptr, nullptr, nullptr, nullptr, 2u, 0u);
    auto* n1 = agg_node_alloc<int>(op, n0,      nullptr, nullptr, nullptr, 2u, 1u);
    if (n0 == nullptr || n1 == nullptr) { *out = 2; return; }

    agg_node_register<int>(op, n0);
    agg_node_register<int>(op, n1);

    if (op->node_count[0] != 1u)              score |= 1;
    if (op->node_count[1] != 1u)              score |= 2;
    if (agg_node_at<int>(op, 0, 0) != n0)     score |= 4;
    if (agg_node_at<int>(op, 1, 0) != n1)     score |= 8;
    if (op->max_depth != 1u)                  score |= 16;

    andes::global_free(n0);
    andes::global_free(n1);
    if (op->chunks_array[0][0] != nullptr) andes::global_free(op->chunks_array[0][0]);
    if (op->chunks_array[1][0] != nullptr) andes::global_free(op->chunks_array[1][0]);
    andes::global_free(op);
    *out = score;
}

__global__ void k_test_register_grow(int* out, int n_nodes) {
    int score = 0;
    void* opm = andes::global_malloc(sizeof(AggOp<int>));
    if (opm == nullptr) { *out = 1; return; }
    auto* op = static_cast<AggOp<int>*>(opm);
    agg_op_init<int>(op, /*meta=*/nullptr);

    for (int i = 0; i < n_nodes; ++i) {
        auto* n = agg_node_alloc<int>(op, nullptr, nullptr, nullptr, nullptr, 1u, 0u);
        if (n == nullptr) { score |= 1; break; }
        agg_node_register<int>(op, n);
    }
    if (op->node_count[0] != static_cast<uint32_t>(n_nodes)) score |= 2;
    for (int i = 0; i < n_nodes; ++i) {
        if (agg_node_at<int>(op, 0, i) == nullptr) { score |= 4; break; }
    }
    for (int i = 0; i < n_nodes; ++i) {
        AggNode<int>* n = agg_node_at<int>(op, 0, i);
        if (n != nullptr) andes::global_free(n);
    }
    // Free all published chunks at depth 0.
    {
        const uint32_t n_chunks =
            (op->node_count[0] + AggLevelChunk<int>::CAPACITY - 1u) /
            AggLevelChunk<int>::CAPACITY;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            if (op->chunks_array[0][c] != nullptr) andes::global_free(op->chunks_array[0][c]);
        }
    }
    andes::global_free(op);
    *out = score;
}

__global__ void k_test_chain_reserve(int* out, int n_reserves) {
    int score = 0;
    void* cm = andes::global_malloc(sizeof(AggChain<int>));
    if (cm == nullptr) { *out = 1; return; }
    auto* chain = static_cast<AggChain<int>*>(cm);
    chain->parent_node     = nullptr;
    chain->parent_slot_idx = 0;
    chain->count           = 0;
    chain->pending         = 1u;
    chain->_pad            = 0;
    chain->total_elements  = 0;
    chain->head            = nullptr;
    chain->tail            = nullptr;

    AggSlot<int>* prev = nullptr;
    for (int i = 0; i < n_reserves; ++i) {
        auto* slot = agg_chain_reserve_slot<int>(chain);
        if (slot == nullptr) { score |= 1; break; }
        if (slot == prev)                                 score |= 2;
        if (slot->count != 0 || slot->tagged != 0)        score |= 4;
        slot->count = static_cast<uint64_t>(i + 1);
        prev = slot;
    }
    if (chain->count != static_cast<uint32_t>(n_reserves)) score |= 8;

    // Walk and verify markers.
    {
        AggChunk<int>* cur = chain->head;
        int idx = 0;
        while (cur != nullptr && idx < n_reserves) {
            int in_chunk = n_reserves - idx;
            if (in_chunk > static_cast<int>(AggChunk<int>::CAPACITY)) {
                in_chunk = AggChunk<int>::CAPACITY;
            }
            for (int k = 0; k < in_chunk; ++k) {
                if (cur->slots[k].count != static_cast<uint64_t>(idx + 1)) score |= 16;
                idx++;
            }
            cur = cur->next;
        }
        if (idx != n_reserves) score |= 32;
    }

    AggChunk<int>* cur = chain->head;
    while (cur != nullptr) {
        auto* next = cur->next;
        andes::global_free(cur);
        cur = next;
    }
    andes::global_free(chain);
    *out = score;
}

__global__ void k_test_chain_total(int* out) {
    int score = 0;
    void* cm = andes::global_malloc(sizeof(AggChain<int>));
    if (cm == nullptr) { *out = 1; return; }
    auto* chain = static_cast<AggChain<int>*>(cm);
    chain->parent_node     = nullptr;
    chain->parent_slot_idx = 0;
    chain->count           = 0;
    chain->pending         = 1u;
    chain->_pad            = 0;
    chain->total_elements  = 0;
    chain->head            = nullptr;
    chain->tail            = nullptr;

    uint64_t expected = 0;
    for (int i = 0; i < 10; ++i) {
        auto* slot = agg_chain_reserve_slot<int>(chain);
        if (slot == nullptr) { score |= 1; break; }
        slot->count = static_cast<uint64_t>(i + 1);
        expected += slot->count;
    }
    uint64_t total = agg_chain_total<int>(chain);
    if (total != expected) score |= 2;

    AggChunk<int>* cur = chain->head;
    while (cur != nullptr) {
        auto* next = cur->next;
        andes::global_free(cur);
        cur = next;
    }
    andes::global_free(chain);
    *out = score;
}

__global__ void k_alloc_op_global(AggOp<int>** out) {
    void* m = andes::global_malloc(sizeof(AggOp<int>));
    auto* op = static_cast<AggOp<int>*>(m);
    agg_op_init<int>(op, nullptr);
    *out = op;
}

__global__ void k_register_concurrent(AggOp<int>* op, int n_per_thread, int depth) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < n_per_thread; ++i) {
        auto* n = agg_node_alloc<int>(op, nullptr, nullptr, nullptr, nullptr, 1u, depth);
        if (n == nullptr) return;
        agg_node_register<int>(op, n);
        n->total_elements = (static_cast<uint64_t>(tid) << 32) | static_cast<uint64_t>(i);
    }
}

__global__ void k_validate_concurrent(AggOp<int>* op, int depth, uint32_t expected_count,
                                      int* out) {
    int score = 0;
    if (op->node_count[depth] != expected_count) {
        score |= 1;
        printf("[validate] node_count=%u expected=%u\n",
               op->node_count[depth], expected_count);
    }
    uint32_t nulls = 0;
    uint32_t first_null = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < expected_count; ++i) {
        if (agg_node_at<int>(op, depth, i) == nullptr) {
            ++nulls;
            if (first_null == 0xFFFFFFFFu) first_null = i;
        }
    }
    if (nulls > 0) {
        score |= 2;
        printf("[validate] depth=%d expected=%u nulls=%u first_null=%u\n",
               depth, expected_count, nulls, first_null);
    }
    *out = score;
}

__global__ void k_cleanup_concurrent(AggOp<int>* op, int depth) {
    uint32_t count = op->node_count[depth];
    for (uint32_t i = 0; i < count; ++i) {
        AggNode<int>* n = agg_node_at<int>(op, depth, i);
        if (n != nullptr) andes::global_free(n);
    }
    const uint32_t n_chunks =
        (count + AggLevelChunk<int>::CAPACITY - 1u) /
        AggLevelChunk<int>::CAPACITY;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        if (op->chunks_array[depth][c] != nullptr) andes::global_free(op->chunks_array[depth][c]);
    }
    andes::global_free(op);
}

}  // namespace agg_p3_ut

using namespace agg_p3_ut;

// ── Test entry points ────────────────────────────────────────────────────

int test_agg_phase3_slot_tagging() {
    ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_test_slot_tagging<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_phase3_slot_tagging] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_agg_phase3_node_alloc() {
    ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_test_node_alloc<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_phase3_node_alloc] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_agg_phase3_op_init() {
    ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_test_op_init<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_phase3_op_init] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_agg_phase3_register_basic() {
    ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_test_register_basic<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_phase3_register_basic] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_agg_phase3_register_grow() {
    ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_test_register_grow<<<1, 1>>>(d_out, 100);
    cudaDeviceSynchronize();
    int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_phase3_register_grow] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_agg_phase3_chain_reserve() {
    ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_test_chain_reserve<<<1, 1>>>(d_out, 20);
    cudaDeviceSynchronize();
    int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_phase3_chain_reserve] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

int test_agg_phase3_chain_total() {
    ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_test_chain_total<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_phase3_chain_total] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

namespace agg_p3_ut {

// Helper used by all the concurrent stress tests.
__global__ void k_register_at_depth(AggOp<int>* op, int n_per_thread, int depth) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = 0; i < n_per_thread; ++i) {
        auto* n = agg_node_alloc<int>(op, nullptr, nullptr, nullptr, nullptr, 1u, depth);
        if (n == nullptr) return;
        agg_node_register<int>(op, n);
        n->total_elements = (static_cast<uint64_t>(tid) << 32) | static_cast<uint64_t>(i);
    }
}

}  // namespace agg_p3_ut

int test_agg_phase3_register_concurrent() {
    ensure_allocator();

    AggOp<int>** d_op_ptr;
    cudaMallocManaged(&d_op_ptr, sizeof(AggOp<int>*));
    *d_op_ptr = nullptr;
    k_alloc_op_global<<<1, 1>>>(d_op_ptr);
    cudaDeviceSynchronize();

    AggOp<int>* op = *d_op_ptr;
    constexpr int blocks            = 8;
    constexpr int threads_per_block = 32;
    constexpr int per_thread        = 4;
    constexpr int depth             = 5;
    constexpr uint32_t total = blocks * threads_per_block * per_thread;

    k_register_concurrent<<<blocks, threads_per_block>>>(op, per_thread, depth);
    cudaDeviceSynchronize();

    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_validate_concurrent<<<1, 1>>>(op, depth, total, d_out);
    cudaDeviceSynchronize();
    int score = *d_out;

    k_cleanup_concurrent<<<1, 1>>>(op, depth);
    cudaDeviceSynchronize();

    cudaFree(d_out);
    cudaFree(d_op_ptr);

    if (score != 0) {
        fprintf(stderr, "[agg_phase3_register_concurrent] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Stress: cross-chunk boundary ─────────────────────────────────────────

int test_agg_phase3_register_cross_chunks() {
    ensure_allocator();
    AggOp<int>** d_op_ptr;
    cudaMallocManaged(&d_op_ptr, sizeof(AggOp<int>*));
    *d_op_ptr = nullptr;
    k_alloc_op_global<<<1, 1>>>(d_op_ptr);
    cudaDeviceSynchronize();
    AggOp<int>* op = *d_op_ptr;

    // 5000 nodes per depth ⇒ requires ⌈5000/1024⌉ = 5 chunks per depth.
    constexpr int blocks            = 16;
    constexpr int threads_per_block = 64;
    constexpr int per_thread        = 5;
    constexpr int depth             = 2;
    constexpr uint32_t total = blocks * threads_per_block * per_thread;
    static_assert(total > AggLevelChunk<int>::CAPACITY,
                  "stress test should exceed one chunk");
    k_register_at_depth<<<blocks, threads_per_block>>>(op, per_thread, depth);
    cudaDeviceSynchronize();

    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_validate_concurrent<<<1, 1>>>(op, depth, total, d_out);
    cudaDeviceSynchronize();
    int score = *d_out;

    k_cleanup_concurrent<<<1, 1>>>(op, depth);
    cudaDeviceSynchronize();
    cudaFree(d_out);
    cudaFree(d_op_ptr);

    if (score != 0) {
        fprintf(stderr, "[agg_phase3_register_cross_chunks] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}

// ── Stress: multi-depth concurrent registration ──────────────────────────

namespace agg_p3_ut {

__global__ void k_register_multi_depth(AggOp<int>* op, int n_per_thread,
                                        int n_depths) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    // Each thread picks a depth based on its tid mod n_depths, so depths
    // are stressed concurrently.
    int d = static_cast<int>(tid) % n_depths;
    for (int i = 0; i < n_per_thread; ++i) {
        auto* n = agg_node_alloc<int>(op, nullptr, nullptr, nullptr, nullptr,
                                       1u, static_cast<uint32_t>(d));
        if (n == nullptr) return;
        agg_node_register<int>(op, n);
    }
}

__global__ void k_validate_multi_depth(AggOp<int>* op, int n_depths,
                                        uint32_t expected_per_depth, int* out) {
    int score = 0;
    for (int d = 0; d < n_depths; ++d) {
        if (op->node_count[d] != expected_per_depth) {
            score |= 1;
            printf("[validate-md] depth=%d got=%u expected=%u\n",
                   d, op->node_count[d], expected_per_depth);
        }
        for (uint32_t i = 0; i < expected_per_depth; ++i) {
            if (agg_node_at<int>(op, d, i) == nullptr) {
                score |= 2;
                printf("[validate-md] depth=%d slot=%u null\n", d, i);
                break;
            }
        }
    }
    *out = score;
}

__global__ void k_cleanup_multi_depth(AggOp<int>* op, int n_depths) {
    for (int d = 0; d < n_depths; ++d) {
        uint32_t count = op->node_count[d];
        for (uint32_t i = 0; i < count; ++i) {
            AggNode<int>* n = agg_node_at<int>(op, static_cast<uint32_t>(d), i);
            if (n != nullptr) andes::global_free(n);
        }
        const uint32_t n_chunks =
            (count + AggLevelChunk<int>::CAPACITY - 1u) /
            AggLevelChunk<int>::CAPACITY;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            if (op->chunks_array[d][c] != nullptr) andes::global_free(op->chunks_array[d][c]);
        }
    }
    andes::global_free(op);
}

}  // namespace agg_p3_ut

int test_agg_phase3_register_multi_depth() {
    ensure_allocator();
    AggOp<int>** d_op_ptr;
    cudaMallocManaged(&d_op_ptr, sizeof(AggOp<int>*));
    *d_op_ptr = nullptr;
    k_alloc_op_global<<<1, 1>>>(d_op_ptr);
    cudaDeviceSynchronize();
    AggOp<int>* op = *d_op_ptr;

    constexpr int blocks            = 8;
    constexpr int threads_per_block = 32;
    constexpr int per_thread        = 4;
    constexpr int n_depths          = 4;
    constexpr int total_threads = blocks * threads_per_block;
    // Each thread d=tid%4 inserts per_thread nodes at depth d. Threads
    // are evenly partitioned by depth, so expected_per_depth = total/4.
    static_assert(total_threads % n_depths == 0,
                  "thread count must divide evenly across depths for the test");
    constexpr uint32_t expected_per_depth = (total_threads / n_depths) * per_thread;

    k_register_multi_depth<<<blocks, threads_per_block>>>(op, per_thread, n_depths);
    cudaDeviceSynchronize();

    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    k_validate_multi_depth<<<1, 1>>>(op, n_depths, expected_per_depth, d_out);
    cudaDeviceSynchronize();
    int score = *d_out;

    k_cleanup_multi_depth<<<1, 1>>>(op, n_depths);
    cudaDeviceSynchronize();
    cudaFree(d_out);
    cudaFree(d_op_ptr);

    if (score != 0) {
        fprintf(stderr, "[agg_phase3_register_multi_depth] failure bitmap=0x%x\n", score);
        return TEST_FAILURE;
    }
    return TEST_SUCCESS;
}
