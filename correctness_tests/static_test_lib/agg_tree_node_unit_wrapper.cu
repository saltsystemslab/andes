/**
 * @file agg_tree_node_unit_wrapper.cu
 * @brief Standalone unit tests for AggTreeNode<E, D>.
 *
 * Each test launches one small CUDA kernel that exercises a specific
 * piece of the depth-D tree primitive and writes a result code into
 * managed memory. No dependence on the full Andes executor / cascade
 * pipeline — these are pure data-structure tests.
 */

#include "agg_tree_node_unit_wrapper.h"
#include <andes/core/agg_tree_node.cuh>
#include "gallatin_allocator_inst.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

using namespace andes;

namespace agg_tree_node_ut {

void ensure_allocator() {
    static bool initialized = false;
    if (!initialized) {
        andes_test_init_global_allocator(8ULL * 1024 * 1024 * 1024, 42);
        cudaDeviceSetLimit(cudaLimitStackSize, 16 * 1024);
        initialized = true;
    }
}

// ── Depth 1 ─────────────────────────────────────────────────────────

__global__ void k_test_depth1(int* out) {
    int score = 0;
    const uint64_t fanouts[1] = {8ULL};
    auto* node = AggTreeNode<int, 1>::allocate(fanouts);
    if (node == nullptr) { *out = 1; return; }

    if (node->fanouts[0] != 8u)   score |= 1;
    if (node->strides[0] != 1u)   score |= 2;
    if (node->total_size != 8u)   score |= 4;

    // leaf_offset((i,)) == i
    for (uint64_t i = 0; i < 8; ++i) {
        const uint64_t h[1] = {i};
        if (node->leaf_offset(h) != i) score |= 8;
    }

    andes::global_free(node->data);
    andes::global_free(node);
    *out = score;
}

// ── Depth 2 ─────────────────────────────────────────────────────────

__global__ void k_test_depth2(int* out) {
    int score = 0;
    const uint64_t fanouts[2] = {3ULL, 5ULL};
    auto* node = AggTreeNode<int, 2>::allocate(fanouts);
    if (node == nullptr) { *out = 1; return; }

    if (node->fanouts[0] != 3u)   score |= 1;
    if (node->fanouts[1] != 5u)   score |= 2;
    if (node->strides[0] != 5u)   score |= 4;   // F_1
    if (node->strides[1] != 1u)   score |= 8;
    if (node->total_size != 15u)  score |= 16;

    // leaf_offset((i,j)) == i*F_1 + j == i*5 + j
    for (uint64_t i = 0; i < 3; ++i) {
        for (uint64_t j = 0; j < 5; ++j) {
            const uint64_t h[2] = {i, j};
            const uint64_t expected = i * 5ULL + j;
            if (node->leaf_offset(h) != expected) score |= 32;
        }
    }

    andes::global_free(node->data);
    andes::global_free(node);
    *out = score;
}

// ── Depth 3 ─────────────────────────────────────────────────────────

__global__ void k_test_depth3(int* out) {
    int score = 0;
    const uint64_t fanouts[3] = {2ULL, 3ULL, 4ULL};
    auto* node = AggTreeNode<int, 3>::allocate(fanouts);
    if (node == nullptr) { *out = 1; return; }

    if (node->fanouts[0] != 2u)   score |= 1;
    if (node->fanouts[1] != 3u)   score |= 2;
    if (node->fanouts[2] != 4u)   score |= 4;
    if (node->strides[0] != 12u)  score |= 8;    // F_1 * F_2 = 3*4
    if (node->strides[1] != 4u)   score |= 16;   // F_2     = 4
    if (node->strides[2] != 1u)   score |= 32;
    if (node->total_size != 24u)  score |= 64;   // 2*3*4

    // leaf_offset((1,2,3)) == 1*12 + 2*4 + 3*1 == 23
    {
        const uint64_t h[3] = {1ULL, 2ULL, 3ULL};
        if (node->leaf_offset(h) != 23u) score |= 128;
    }

    // Exhaustive check
    for (uint64_t i = 0; i < 2; ++i)
        for (uint64_t j = 0; j < 3; ++j)
            for (uint64_t k = 0; k < 4; ++k) {
                const uint64_t h[3] = {i, j, k};
                const uint64_t expected = i * 12ULL + j * 4ULL + k;
                if (node->leaf_offset(h) != expected) score |= 256;
            }

    andes::global_free(node->data);
    andes::global_free(node);
    *out = score;
}

// ── Zero-init ───────────────────────────────────────────────────────

__global__ void k_test_zero_init(int* out) {
    int score = 0;
    const uint64_t fanouts[2] = {4ULL, 7ULL};
    auto* node = AggTreeNode<int, 2>::allocate(fanouts);
    if (node == nullptr) { *out = 1; return; }

    for (uint64_t off = 0; off < node->total_size; ++off) {
        if (node->data[off] != 0) {
            score |= 1;
            break;
        }
    }

    andes::global_free(node->data);
    andes::global_free(node);
    *out = score;
}

// ── Concurrent writes ───────────────────────────────────────────────
//
// Many threads (one per leaf) write a unique value at their leaf_slot.
// Since each leaf has a unique offset by construction, no synchronisation
// is needed — the final buffer must match the deterministic linear
// pattern. Run as a 2-D test (D=2, F_0=8, F_1=64 → 512 leaves) to
// exercise the offset math at meaningful concurrency.

using ConcurrentNode = AggTreeNode<int, 2>;

__global__ void k_concurrent_allocate(ConcurrentNode** out_node, uint64_t F0, uint64_t F1) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const uint64_t f[2] = {F0, F1};
    *out_node = ConcurrentNode::allocate(f);
}

__global__ void k_concurrent_writes(ConcurrentNode* node, uint64_t F0, uint64_t F1) {
    const uint64_t tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = F0 * F1;
    if (tid >= total) return;

    // Reconstruct (i, j) from linear thread id — this is the "leaf knows
    // its hierarchy" path. In the real wiring (L5) the framework's
    // per-level for_each context will provide (i, j) directly; here we
    // synthesize them to keep the test self-contained.
    const uint64_t i = tid / F1;
    const uint64_t j = tid % F1;
    const uint64_t h[2] = {i, j};

    // Write a value uniquely identifying this leaf.
    node->leaf_slot(h) = static_cast<int>(i * 1000ULL + j);
}

__global__ void k_concurrent_check(ConcurrentNode* node, uint64_t F0, uint64_t F1, int* out) {
    int score = 0;
    for (uint64_t i = 0; i < F0; ++i) {
        for (uint64_t j = 0; j < F1; ++j) {
            const uint64_t h[2] = {i, j};
            const int got      = node->leaf_slot(h);
            const int expected = static_cast<int>(i * 1000ULL + j);
            if (got != expected) {
                score = 1;
                goto done;
            }
        }
    }
done:
    *out = score;
}

__global__ void k_concurrent_free(ConcurrentNode* node) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    andes::global_free(node->data);
    andes::global_free(node);
}

// ── Tagged-pointer round-trip ───────────────────────────────────────

__global__ void k_tagged_pointer(int* out) {
    int score = 0;

    // Allocate a real gallatin pointer (guaranteed 16-byte aligned).
    void* raw = andes::global_malloc(64);
    if (raw == nullptr) { *out = 1; return; }

    // Untagged: AGG_VIEW_TAG_NODE (= 0). Treated as AggNode.
    if (andes::agg_view_is_tree(raw)) score |= 1;
    if (andes::agg_view_untag(raw) != raw) score |= 2;

    // Tag it as a tree.
    void* tagged = andes::agg_view_tag_tree(raw);
    if (!andes::agg_view_is_tree(tagged)) score |= 4;
    if (andes::agg_view_untag(tagged) != raw) score |= 8;
    if (tagged == raw) score |= 16;  // tag must change the bits

    // Re-tagging is idempotent — same tag, same result.
    void* tagged_again = andes::agg_view_tag_tree(tagged);
    if (tagged_again != tagged) score |= 32;

    // Untagged kind is recoverable.
    if ((reinterpret_cast<uint64_t>(tagged) & andes::AGG_VIEW_TAG_MASK)
        != andes::AGG_VIEW_TAG_TREE) score |= 64;

    andes::global_free(raw);
    *out = score;
}

}  // namespace agg_tree_node_ut

// ── Host wrappers ───────────────────────────────────────────────────

int test_agg_tree_node_depth1() {
    agg_tree_node_ut::ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    agg_tree_node_ut::k_test_depth1<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    const int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_tree_node_depth1] failure bitmap=0x%x\n", score);
        return TEST_TREE_FAILURE;
    }
    return TEST_TREE_SUCCESS;
}

int test_agg_tree_node_depth2() {
    agg_tree_node_ut::ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    agg_tree_node_ut::k_test_depth2<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    const int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_tree_node_depth2] failure bitmap=0x%x\n", score);
        return TEST_TREE_FAILURE;
    }
    return TEST_TREE_SUCCESS;
}

int test_agg_tree_node_depth3() {
    agg_tree_node_ut::ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    agg_tree_node_ut::k_test_depth3<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    const int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_tree_node_depth3] failure bitmap=0x%x\n", score);
        return TEST_TREE_FAILURE;
    }
    return TEST_TREE_SUCCESS;
}

int test_agg_tree_node_zero_init() {
    agg_tree_node_ut::ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    agg_tree_node_ut::k_test_zero_init<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    const int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_tree_node_zero_init] failure bitmap=0x%x\n", score);
        return TEST_TREE_FAILURE;
    }
    return TEST_TREE_SUCCESS;
}

int test_agg_tree_node_concurrent_writes() {
    agg_tree_node_ut::ensure_allocator();

    constexpr uint64_t F0 = 8ULL;
    constexpr uint64_t F1 = 64ULL;
    constexpr uint64_t TOTAL = F0 * F1;

    using NodeT = andes::AggTreeNode<int, 2>;

    // Stash the device-side node pointer in managed memory so we can
    // pass it across kernel boundaries.
    NodeT** d_node;
    cudaMallocManaged(&d_node, sizeof(NodeT*));
    *d_node = nullptr;

    agg_tree_node_ut::k_concurrent_allocate<<<1, 1>>>(d_node, F0, F1);
    cudaDeviceSynchronize();
    if (*d_node == nullptr) {
        cudaFree(d_node);
        fprintf(stderr, "[agg_tree_node_concurrent_writes] allocate returned nullptr\n");
        return TEST_TREE_FAILURE;
    }

    // One thread per leaf — exercise the offset math under real
    // concurrency. 512 leaves fit in 16 blocks of 32 threads.
    constexpr uint32_t BS = 32u;
    const uint32_t n_blocks = static_cast<uint32_t>((TOTAL + BS - 1ULL) / BS);
    agg_tree_node_ut::k_concurrent_writes<<<n_blocks, BS>>>(*d_node, F0, F1);
    cudaDeviceSynchronize();

    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    agg_tree_node_ut::k_concurrent_check<<<1, 1>>>(*d_node, F0, F1, d_out);
    cudaDeviceSynchronize();
    const int score = *d_out;

    agg_tree_node_ut::k_concurrent_free<<<1, 1>>>(*d_node);
    cudaDeviceSynchronize();

    cudaFree(d_out);
    cudaFree(d_node);

    if (score != 0) {
        fprintf(stderr, "[agg_tree_node_concurrent_writes] failure bitmap=0x%x\n", score);
        return TEST_TREE_FAILURE;
    }
    return TEST_TREE_SUCCESS;
}

int test_agg_view_tagged_pointer() {
    agg_tree_node_ut::ensure_allocator();
    int* d_out;
    cudaMallocManaged(&d_out, sizeof(int));
    *d_out = 0;
    agg_tree_node_ut::k_tagged_pointer<<<1, 1>>>(d_out);
    cudaDeviceSynchronize();
    const int score = *d_out;
    cudaFree(d_out);
    if (score != 0) {
        fprintf(stderr, "[agg_view_tagged_pointer] failure bitmap=0x%x\n", score);
        return TEST_TREE_FAILURE;
    }
    return TEST_TREE_SUCCESS;
}
