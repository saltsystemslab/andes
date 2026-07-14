// PTX probe: confirm the final (offset-based rederive) smem_allocator emits a
// native atom.shared for the bump pointer, including across an indirect call
// (mirrors the executor invoking run via run_direct).
//
//   nvcc -ptx -arch=sm_90 ... debug/smem_atomic_ptx_probe.cu -o out.ptx
#include <cstdint>
#include <andes/utils/smem_allocator.cuh>

using alloc_fn_t = uint8_t* (*)(andes::smem_allocator*, unsigned);

// Reached only through a function pointer -> compiled standalone, no caller
// provenance. This is where the executor's allocate() effectively lives.
__device__ __noinline__ uint8_t* do_alloc(andes::smem_allocator* a, unsigned sz) {
    return a->allocate(sz);
}
__device__ alloc_fn_t g_alloc_fn = do_alloc;

// Fully-inlined baseline.
extern "C" __global__ void probe_inline(unsigned* out, unsigned nbytes, unsigned sz) {
    extern __shared__ uint32_t smem[];
    andes::smem_allocator a(smem, nbytes);
    out[threadIdx.x] = static_cast<unsigned>(reinterpret_cast<uintptr_t>(a.allocate(sz)));
}

// Indirect call, allocator at dynamic-smem base 0.
extern "C" __global__ void probe_indirect(unsigned* out, unsigned nbytes, unsigned sz) {
    extern __shared__ uint32_t smem[];
    andes::smem_allocator a(smem, nbytes);
    alloc_fn_t f = g_alloc_fn;
    out[threadIdx.x] = static_cast<unsigned>(reinterpret_cast<uintptr_t>(f(&a, sz)));
}

// Indirect call, allocator at a NON-ZERO offset (mirrors the reduce path that
// reserves scratch first). Same do_alloc atomic; base_off just shifts the base.
extern "C" __global__ void probe_indirect_offset(unsigned* out, unsigned nbytes, unsigned sz) {
    extern __shared__ uint32_t smem[];
    andes::smem_allocator a(reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(smem) + 64), nbytes);
    alloc_fn_t f = g_alloc_fn;
    out[threadIdx.x] = static_cast<unsigned>(reinterpret_cast<uintptr_t>(f(&a, sz)));
}
