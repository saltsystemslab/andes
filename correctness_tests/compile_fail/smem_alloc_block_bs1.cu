// Compile-time contract: ctx.smem_alloc_block() is block-cooperative, so calling it
// from a block-size-1 task must be rejected at compile time (static_assert in
// TaskPathContext / LightCtx). Built only by its CTest, never by `all`.
//
//   ANDES_CF_CASE=0  control: the same call in a .block<256>() stage — must compile.
//   ANDES_CF_CASE=1  generic context: block-size-1 single-thread first stage
//                    (runs through TaskPathContext) — must fail.
//   ANDES_CF_CASE=2  typed context: block-size-1 for_each -> transform -> close
//                    (the transform runs in the typed kernel's LightCtx) — must fail.

#include <andes/andes.cuh>

#ifndef ANDES_CF_CASE
#error "define ANDES_CF_CASE (0, 1 or 2)"
#endif

using namespace andes;

struct SpawnN {
    template <typename Ctx>
    __device__ DIMS<1> operator()(Ctx&, uint32_t n) const { return DIMS<1>(n); }
};

struct UsesAllocBlock {
    template <typename Ctx>
    __device__ CudaTuple<uint32_t> operator()(Ctx& ctx, uint32_t x) const {
        auto* p = static_cast<uint32_t*>(ctx.smem_alloc_block(64));
        return wrap(x + (p != nullptr ? 1u : 0u));
    }
};

int main() {
    andes::runtime rt;
#if ANDES_CF_CASE == 0
    auto f = flow(rt).for_each(SpawnN{}).transform(UsesAllocBlock{}).block<256>().close<256>().finalize();
#elif ANDES_CF_CASE == 1
    auto f = flow(rt).transform(UsesAllocBlock{}).for_each(SpawnN{}).close().finalize();
#elif ANDES_CF_CASE == 2
    auto f = flow(rt).for_each(SpawnN{}).transform(UsesAllocBlock{}).close().finalize();
#endif
    f.submit(1024u);
    rt.launch_tasks();
    return 0;
}
