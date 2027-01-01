// include/basalt/kernels/ptx_async.cuh - shared PTX async copy, mbarrier, and CTA bulk copy helpers.
//
// Device-only inline wrappers for cp.async (sm_80+) and mbarrier / cp.async.bulk.shared::cta (sm_90+). Bulk transfers
// always target shared::cta so kernels remain valid on non-cluster launches.
// (Lapilli) On a V100 the cp.async copies are plain ones (volta_compat.cuh: a load and a store, done when the call returns), and what
// needs a barrier of sm_90 stops the kernel: a kernel launched on the wrong card fails, it does not give wrong numbers.
#pragma once

#include "basalt/kernels/volta_compat.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels::ptx {

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp_async_ca_4(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    basalt::volta::cp_async<4>(smem_u32(dst), src);
#endif
}

__device__ __forceinline__ void cp_async_ca_8(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    basalt::volta::cp_async<8>(smem_u32(dst), src);
#endif
}

// Same copies with an L2 prefetch hint: asks the memory system to fetch the whole 128-byte block into L2.
__device__ __forceinline__ void cp_async_ca_8_l2_128(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    basalt::volta::cp_async<8>(smem_u32(dst), src);
#endif
}

__device__ __forceinline__ void cp_async_ca_16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    basalt::volta::cp_async<16>(smem_u32(dst), src);
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    basalt::volta::cp_async<16>(smem_u32(dst), src);
#endif
}

// Same copy with an L2 prefetch hint: asks the memory system to fetch the whole 128-byte block into L2.
__device__ __forceinline__ void cp_async_cg_16_l2_128(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src) : "memory");
#else
    basalt::volta::cp_async<16>(smem_u32(dst), src);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ uint64_t evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void mbarrier_init(void* bar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count) : "memory");
#else
    (void) bar;
    (void) count;
    __trap();
#endif
}

__device__ __forceinline__ void mbarrier_arrive(void* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
#else
    (void) bar;
    __trap();
#endif
}

__device__ __forceinline__ void cp_async_mbarrier_arrive(void* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_u32(bar)) : "memory");
#else
    (void) bar;
    __trap();
#endif
}

__device__ __forceinline__ void mbarrier_expect_tx(void* bar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
                 : "memory");
#else
    (void) bar;
    (void) bytes;
    __trap();
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(void* bar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes)
                 : "memory");
#else
    (void) bar;
    (void) bytes;
    __trap();
#endif
}

__device__ __forceinline__ void mbarrier_wait(void* bar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("{\n.reg .pred done;\nwait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n" ::"r"(smem_u32(bar)),
                 "r"(phase), "r"(0x989680u)
                 : "memory");
#else
    (void) bar;
    (void) phase;
    __trap();
#endif
}

__device__ __forceinline__ void fence_proxy_async_cta() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#else
    __trap();
#endif
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, void* bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
                     smem_u32(dst)),
                 "l"(src), "r"(bytes), "r"(smem_u32(bar))
                 : "memory");
#else
    (void) dst;
    (void) src;
    (void) bytes;
    (void) bar;
    __trap();
#endif
}

__device__ __forceinline__ void bulk_g2s_hint(void* dst, const void* src, uint32_t bytes, void* bar, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], "
                 "%4;" ::"r"(smem_u32(dst)),
                 "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy)
                 : "memory");
#else
    (void) dst;
    (void) src;
    (void) bytes;
    (void) bar;
    (void) policy;
    __trap();
#endif
}

__device__ __forceinline__ void bulk_prefetch_l2(const void* src, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
#else
    (void) src;
    (void) bytes;
#endif
}

}  // namespace basalt::kernels::ptx
