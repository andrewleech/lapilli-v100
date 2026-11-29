#pragma once

#include <cuda_runtime.h>

// (Lapilli) ldmatrix is sm_75 and mma.m16n8k16 sm_80: on Volta volta_compat.cuh's equivalents provide them (the same asm
// word for word above Volta), as Lapilli's Inkling kernels did before upstream gathered these helpers here.
#include "basalt/kernels/volta_compat.cuh"

namespace basalt::models::inkling2::attn_mma {

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    uint32_t r[2];
    basalt::volta::ldsm<2, false>(r, smem_u32(p));
    r0 = r[0]; r1 = r[1];
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    uint32_t r[4];
    basalt::volta::ldsm<4, false>(r, smem_u32(p));
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    uint32_t r[4];
    basalt::volta::ldsm<4, true>(r, smem_u32(p));
    r0 = r[0]; r1 = r[1]; r2 = r[2]; r3 = r[3];
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    const uint32_t a[4] = {a0, a1, a2, a3}, b[2] = {b0, b1};
    const float cin[4] = {c[0], c[1], c[2], c[3]};
    basalt::volta::mma_m16n8k16_f32<false>(c, a, b, cin);
}
}  // namespace basalt::models::inkling2::attn_mma
