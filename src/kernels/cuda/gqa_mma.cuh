// src/kernels/cuda/gqa_mma.cuh - the tensor-core helpers of gqa_attn.cu: shared-memory addresses, ldmatrix and the
// mma wrappers.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- prompt: shared helpers
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    basalt::volta::ldmatrix_x2<false>(r0, r1, smem_u32(p));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::volta::ldmatrix_x4<false>(r0, r1, r2, r3, smem_u32(p));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::volta::ldmatrix_x4<true>(r0, r1, r2, r3, smem_u32(p));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    basalt::volta::mma_16816_f32_f16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1, c[0], c[1], c[2], c[3]);
}
__device__ __forceinline__ void mma16816_h(unsigned (&c)[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    basalt::volta::mma_16816_f16_f16(c[0], c[1], a0, a1, a2, a3, b0, b1, c[0], c[1]);
}
__device__ __forceinline__ void mma16832_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    basalt::volta::mma_16832_s32_s8<false>(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1, c[0], c[1], c[2], c[3]);
}

__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    basalt::volta::ldmatrix_x2<true>(r0, r1, smem_u32(p));
}

}  // namespace
}  // namespace basalt::kernels
