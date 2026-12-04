// src/kernels/cuda/decode_f16.cu - (Lapilli, V100) see include/basalt/kernels/decode_f16.hpp.
#include "basalt/kernels/decode_f16.hpp"

#include "basalt/kernels/dense_decode.cuh"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 128;   // a block: kThreads groups side by side, kRounds times (the loads of every round first)
constexpr int kRounds = 4;

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) { return __ldg(reinterpret_cast<const uint32_t*>(p)); }

// the four values of a code word's low nibbles (h = 0) or high ones (h = 1), in byte order, times the half2 s2: fp4_frags's
// lo or hi
__device__ __forceinline__ void fp4_half(uint32_t word, int h, unsigned s2, unsigned (&v)[2]) {
    const uint32_t n = (word >> (4 * h)) & 0x0F0F0F0Fu;                  // a nibble a byte
    const uint32_t p = n | (n >> 4), q = __byte_perm(p, 0u, 0x4420);     // the four side by side
    const uint32_t lo = __byte_perm(kFp4T0, kFp4T1, q), hi = __byte_perm(kFp4T2, kFp4T3, q);
    const uint32_t sign = ((n >> 3) & 0x01010101u) * 0xFFu;              // bytes of ones where a nibble is 8 or more
    const uint32_t b = (lo & ~sign) | (hi & sign);                       // the half's high bytes (its low ones are zero)
    v[0] = hmul2_bits(__byte_perm(0u, b, 0x5040), s2);
    v[1] = hmul2_bits(__byte_perm(0u, b, 0x7060), s2);
}

// a thread: eight values, a group's low nibbles (h = 0: values 0-7) or its high ones (8-15); two neighbours share the group's
// scale and code words, so that every store writes whole 32-byte sectors
__global__ void __launch_bounds__(kThreads) nvfp4_kernel(const uint8_t* __restrict__ src, int64_t units, __half* __restrict__ dst) {
    const int64_t i0 = (int64_t) blockIdx.x * (kThreads * kRounds) + threadIdx.x;
    uint32_t d[kRounds], c0[kRounds], c1[kRounds];
#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
        const int64_t i = i0 + r * kThreads;
        if (i >= units) continue;
        const uint8_t* blk = src + (i >> 3) * 36;
        const int g = (int) ((i >> 1) & 3);
        d[r] = (ld_u32(blk) >> (8 * g)) & 0xFFu;
        c0[r] = ld_u32(blk + 4 + 8 * g);
        c1[r] = ld_u32(blk + 8 + 8 * g);
    }
#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
        const int64_t i = i0 + r * kThreads;
        if (i >= units) continue;
        const unsigned s2 = nvfp4_scale_h2(d[r]);
        unsigned v0[2], v1[2];
        fp4_half(c0[r], (int) (i & 1), s2, v0);
        fp4_half(c1[r], (int) (i & 1), s2, v1);
        *reinterpret_cast<uint4*>(dst + i * 8) = make_uint4(v0[0], v0[1], v1[0], v1[1]);
    }
}

// a thread: 8 values of a block, its FP16 scale and eight int8 (two bytes off a word's alignment in every other block)
__global__ void __launch_bounds__(kThreads) q8_kernel(const uint8_t* __restrict__ src, int64_t groups, __half* __restrict__ dst) {
    const int64_t i0 = (int64_t) blockIdx.x * (kThreads * kRounds) + threadIdx.x;
    unsigned short d[kRounds];
    uint32_t w0[kRounds], w1[kRounds], w2[kRounds];
    int mis[kRounds];
#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
        const int64_t i = i0 + r * kThreads;
        if (i >= groups) continue;
        const uint8_t* blk = src + (i >> 2) * 34;
        const uint8_t* q = blk + 2 + 8 * (int) (i & 3);
        mis[r] = (int) ((uintptr_t) q & 2);
        q -= mis[r];
        d[r] = __ldg(reinterpret_cast<const unsigned short*>(blk));
        w0[r] = ld_u32(q);
        w1[r] = ld_u32(q + 4);
        w2[r] = mis[r] ? ld_u32(q + 8) : 0u;
    }
#pragma unroll
    for (int r = 0; r < kRounds; ++r) {
        const int64_t i = i0 + r * kThreads;
        if (i >= groups) continue;
        const __half2 d2 = __halves2half2(__ushort_as_half(d[r]), __ushort_as_half(d[r]));
        __half2 a0, b0, a1, b1;
        i8x4_to_half(__funnelshift_r(w0[r], w1[r], 8 * mis[r]), a0, b0);
        i8x4_to_half(__funnelshift_r(w1[r], w2[r], 8 * mis[r]), a1, b1);
        *reinterpret_cast<uint4*>(dst + i * 8) =
            make_uint4(h2_bits(__hmul2(a0, d2)), h2_bits(__hmul2(b0, d2)), h2_bits(__hmul2(a1, d2)), h2_bits(__hmul2(b1, d2)));
    }
}

}  // namespace

void decode_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream) {
    if (n <= 0) return;
    const bool fp4 = ggml_type == 40, q8 = ggml_type == 8;
    if ((!fp4 && !q8) || n % (fp4 ? 64 : 32) != 0 || (uintptr_t) src % (fp4 ? 4 : 2) != 0 || (uintptr_t) dst % 16 != 0) {
        basalt::log::error("basalt", "decode_f16: type %d, %lld values", ggml_type, (long long) n);
        std::exit(1);
    }
    const int64_t groups = n / 8;
    const unsigned blocks = (unsigned) ((groups + kThreads * kRounds - 1) / (kThreads * kRounds));
    const auto* s = reinterpret_cast<const uint8_t*>(src);
    auto* d = reinterpret_cast<__half*>(dst);
    if (fp4) nvfp4_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(s, groups, d);
    else q8_kernel<<<blocks, kThreads, 0, (cudaStream_t) stream>>>(s, groups, d);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "decode_f16: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
