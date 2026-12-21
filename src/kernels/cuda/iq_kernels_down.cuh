// src/kernels/cuda/iq_kernels_down.cuh - the SwiGLU entries kernel and the native down kernels of iq_kernels.cu
// (single entry, the entries a group at a time, and the eight-lane sub-warp rows).
#pragma once

#include "iq_kernels_multi.cuh"

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>

namespace basalt::kernels {
namespace {

__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (down_k(TD, L.n_ff) / Fmt<TD>::qk), hb = (int) (down_k(TD, L.n_ff) / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] float sc = 1.0f;
        if constexpr (TD == 40) sc = nvfp4_tail((const void*) grp_ptr[g], L)[2];
        for (int e = e0; e < e1; ++e) {
            float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if constexpr (TD == 40) s *= sc;
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

// native_down_kernel with the entries taken GRP_NC at a time.  DEP: launched as a programmatic dependent - the
// block's first group's weight rows are prefetched into L2 before the wait (and, for IQ4_NL, loaded into registers).
// KC > 0 (Lapilli): a down row is KC calls (row_dot_multi's unrolled row; n_ff 1536, a latent width): the same bits
template<int TD, bool DEP = false, int MINB = 1, int KC = 0>   // MINB blocks per SM at least
__global__ void __launch_bounds__(256, MINB) native_down_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups,
                                                                const int32_t* __restrict__ ent_dst,
                                                                const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    constexpr bool PRE = DEP && TD == 20;
    // PRE: this thread's weight words for the block's first group are loaded before the wait (the weights do not
    // depend on the previous kernel), so the first entry batch starts with them in registers
    typename Split<TD>::W pre[5];
    bool pre_ok = false;
    if constexpr (DEP && PRE && TD == 20) {
        if (L.n_ff == 640) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
            if (r < L.n_embd) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r * L.d_row;
                using F = Fmt<TD>;
                constexpr int ks[5] = { 0, 32, 16, 8, 24 };
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    const int k = t + ks[i];
                    pre[i] = Split<TD>::load(wr, k / F::ipb, F::step * (k % F::ipb));
                }
                pre_ok = true;
            }
        }
    }
    if constexpr (DEP) {
        const int rows = L.n_ff == 640 ? (kDown40<TD> ? 32 : TD == 42 ? 16 : 8) : 8;
        const int r0 = blockIdx.x * rows, nr = min(rows, (int) L.n_embd - r0);
        const uint8_t* p = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r0 * L.d_row;
        for (int o = threadIdx.x * 128; o < nr * (int) L.d_row; o += 256 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
        pdl_wait();
        pdl_launch_dependents();   // the tail wait may start polling the tiers once every block is past its wait
    }
    __shared__ uint32_t s_hq_buf[GRP_NC * 20 * 9];
    const int nb = (int) (down_k(TD, L.n_ff) / Fmt<TD>::qk), hb = (int) (down_k(TD, L.n_ff) / 32);
    if constexpr (kDown40<TD>) {   // K = 40 calls per row either way: 8 lanes a row
        if (hb == 20) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const bool use_pre = PRE && pre_ok && g == blockIdx.y && e == e0;
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    __syncthreads();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, 1, true, true>(wr, s_hq, off1, 1, t, s1, pre);
                                else row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            } else row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            tail_scale<TD>(s1, sc);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, 2, true, true>(wr, s_hq, off2, 2, t, s2, pre);
                                else row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            } else row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            tail_scale<TD>(s2, sc);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, GRP_NC, false, true>(wr, s_hq, off, n, t, s, pre);
                                else row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            } else row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            tail_scale<TD>(s, sc);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
    } else if constexpr (TD == 42) {
        if (hb == 20) {
            const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    __syncthreads();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    __syncthreads();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            row_dot_20_sub16<TD, GRP_NC>(wr, s_hq, off, n, t, s);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
        if (hb == 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                const int words = n * (20 * 9);
                __syncthreads();
                for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                __syncthreads();
                if (valid_r) {
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_multi<TD, 1, true>(wr, s_hq, off1, 1, nb, lane, s1);
                        tail_scale<TD>(s1, sc);
                        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                    } else if (n == 2) {
                        const int off2[2] = { 0, 20 };
                        float s2[2];
                        row_dot_multi<TD, 2, true>(wr, s_hq, off2, 2, nb, lane, s2);
                        tail_scale<TD>(s2, sc);
                        if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane];
                    } else {
                        int off[GRP_NC];
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                        float s[GRP_NC];
                        row_dot_multi<TD, GRP_NC>(wr, s_hq, off, n, nb, lane, s);
                        tail_scale<TD>(s, sc);
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                    }
                }
            }
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                if (n == 1) {
                    const int off1[1] = { e * hb };
                    float s1[1];
                    row_dot_multi<TD, 1, true, false, KC>(wr, hq, off1, 1, nb, lane, s1);
                    tail_scale<TD>(s1, sc);
                    if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                } else if (n == 2) {
                    const int off2[2] = { e * hb, (e + 1) * hb };
                    float s2[2];
                    row_dot_multi<TD, 2, true, false, KC>(wr, hq, off2, 2, nb, lane, s2);
                    tail_scale<TD>(s2, sc);
                    if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane];
                } else {
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                    float s[GRP_NC];
                    row_dot_multi<TD, GRP_NC, false, false, KC>(wr, hq, off, n, nb, lane, s);
                    tail_scale<TD>(s, sc);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                }
            }
        }
    }
}

// 8-lane sub-warp row dot for any K = nb * ipb calls: lane t of the eight stands for the warp lanes t, t + 8, t + 16
// and t + 24 of row_dot_multi, each one's calls lane-strided by 32 and summed in the same order, then warp_sum's tree:
// the xor-16 and xor-8 steps inside the lane, the last three across the eight.  The same bits as row_dot_multi with
// every lane busy (a K of 72, n_ff 2304, leaves 24 of 32 lanes idle in row_dot_multi's third pass).
// KC > 0: K == KC at compile time (unrolled, as row_dot_multi's KC).
template<int TY, int NC, bool EXACT_N = false, int KC = 0>
__device__ __forceinline__ void row_dot_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                             int K, int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
    float a[4][NC];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < NC; ++c) a[i][c] = 0.0f;
        const auto call = [&](int k) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::load(row, kbx, iqs);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) a[i][c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
        };
        if constexpr (KC > 0) {
#pragma unroll
            for (int k = t + 8 * i; k < KC; k += 32) call(k);
        } else {
            for (int k = t + 8 * i; k < K; k += 32) call(k);
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(__fadd_rn(a[0][c], a[2][c]), __fadd_rn(a[1][c], a[3][c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(0xffffffffu, s[c], o);
        }
    }
}

// native_down_multi_kernel's generic path with four rows a warp (32 a block) through row_dot_sub8, for a down row of
// kDownSub8Calls calls (n_ff 2304 of 256-value blocks) or of KC calls: the same bits.  DEP: launched as a programmatic
// dependent, the block's first group's rows are prefetched into L2 before the wait.  KC > 0: the row is KC calls,
// unrolled (NVFP4: 72 at n_ff 1152, 32 at n_ff 512; Q8_0 / MXFP8: 144 at n_ff 1152).
constexpr int kDownSub8Calls = 72;
constexpr int kDownSub8Rows = 32;
// (Lapilli) the kernel's body, inlined into native_down_sub8_kernel (its original launch bounds) and native_down_sub8_mb_kernel
template<int TD, bool DEP, int KC>
__device__ __forceinline__ void down_sub8_body(const unsigned long long* __restrict__ grp_ptr,
                                               const int32_t* __restrict__ grp_start,
                                               const int32_t* __restrict__ n_groups,
                                               const int32_t* __restrict__ ent_dst,
                                               const block_q8_1* __restrict__ hq, const NativeExpertLayout& L,
                                               float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    if constexpr (DEP) {
        const int r0 = blockIdx.x * kDownSub8Rows, nr = min(kDownSub8Rows, (int) L.n_embd - r0);
        const uint8_t* p = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r0 * L.d_row;
        for (int o = threadIdx.x * 128; o < nr * (int) L.d_row; o += 256 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
        pdl_wait();
        pdl_launch_dependents();
    }
    const int r = blockIdx.x * kDownSub8Rows + (threadIdx.x >> 3), t = threadIdx.x & 7;
    if (r >= L.n_embd) return;   // whole 8-lane groups leave together: the shuffles stay within the group
    const int K = (int) (down_k(TD, L.n_ff) / Fmt<TD>::qk) * Fmt<TD>::ipb, hb = (int) (down_k(TD, L.n_ff) / 32);
    constexpr int kSub8Kc = KC;
    const size_t w_off = L.down_off + (size_t) r * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[g] + w_off;
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
        for (int e = e0; e < e1; e += GRP_NC) {
            const int n = min(GRP_NC, e1 - e);
            if (n == 1) {
                const int off1[1] = { e * hb };
                float s1[1];
                row_dot_sub8<TD, 1, true, kSub8Kc>(wr, hq, off1, 1, K, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { e * hb, (e + 1) * hb };
                float s2[2];
                row_dot_sub8<TD, 2, true, kSub8Kc>(wr, hq, off2, 2, K, t, s2);
                tail_scale<TD>(s2, sc);
                if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                row_dot_sub8<TD, GRP_NC, false, kSub8Kc>(wr, hq, off, n, K, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            }
        }
    }
}
template<int TD, bool DEP = false, int KC = TD == 40 ? kDownSub8Calls : (TD == 8 || TD == 46) ? 144 : 0>
__global__ void __launch_bounds__(256) native_down_sub8_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_dst,
                                                               const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                               float* __restrict__ out) {
    down_sub8_body<TD, DEP, KC>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}
// (Lapilli, V100) the same body compiled for MINB blocks an SM (experts_minb): the same bits
template<int TD, bool DEP, int MINB, int KC = TD == 40 ? kDownSub8Calls : (TD == 8 || TD == 46) ? 144 : 0>
__global__ void __launch_bounds__(256, MINB) native_down_sub8_mb_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                        const int32_t* __restrict__ grp_start,
                                                                        const int32_t* __restrict__ n_groups,
                                                                        const int32_t* __restrict__ ent_dst,
                                                                        const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                        float* __restrict__ out) {
    down_sub8_body<TD, DEP, KC>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

// ---------------------------------------------------------------- (Lapilli, V100) NVFP4 experts, a lane a block
// An NVFP4 expert's rows with a lane a whole block of 64 values, eight lanes a row and four rows a warp: a block's 36 bytes are five
// aligned 8-byte loads (its four calls made twelve small ones), its activations four 16-byte reads of shared memory, where a block
// of threads stages its entries in the nibbles' order (a column's calls read twenty words of them from global memory), and the loads
// of a row leave before anything waits.  A lane holds, per column, the chains of four of row_dot_multi's lanes: call k = 4 kbx + j
// is lane 4 (kbx % 8) + j's there, and a lane's blocks kbx = g + 8 i come in the same order; the warp's tree is then the exchanges
// of the eight lanes by 4, 2 and 1 and the four chains' own sums: the same bits.
constexpr int kEv70Rows = 4, kEv70Warps = 4, kEv70Cols = 8;   // rows a warp, warps a block, entries a pass
struct Ev70Block {
    uint2 w[5];   // the aligned 8-byte words from the block's first word or the one before it
};
__device__ __forceinline__ Ev70Block ev70_fetch(const uint8_t* block) {
    const uint2* p = reinterpret_cast<const uint2*>(reinterpret_cast<uintptr_t>(block) & ~(uintptr_t) 7);
    Ev70Block b;
#pragma unroll
    for (int i = 0; i < 5; ++i) b.w[i] = basalt::volta::ld_weight(p + i);
    return b;
}
__device__ __forceinline__ unsigned ev70_prmt(unsigned a, unsigned b, unsigned s) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// a word's eight E2M1 codes as INT8 (twice their values, kvalues_fp4), .x its nibbles 0 to 3, .y 4 to 7
__device__ __forceinline__ int2 ev70_codes(unsigned w) {
    const unsigned m = w & 0x77777777u, sel = 0x32103210u | ((w >> 1) & 0x44444444u), m1 = m >> 16, sel1 = sel >> 16;
    const unsigned p0 = ev70_prmt(0x03020100u, 0x0C080604u, m), n0 = ev70_prmt(0xFDFEFF00u, 0xF4F8FAFCu, m);
    const unsigned p1 = ev70_prmt(0x03020100u, 0x0C080604u, m1), n1 = ev70_prmt(0xFDFEFF00u, 0xF4F8FAFCu, m1);
    return make_int2((int) ev70_prmt(p0, n0, sel), (int) ev70_prmt(p1, n1, sel1));
}
// shared memory of a pass: the entries' values [entry][call of a block (4)][block] as int4, then their q8_1 scales [entry][half of a
// block (2)][block] as floats
constexpr size_t ev70_smem(int nb) { return (size_t) kEv70Cols * (size_t) nb * (64 + 8); }
// entry c of the pass (nb blocks of 64 values, 2 nb q8_1 blocks at x) into place, by the block's threads
template<int NB>
__device__ __forceinline__ void ev70_stage(const block_q8_1* x, int c, char* smem) {
    int4* sq = reinterpret_cast<int4*>(smem) + (size_t) c * 4 * NB;
    float* sd = reinterpret_cast<float*>(smem + (size_t) kEv70Cols * NB * 64) + (size_t) c * 2 * NB;
    for (int s = threadIdx.x; s < 4 * NB; s += kEv70Warps * 32) {   // 16 values: half (s & 1) of q8_1 block s / 2
        const block_q8_1* b = x + (s >> 1);
        const unsigned* q = reinterpret_cast<const unsigned*>(b->qs) + 4 * (s & 1);
        const unsigned q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3];
        sq[(size_t) (s & 3) * NB + (s >> 2)] = make_int4((int) ev70_prmt(q0, q2, 0x5140u), (int) ev70_prmt(q0, q2, 0x7362u),
                                                         (int) ev70_prmt(q1, q3, 0x5140u), (int) ev70_prmt(q1, q3, 0x7362u));
        if ((s & 1) == 0) sd[(size_t) ((s >> 1) & 1) * NB + (s >> 2)] = __low2float(b->ds);
    }
}
// `q`: the lane's first kEv70Ahead blocks on their way (block g + 8 i at wr + 36 (g + 8 i)), one more sent for each one used: a compact
// loop (a V100 fetches a small kernel's code from the memory, 0.3 us a KiB of it)
constexpr int kEv70Ahead = 3;
template<int NB, int NC>
__device__ __forceinline__ void ev70_rows(Ev70Block (&q)[kEv70Ahead], const uint8_t* wr, const char* smem, int g, bool odd, float (&out)[NC]) {
    constexpr int IT = (NB + 7) / 8;
    const int4* sq = reinterpret_cast<const int4*>(smem);
    const float* sd = reinterpret_cast<const float*>(smem + (size_t) kEv70Cols * NB * 64);
    const int last = (NB - 1 - g) / 8;   // the lane's last block's i
    float acc[NC][4];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[c][j] = 0.0f;
#pragma unroll 1
    for (int i = 0; i < IT; ++i) {
        const Ev70Block r = q[0];
#pragma unroll
        for (int k = 0; k + 1 < kEv70Ahead; ++k) q[k] = q[k + 1];
        q[kEv70Ahead - 1] = ev70_fetch(wr + 36 * (g + 8 * min(i + kEv70Ahead, last)));   // the last one again: no branch
        const int kbx = g + 8 * i;
        if (i <= last) {
            uint32_t v[9];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                const uint32_t ev = (k & 1) ? r.w[k >> 1].y : r.w[k >> 1].x, od = (k & 1) ? r.w[(k + 1) >> 1].x : r.w[k >> 1].y;
                v[k] = odd ? od : ev;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int2 va = ev70_codes(v[1 + 2 * j]), vb = ev70_codes(v[2 + 2 * j]);
                const float d4 = nvfp4_scale_dev((v[0] >> (8 * j)) & 0xffu);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const int4 a = sq[(size_t) (c * 4 + j) * NB + kbx];
                    int sumi = ggml_cuda_dp4a(va.x, a.x, 0);
                    sumi = ggml_cuda_dp4a(va.y, a.y, sumi);
                    sumi = ggml_cuda_dp4a(vb.x, a.z, sumi);
                    sumi = ggml_cuda_dp4a(vb.y, a.w, sumi);
                    acc[c][j] += sd[(size_t) (c * 2 + (j >> 1)) * NB + kbx] * d4 * (float) sumi;
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
#pragma unroll
        for (int m = 4; m; m >>= 1)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[c][j] += __shfl_xor_sync(0xffffffffu, acc[c][j], m);
        out[c] = (acc[c][0] + acc[c][2]) + (acc[c][1] + acc[c][3]);
    }
}
// the pass's n entries: every lane of a row then holds each one's dot, scaled by the tensor's scale; lane g of the row stores entry g
template<int NB, int NC, class Put>
__device__ __forceinline__ void ev70_pass(Ev70Block (&q)[kEv70Ahead], const uint8_t* wr, const char* smem, int g, bool odd, int n, float sc, const Put& put) {
    float s[NC];
    ev70_rows<NB, NC>(q, wr, smem, g, odd, s);
    float mine = 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c == g) mine = s[c];
    if (g < n) put(g, mine * sc);
}
// the gate and up rows (GU) or the down rows of the groups, as native_gu_multi_kernel and native_down_sub8_kernel; `ent`: the entries'
// token (GU) or destination rows
template<int NB, bool GU>
__global__ void __launch_bounds__(kEv70Warps * 32, 3) native_experts_v70_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                       const int32_t* __restrict__ grp_start,
                                                                       const int32_t* __restrict__ n_groups,
                                                                       const int32_t* __restrict__ ent, const block_q8_1* __restrict__ x,
                                                                       NativeExpertLayout L, float* __restrict__ out, float* __restrict__ up) {
    extern __shared__ __align__(16) char smem[];
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane & 7;
    const int row = (int) blockIdx.x * (kEv70Warps * kEv70Rows) + warp * kEv70Rows + (lane >> 3);
    const bool is_up = GU && row >= (int) L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = GU ? (is_up ? L.up_off : 0) + (size_t) r * L.gu_row : L.down_off + (size_t) r * L.d_row;
    for (int gr = blockIdx.y; gr < ng; gr += gridDim.y) {
        const uint8_t* wr = (const uint8_t*) grp_ptr[gr] + w_off;
        const int e0 = grp_start[gr], e1 = grp_start[gr + 1];
        const bool odd = (reinterpret_cast<uintptr_t>(wr + 36 * g) & 4) != 0;
        for (int c0 = e0; c0 < e1; c0 += kEv70Cols) {
            Ev70Block q[kEv70Ahead];
#pragma unroll
            for (int i = 0; i < kEv70Ahead; ++i) q[i] = ev70_fetch(wr + 36 * (g + 8 * min(i, (NB - 1 - g) / 8)));
            const int n = min(kEv70Cols, e1 - c0);
            if (gr != (int) blockIdx.y || c0 != e0) __syncthreads();   // the entries before are read
#pragma unroll 1
            for (int c = 0; c < n; ++c) ev70_stage<NB>(x + (size_t) (GU ? ent[c0 + c] : c0 + c) * (2 * NB), c, smem);
            const float sc = expert_out_scale<40>(grp_ptr[gr], L, GU ? (is_up ? 1 : 0) : 2);
            __syncthreads();
            const auto put = [&](int c, float v) {
                if constexpr (GU) (is_up ? up : out)[(size_t) (c0 + c) * L.n_ff + r] = v;
                else out[(size_t) ent[c0 + c] * L.n_embd + r] = v;
            };
            if (n == 1) ev70_pass<NB, 1>(q, wr, smem, g, odd, n, sc, put);
            else if (n == 2) ev70_pass<NB, 2>(q, wr, smem, g, odd, n, sc, put);
            else if (n <= 4) ev70_pass<NB, 4>(q, wr, smem, g, odd, n, sc, put);
            else ev70_pass<NB, kEv70Cols>(q, wr, smem, g, odd, n, sc, put);
        }
    }
}
// Whether the kernel above takes a call's NVFP4 experts: a V100's, of 2304 values a gate row and 1152 a down row (or 2816 and 704:
// a MoE of 26B with 128 experts a layer), from
// kEv70Entries entries (three rows of eight experts; in a decode window, a layer's gate and up then down, us, before it / with it: 3 rows
// 86 + 55 / 83 + 49, 4: 107 + 68 / 99 + 59, 6: 147 + 92 / 133 + 80; at 1 and 2 rows 39 + 25 / 43 + 25 and 62 + 37 / 64 + 37).
// BASALT_EXPERTS_V70=0 (read once): never; native_grouped_set_experts_v70 (tests): 1 never, 2 always, 0 as the environment says
constexpr int kEv70Entries = 24;
constexpr int kEv70EntriesNarrow = 8;   // 2816 and 704: from one row (us, the gate, up and down rows, before it / with it: 66 / 62 at 1
                                        // row, 110 / 100 at 2, 163 / 143 at 3, 271 / 235 at 7, 487 / 373 at 16)
int g_experts_v70 = 0;
bool ev70_takes(const NativeExpertLayout& L, int64_t cap_entries) {
    static const bool env_on = [] { const char* e = std::getenv("BASALT_EXPERTS_V70"); return !(e && e[0] == '0' && e[1] == 0); }();
    if (L.gu_type != 40 || L.up_type != 40 || L.d_type != 40) return false;
    if (!(L.n_embd == 2304 && L.n_ff == 1152) && !(L.n_embd == 2816 && L.n_ff == 704)) return false;
    if (g_experts_v70 != 0) return g_experts_v70 == 2;
    if (!env_on || cap_entries < (L.n_ff == 704 ? kEv70EntriesNarrow : kEv70Entries)) return false;
    static std::atomic<int> major[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int m = major[dev].load(std::memory_order_relaxed);
    if (m == 0) {
        if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || m <= 0) {
            (void) cudaGetLastError();
            m = -1;
        }
        major[dev].store(m, std::memory_order_relaxed);
    }
    return m == 7;
}

}  // namespace
}  // namespace basalt::kernels
