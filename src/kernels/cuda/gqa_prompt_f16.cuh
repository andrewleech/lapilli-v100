// src/kernels/cuda/gqa_prompt_f16.cuh - the prompt attention of gqa_attn.cu over the fp16 cache.
#pragma once

#include "gqa_decode.cuh"
#include "gqa_mma.cuh"
#include "gqa_prompt_common.cuh"

#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- prompt, fp16 cache
// Block (query tile, KV head): its 96 rows are the tile's positions times the KV group's query heads (head fastest), so
// a K/V tile is read once for every head of the group.  Warp w owns rows 16 w .. 16 w + 15.  Cells stream in tiles of
// 32.  QK^T on fp16 tensor cores with fp32 accumulation; P V on fp16 tensor cores accumulating each 32-cell tile in
// fp16, added to the fp32 output.  Online softmax in fp32.
constexpr int PNW = 6, PROWS = 16 * PNW, PBN = 32;
constexpr int LDH = HD + 8;    // padded fp16 row (halves)

struct PromptSmem16 {
    __half q[PROWS][LDH];
    __half k[PBN][LDH];
    __half v[PBN][LDH];
};

__global__ void __launch_bounds__(PNW * 32) prompt_f16_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                              const __half* __restrict__ vc, int n_head, int n_kv,
                                                              int64_t pos0, int64_t T, float* __restrict__ out, KvFar far_kv,
                                                              int64_t cs) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    PromptSmem16& sm = *reinterpret_cast<PromptSmem16*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = n_head / n_kv, PB = PROWS / G;   // query heads per KV head, positions per tile
    const int kvh = blockIdx.y;
    const int64_t q0 = (int64_t) (gridDim.x - 1 - blockIdx.x) * PB;   // the longest tiles first
    const int64_t last_pos = min(T, q0 + PB) - 1;
    const int64_t cells = pos0 + last_pos + 1;
    const int g = lane >> 2, tq = lane & 3;
    const int ra = warp * 16 + g, rb = ra + 8;                         // this thread's two rows
    const int64_t pos_a = q0 + ra / G, pos_b = q0 + rb / G;
    const int head_a = kvh * G + ra % G, head_b = kvh * G + rb % G;

    for (int i = tid; i < PROWS * HD / 4; i += PNW * 32) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const int64_t pos = q0 + r / G;
        const int head = kvh * G + r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos < T) v = *reinterpret_cast<const float4*>(q + (pos * n_head + head) * HD + c);
        *reinterpret_cast<__half2*>(&sm.q[r][c]) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&sm.q[r][c + 2]) = __floats2half2_rn(v.z, v.w);
    }

    float o[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_a = kNeg, m_b = kNeg, l_a = 0.0f, l_b = 0.0f;
    const int n_tiles = (int) ((cells + PBN - 1) / PBN);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int64_t c0 = (int64_t) ti * PBN;
        __syncthreads();   // the previous tile is consumed (and the query tile is written)
        for (int i = tid; i < PBN * HD / 8; i += PNW * 32) {
            const int r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            const bool ok = c0 + r < cells;
            int64_t cell = ok ? c0 + r : 0;
            const bool fa = kv_far(far_kv, cell);
            cp16(&sm.k[r][c], kv_head(fa ? (const __half*) far_kv.k : kc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
            cp16(&sm.v[r][c], kv_head(fa ? (const __half*) far_kv.v : vc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
        }
        (basalt::volta::cp_async_commit(), basalt::volta::cp_async_wait<0>());
        __syncthreads();

        // S = Q K^T for the warp's 16 rows and the tile's 32 cells (four 8-cell tiles)
        float s[PBN / 8][4];
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sm.q[warp * 16 + (lane & 15)][k + (lane >> 4) * 8]);
#pragma unroll
            for (int n = 0; n < PBN / 8; n += 2) {
                unsigned b0, b1, b2, b3;
                ldsm_x4(b0, b1, b2, b3, &sm.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][k + ((lane >> 3) & 1) * 8]);
                mma16816(s[n], a0, a1, a2, a3, b0, b1);
                mma16816(s[n + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        // mask and online softmax: thread holds rows ra (s[n][0..1]) and rb (s[n][2..3])
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t cell = c0 + n * 8 + tq * 2 + (i & 1);
                const int64_t pos = i < 2 ? pos_a : pos_b;
                const bool vis = cell <= pos0 + pos && cell < cells;
                s[n][i] = vis ? s[n][i] * kScaleLog2 : kNeg;
                if (i < 2) mx_a = fmaxf(mx_a, s[n][i]);
                else mx_b = fmaxf(mx_b, s[n][i]);
            }
        mx_a = quad_max(mx_a);
        mx_b = quad_max(mx_b);
        const float sc_a = exp2f(m_a - mx_a), sc_b = exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        float ps_a = 0.0f, ps_b = 0.0f;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) {
            s[n][0] = s[n][0] <= kNeg ? 0.0f : exp2f(s[n][0] - m_a);
            s[n][1] = s[n][1] <= kNeg ? 0.0f : exp2f(s[n][1] - m_a);
            s[n][2] = s[n][2] <= kNeg ? 0.0f : exp2f(s[n][2] - m_b);
            s[n][3] = s[n][3] <= kNeg ? 0.0f : exp2f(s[n][3] - m_b);
            ps_a += s[n][0] + s[n][1];
            ps_b += s[n][2] + s[n][3];
        }
        l_a = l_a * sc_a + ps_a;
        l_b = l_b * sc_b + ps_b;
        // O = O * scale + P V, the tile's P V summed in fp16 on the tensor cores
        unsigned pa[PBN / 16][4];
#pragma unroll
        for (int j = 0; j < PBN / 16; ++j) {
            pa[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
            pa[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
            pa[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
            pa[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
        }
#pragma unroll
        for (int n = 0; n < HD / 8; n += 2) {
            unsigned d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
            for (int j = 0; j < PBN / 16; ++j) {
                unsigned b0, b1, b2, b3;
                // V rows are cells (k), columns dims (n): transposed loads give the col-major B of dims n*8.., n*8+8..
                ldsm_x4_t(b0, b1, b2, b3, &sm.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
                mma16816_h(d0, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b0, b1);
                mma16816_h(d1, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b2, b3);
            }
            const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
            const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
            o[n][0] = fmaf(o[n][0], sc_a, e0.x); o[n][1] = fmaf(o[n][1], sc_a, e0.y);
            o[n][2] = fmaf(o[n][2], sc_b, e1.x); o[n][3] = fmaf(o[n][3], sc_b, e1.y);
            o[n + 1][0] = fmaf(o[n + 1][0], sc_a, f0.x); o[n + 1][1] = fmaf(o[n + 1][1], sc_a, f0.y);
            o[n + 1][2] = fmaf(o[n + 1][2], sc_b, f1.x); o[n + 1][3] = fmaf(o[n + 1][3], sc_b, f1.y);
        }
    }
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) {
        const int col = n * 8 + tq * 2;
        if (pos_a < T) *reinterpret_cast<float2*>(out + (pos_a * n_head + head_a) * HD + col) = make_float2(o[n][0] * ia, o[n][1] * ia);
        if (pos_b < T) *reinterpret_cast<float2*>(out + (pos_b * n_head + head_b) * HD + col) = make_float2(o[n][2] * ib, o[n][3] * ib);
    }
}

// ---------------------------------------------------------------- prompt on Volta's tensor cores
// prompt_wmma_kernel: prompt_f16_kernel's tiling (block = 16 positions x the KV group's 6 heads, 96 rows; warp w rows
// 16 w ..; cells by tiles of 32, read once for the block) on nvcuda::wmma 16x16x16 (fp16 in, fp32 accumulate: the
// V100's own tensor cores, where the m16n8 mma and ldmatrix of both prompt kernels are emulated), for the fp16 AND the
// int8 cache (K and V decoded to fp16 as the decode kernels decode them: code x scale rounded once).  Q x 1/sqrt(HD)
// log2(e) in fp16 (the decode kernels' queries), S kept in two accumulator fragments, the online softmax of a row over
// its 4 lanes (Volta's accumulator layout, measured: a lane holds rows r0 and r0 + 2; the 4 lanes of a row differ in
// bits 1 and 3), P through a warp tile into A's layout, O = O alpha + P V accumulated in fp32 (the fp16 kernel sums a
// tile's P V in fp16).  Another rounding than the int8 prompt kernel (which rounds Q and P to 8 bits): the decode path's
// kind of arithmetic.  The default on Volta (prompt_wmma_on: BASALT_ATTN_PROMPT=i8 for the int8 kernel).
constexpr int WNW = 6, WROWS = 16 * WNW, WBN = 32;
struct PromptSmemW {
    __half q[WROWS][LDH];
    __half k[WBN][LDH];
    __half v[WBN][LDH];
    __half p[WNW][16][WBN + 8];
};

template <bool POOL>
__global__ void __launch_bounds__(WNW * 32, 1) prompt_wmma_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                                 const __half* __restrict__ vc, KvInt8 q8, int n_head, int n_kv,
                                                                 int64_t pos0, int64_t T, float* __restrict__ out, KvFar far_kv) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    PromptSmemW& sm = *reinterpret_cast<PromptSmemW*>(smem_raw);
    constexpr int NDF = HD / 16;   // the warp's 16-dim output fragments
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = n_head / n_kv, PB = WROWS / G;
    const int kvh = blockIdx.y;
    const int64_t q0 = (int64_t) (gridDim.x - 1 - blockIdx.x) * PB;   // the longest tiles first
    const int64_t last_pos = min(T, q0 + PB) - 1;
    const int64_t cells = pos0 + last_pos + 1;
    const bool i8 = q8.k != nullptr;
    const float scale = kScaleLog2;
    for (int i = tid; i < WROWS * HD / 4; i += WNW * 32) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const int64_t pos = q0 + r / G;
        const int head = kvh * G + r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos < T) v = *reinterpret_cast<const float4*>(q + (pos * n_head + head) * HD + c);
        *reinterpret_cast<__half2*>(&sm.q[r][c]) = __floats2half2_rn(v.x * scale, v.y * scale);
        *reinterpret_cast<__half2*>(&sm.q[r][c + 2]) = __floats2half2_rn(v.z * scale, v.w * scale);
    }
    // the lane's two rows of the warp's 16 (accumulator elements 0, 1, 4, 5 and 2, 3, 6, 7) and their positions
    const int r0 = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);
    const int ra = warp * 16 + r0, rb = ra + 2;
    const int64_t pos_a = q0 + ra / G, pos_b = q0 + rb / G;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[NDF];
#pragma unroll
    for (int j = 0; j < NDF; ++j) wmma::fill_fragment(fo[j], 0.0f);
    float m_a = kNeg, m_b = kNeg, l_a = 0.0f, l_b = 0.0f;
    const int n_tiles = (int) ((cells + WBN - 1) / WBN);
    for (int ti = 0; ti < n_tiles; ++ti) {
        const int64_t c0 = (int64_t) ti * WBN;
        __syncthreads();   // the previous tile is consumed (and the queries are written)
        for (int i = tid; i < WBN * HD / 8; i += WNW * 32) {   // 8 values a step, fp16 in shared memory
            const int r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            const bool ok = c0 + r < cells;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = kw;
            if (ok) {
                int64_t cell = c0 + r;
                const bool fa = kv_far(far_kv, cell);
                // (Lapilli, v0.13) with the KV pool (POOL) every cell through kv_head, a position's cells side by side; without it
                // the v0.12 reads, word for word
                if constexpr (POOL) {
                    if (i8) {
                        const KvInt8& c8 = fa ? far_kv.q8 : q8;
                        const int2 kb = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.k, c8.cs, cell, n_kv, kvh, HD) + c);
                        const int2 vb = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.v, c8.cs, cell, n_kv, kvh, HD) + c);
                        const __half ksh = __ushort_as_half(kv_head((const uint16_t*) c8.ks, c8.cs, cell, n_kv, kvh, HD / 64)[c / 64]);
                        const __half vsh = __ushort_as_half(kv_head((const uint16_t*) c8.vs, c8.cs, cell, n_kv, kvh, HD / 64)[c / 64]);
                        const __half2 ks2 = __halves2half2(ksh, ksh), vs2 = __halves2half2(vsh, vsh);
                        __half2 h[4];
                        i8x4_to_half((unsigned) kb.x, h[0], h[1]);
                        i8x4_to_half((unsigned) kb.y, h[2], h[3]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], ks2);
                        kw = *reinterpret_cast<uint4*>(h);
                        i8x4_to_half((unsigned) vb.x, h[0], h[1]);
                        i8x4_to_half((unsigned) vb.y, h[2], h[3]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], vs2);
                        vw = *reinterpret_cast<uint4*>(h);
                    } else {
                        kw = *reinterpret_cast<const uint4*>(kv_head(fa ? (const __half*) far_kv.k : kc, fa ? 0 : q8.cs, cell, n_kv, kvh, HD) + c);
                        vw = *reinterpret_cast<const uint4*>(kv_head(fa ? (const __half*) far_kv.v : vc, fa ? 0 : q8.cs, cell, n_kv, kvh, HD) + c);
                    }
                } else {
                    const int64_t row = cell * n_kv + kvh;
                    if (i8) {
                        const KvInt8& c8 = fa ? far_kv.q8 : q8;
                        const int2 kb = *reinterpret_cast<const int2*>(c8.k + row * HD + c);
                        const int2 vb = *reinterpret_cast<const int2*>(c8.v + row * HD + c);
                        const __half ksh = __ushort_as_half(c8.ks[row * (HD / 64) + c / 64]);
                        const __half vsh = __ushort_as_half(c8.vs[row * (HD / 64) + c / 64]);
                        const __half2 ks2 = __halves2half2(ksh, ksh), vs2 = __halves2half2(vsh, vsh);
                        __half2 h[4];
                        i8x4_to_half((unsigned) kb.x, h[0], h[1]);
                        i8x4_to_half((unsigned) kb.y, h[2], h[3]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], ks2);
                        kw = *reinterpret_cast<uint4*>(h);
                        i8x4_to_half((unsigned) vb.x, h[0], h[1]);
                        i8x4_to_half((unsigned) vb.y, h[2], h[3]);
#pragma unroll
                        for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], vs2);
                        vw = *reinterpret_cast<uint4*>(h);
                    } else {
                        kw = *reinterpret_cast<const uint4*>((fa ? (const __half*) far_kv.k : kc) + row * HD + c);
                        vw = *reinterpret_cast<const uint4*>((fa ? (const __half*) far_kv.v : vc) + row * HD + c);
                    }
                }
            }
            *reinterpret_cast<uint4*>(&sm.k[r][c]) = kw;
            *reinterpret_cast<uint4*>(&sm.v[r][c]) = vw;
        }
        __syncthreads();
        if ((int64_t) warp * 16 / G + q0 >= T) continue;   // the warp's rows are past the chunk (it keeps the barriers)
        // S = Q K^T: the warp's 16 rows, cells 0..15 and 16..31
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[2];
        wmma::fill_fragment(fs[0], 0.0f);
        wmma::fill_fragment(fs[1], 0.0f);
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sm.q[warp * 16][k], LDH);
#pragma unroll
            for (int ct = 0; ct < 2; ++ct) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sm.k[ct * 16][k], LDH);
                wmma::mma_sync(fs[ct], fa, fb, fs[ct]);
            }
        }
        // the mask, then the online softmax: element e of fragment ct is row r0 + (e & 2), cell
        // 16 ct + 8 ((lane >> 3) & 1) + 4 (e >> 2) + (lane & 2) + (e & 1)
        float mx_a = -INFINITY, mx_b = -INFINITY;
#pragma unroll
        for (int ct = 0; ct < 2; ++ct)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t cell = c0 + 16 * ct + 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1);
                const int64_t pos = (e & 2) ? pos_b : pos_a;
                const bool vis = cell <= pos0 + pos && cell < cells;
                fs[ct].x[e] = vis ? fs[ct].x[e] : -INFINITY;
                if (e & 2) mx_b = fmaxf(mx_b, fs[ct].x[e]);
                else mx_a = fmaxf(mx_a, fs[ct].x[e]);
            }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
        const float na = fmaxf(m_a, mx_a), nb = fmaxf(m_b, mx_b);
        const float al_a = exp2f(m_a - na), al_b = exp2f(m_b - nb);
        m_a = na;
        m_b = nb;
        float ps_a = 0.0f, ps_b = 0.0f;
        __half (*pw)[WBN + 8] = sm.p[warp];
#pragma unroll
        for (int ct = 0; ct < 2; ++ct)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float pr = fs[ct].x[e] == -INFINITY ? 0.0f : exp2f(fs[ct].x[e] - ((e & 2) ? m_b : m_a));
                if (e & 2) ps_b += pr;
                else ps_a += pr;
                pw[r0 + (e & 2)][16 * ct + 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1)] = __float2half_rn(pr);
            }
        ps_a += __shfl_xor_sync(0xffffffffu, ps_a, 2);
        ps_a += __shfl_xor_sync(0xffffffffu, ps_a, 8);
        ps_b += __shfl_xor_sync(0xffffffffu, ps_b, 2);
        ps_b += __shfl_xor_sync(0xffffffffu, ps_b, 8);
        l_a = fmaf(l_a, al_a, ps_a);
        l_b = fmaf(l_b, al_b, ps_b);
        __syncwarp();
        // O = O alpha + P V
#pragma unroll
        for (int j = 0; j < NDF; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) fo[j].x[e] *= (e & 2) ? al_b : al_a;
#pragma unroll
        for (int kk = 0; kk < WBN; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::load_matrix_sync(fp, &pw[0][kk], WBN + 8);
#pragma unroll
            for (int j = 0; j < NDF; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::load_matrix_sync(fv, &sm.v[kk][16 * j], LDH);
                wmma::mma_sync(fo[j], fp, fv, fo[j]);
            }
        }
        __syncwarp();   // the P tile is free for the next tile
    }
    const float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
    const int head_a = kvh * G + ra % G, head_b = kvh * G + rb % G;
#pragma unroll
    for (int j = 0; j < NDF; ++j)
#pragma unroll
        for (int e = 0; e < 8; ++e) {   // element e: row r0 + (e & 2), dim 16 j + 8 ((lane >> 3) & 1) + 4 (e >> 2) + (lane & 2) + (e & 1)
            const int d = 16 * j + 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1);
            if (e & 2) {
                if (pos_b < T) out[(pos_b * n_head + head_b) * HD + d] = fo[j].x[e] * ib;
            } else {
                if (pos_a < T) out[(pos_a * n_head + head_a) * HD + d] = fo[j].x[e] * ia;
            }
        }
}

// prompt_wmma8_kernel: the same arithmetic, step for step (a row's bits are prompt_wmma_kernel's), laid out to keep the tensor
// cores fed.  A V100's SM runs a warp on one of four schedulers, each with two of its eight tensor cores: six warps leave two
// schedulers idle half of the time, eight fill them (128 rows a block: PB = 128 / G positions of the KV group's G heads, the
// rows past PB G idle).  A cell tile's K and V share one shared-memory tile, the next one's loaded into registers while the
// tensor cores multiply; a tile every row of the block sees takes the softmax without its masks; a row's accumulators are
// scaled only when one of the warp's 16 rows has a new maximum (times one otherwise).  SPLIT: the block takes one of
// gridDim.z runs of its cell tiles and leaves its rows normalized by their own sum, with their (maximum, sum), to
// prompt_wmma8_merge_kernel: a short chunk over a long cache has too few blocks for the card's SMs.
constexpr int W8NW = 8, W8ROWS = 16 * W8NW, W8NTH = 32 * W8NW;
struct PromptSmemW8 {
    __half q[W8ROWS][LDH];
    __half kv[WBN][LDH];
    __half p[W8NW][16][WBN + 8];
};
static_assert(sizeof(PromptSmemW8) <= 98304, "a V100's dynamic shared memory");

template <bool I8, bool SPLIT, bool POOL>
__global__ void __launch_bounds__(W8NTH, 1) prompt_wmma8_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                               const __half* __restrict__ vc, KvInt8 q8, int n_head, int n_kv,
                                                               int64_t pos0, int64_t T, float* __restrict__ out, KvFar far_kv,
                                                               float2* __restrict__ stats) {
    using namespace nvcuda;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    PromptSmemW8& sm = *reinterpret_cast<PromptSmemW8*>(smem_raw);
    constexpr int NDF = HD / 16;   // the warp's 16-dim output fragments
    constexpr int LPT = WBN / W8NW;   // a thread's 8-value pieces of a tile: cells warp + 8 u
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = n_head / n_kv, PB = W8ROWS / G;
    const int kvh = blockIdx.y;
    const int64_t q0 = (int64_t) (gridDim.x - 1 - blockIdx.x) * PB;   // the longest tiles first
    const int64_t last_pos = min(T, q0 + PB) - 1;
    const int64_t cells = pos0 + last_pos + 1;
    const float scale = kScaleLog2;
    for (int i = tid; i < W8ROWS * HD / 4; i += W8NTH) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const int64_t pos = q0 + r / G;
        const int head = kvh * G + r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < PB * G && pos < T) v = *reinterpret_cast<const float4*>(q + (pos * n_head + head) * HD + c);
        *reinterpret_cast<__half2*>(&sm.q[r][c]) = __floats2half2_rn(v.x * scale, v.y * scale);
        *reinterpret_cast<__half2*>(&sm.q[r][c + 2]) = __floats2half2_rn(v.z * scale, v.w * scale);
    }
    // the lane's two rows of the warp's 16 (accumulator elements 0, 1, 4, 5 and 2, 3, 6, 7) and their positions
    const int r0 = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);
    const int ra = warp * 16 + r0, rb = ra + 2;
    const int64_t pos_a = q0 + ra / G, pos_b = q0 + rb / G;
    const bool live_a = ra < PB * G && pos_a < T, live_b = rb < PB * G && pos_b < T;
    const bool mine = warp * 16 < PB * G && q0 + warp * 16 / G < T;   // the warp has a row (it keeps the barriers)
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[NDF];
#pragma unroll
    for (int j = 0; j < NDF; ++j) wmma::fill_fragment(fo[j], 0.0f);
    float m_a = kNeg, m_b = kNeg, l_a = 0.0f, l_b = 0.0f;
    const int n_tiles = (int) ((cells + WBN - 1) / WBN);
    const int ti0 = SPLIT ? (int) ((int64_t) n_tiles * blockIdx.z / gridDim.z) : 0;
    const int ti1 = SPLIT ? (int) ((int64_t) n_tiles * (blockIdx.z + 1) / gridDim.z) : n_tiles;
    const int seen = (int) min((int64_t) n_tiles, (pos0 + q0 + 1) / WBN);   // the tiles whose cells every row sees
    uint4 fk[LPT], fv[LPT];   // the next tile's K and V (int8: .x/.y the codes, .z the scale's bits)
    const auto fetch = [&](int ti, bool v_too) {
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            int64_t cell = (int64_t) ti * WBN + warp + W8NW * u;
            uint4 w = make_uint4(0, 0, 0, 0);
            if (cell < cells) {
                const bool fa = kv_far(far_kv, cell);
                // (Lapilli, v0.13) with the KV pool (POOL) every cell through kv_head, a position's cells side by side; without it
                // the v0.12 reads, word for word
                if constexpr (POOL) {
                    if (I8) {
                        const KvInt8& c8 = fa ? far_kv.q8 : q8;
                        const int2 b = *reinterpret_cast<const int2*>(kv_head((const int8_t*) (v_too ? c8.v : c8.k), c8.cs, cell, n_kv, kvh, HD) + lane * 8);
                        w = make_uint4((unsigned) b.x, (unsigned) b.y, kv_head((const uint16_t*) (v_too ? c8.vs : c8.ks), c8.cs, cell, n_kv, kvh, HD / 64)[lane >> 3], 0);
                    } else {
                        const __half* src = v_too ? (fa ? (const __half*) far_kv.v : vc) : (fa ? (const __half*) far_kv.k : kc);
                        w = *reinterpret_cast<const uint4*>(kv_head(src, fa ? 0 : q8.cs, cell, n_kv, kvh, HD) + lane * 8);
                    }
                } else {
                    const int64_t row = cell * n_kv + kvh;
                    if (I8) {
                        const KvInt8& c8 = fa ? far_kv.q8 : q8;
                        const int2 b = *reinterpret_cast<const int2*>((v_too ? c8.v : c8.k) + row * HD + lane * 8);
                        w = make_uint4((unsigned) b.x, (unsigned) b.y, (v_too ? c8.vs : c8.ks)[row * (HD / 64) + (lane >> 3)], 0);
                    } else {
                        const __half* src = v_too ? (fa ? (const __half*) far_kv.v : vc) : (fa ? (const __half*) far_kv.k : kc);
                        w = *reinterpret_cast<const uint4*>(src + row * HD + lane * 8);
                    }
                }
            }
            if (v_too) fv[u] = w;
            else fk[u] = w;
        }
    };
    const auto commit = [&](const uint4 (&f)[LPT]) {
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            uint4 w = f[u];
            if (I8) {   // code x scale, rounded once
                const __half sch = __ushort_as_half((unsigned short) w.z);
                const __half2 sc2 = __halves2half2(sch, sch);
                __half2 h[4];
                i8x4_to_half(w.x, h[0], h[1]);
                i8x4_to_half(w.y, h[2], h[3]);
#pragma unroll
                for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], sc2);
                w = *reinterpret_cast<const uint4*>(h);
            }
            *reinterpret_cast<uint4*>(&sm.kv[warp + W8NW * u][lane * 8]) = w;
        }
    };
    if (ti0 < ti1) {
        fetch(ti0, false);
        fetch(ti0, true);
    }
    for (int ti = ti0; ti < ti1; ++ti) {
        const int64_t c0 = (int64_t) ti * WBN;
        const bool more = ti + 1 < ti1;
        __syncthreads();   // the previous tile's V is read (and the queries are written)
        commit(fk);
        __syncthreads();
        if (more) fetch(ti + 1, false);
        // S = Q K^T: the warp's 16 rows, cells 0..15 and 16..31
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs[2];
        wmma::fill_fragment(fs[0], 0.0f);
        wmma::fill_fragment(fs[1], 0.0f);
        if (mine) {
#pragma unroll
            for (int k = 0; k < HD; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::load_matrix_sync(fa, &sm.q[warp * 16][k], LDH);
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fb, &sm.kv[ct * 16][k], LDH);
                    wmma::mma_sync(fs[ct], fa, fb, fs[ct]);
                }
            }
        }
        __syncthreads();   // K is read
        commit(fv);
        if (mine) {
            // the mask, then the online softmax: element e of fragment ct is row r0 + (e & 2), cell
            // 16 ct + 8 ((lane >> 3) & 1) + 4 (e >> 2) + (lane & 2) + (e & 1)
            const bool all = ti < seen;
            float mx_a = -INFINITY, mx_b = -INFINITY;
            if (!all) {
#pragma unroll
                for (int ct = 0; ct < 2; ++ct)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int64_t cell = c0 + 16 * ct + 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2) + (e & 1);
                        const bool vis = cell <= pos0 + ((e & 2) ? pos_b : pos_a) && cell < cells;
                        fs[ct].x[e] = vis ? fs[ct].x[e] : -INFINITY;
                    }
            }
#pragma unroll
            for (int ct = 0; ct < 2; ++ct)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (e & 2) mx_b = fmaxf(mx_b, fs[ct].x[e]);
                    else mx_a = fmaxf(mx_a, fs[ct].x[e]);
                }
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
            mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 8));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
            mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 8));
            const float na = fmaxf(m_a, mx_a), nb = fmaxf(m_b, mx_b);
            const bool moved = __any_sync(0xffffffffu, na != m_a || nb != m_b);
            float ps_a = 0.0f, ps_b = 0.0f;
            __half (*pw)[WBN + 8] = sm.p[warp];
#pragma unroll
            for (int ct = 0; ct < 2; ++ct)
#pragma unroll
                for (int e = 0; e < 8; e += 2) {   // two cells of one row side by side
                    const float m = (e & 2) ? nb : na;
                    float p0 = exp2f(fs[ct].x[e] - m), p1 = exp2f(fs[ct].x[e + 1] - m);
                    if (!all) {
                        if (fs[ct].x[e] == -INFINITY) p0 = 0.0f;
                        if (fs[ct].x[e + 1] == -INFINITY) p1 = 0.0f;
                    }
                    if (e & 2) {
                        ps_b += p0;
                        ps_b += p1;
                    } else {
                        ps_a += p0;
                        ps_a += p1;
                    }
                    *reinterpret_cast<__half2*>(&pw[r0 + (e & 2)][16 * ct + 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2)]) = __floats2half2_rn(p0, p1);
                }
            ps_a += __shfl_xor_sync(0xffffffffu, ps_a, 2);
            ps_a += __shfl_xor_sync(0xffffffffu, ps_a, 8);
            ps_b += __shfl_xor_sync(0xffffffffu, ps_b, 2);
            ps_b += __shfl_xor_sync(0xffffffffu, ps_b, 8);
            float al_a = 1.0f, al_b = 1.0f;
            if (moved) {
                al_a = exp2f(m_a - na);
                al_b = exp2f(m_b - nb);
#pragma unroll
                for (int j = 0; j < NDF; ++j)
#pragma unroll
                    for (int e = 0; e < 8; ++e) fo[j].x[e] *= (e & 2) ? al_b : al_a;
            }
            m_a = na;
            m_b = nb;
            l_a = fmaf(l_a, al_a, ps_a);
            l_b = fmaf(l_b, al_b, ps_b);
        }
        __syncthreads();   // V is in (and the warp's P)
        if (more) fetch(ti + 1, true);
        if (mine) {
            // O = O alpha + P V
#pragma unroll
            for (int kk = 0; kk < WBN; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
                wmma::load_matrix_sync(fp, &sm.p[warp][0][kk], WBN + 8);
#pragma unroll
                for (int j = 0; j < NDF; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
                    wmma::load_matrix_sync(fb, &sm.kv[kk][16 * j], LDH);
                    wmma::mma_sync(fo[j], fp, fb, fo[j]);
                }
            }
        }
    }
    const float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
    const int head_a = kvh * G + ra % G, head_b = kvh * G + rb % G;
    float* o = out;
    if (SPLIT) {
        o += (int64_t) blockIdx.z * T * n_head * HD;
        if ((lane & 10) == 0) {   // the first of a row's four lanes
            float2* st = stats + (int64_t) blockIdx.z * T * n_head;
            if (live_a) st[pos_a * n_head + head_a] = make_float2(m_a, l_a);
            if (live_b) st[pos_b * n_head + head_b] = make_float2(m_b, l_b);
        }
    }
#pragma unroll
    for (int j = 0; j < NDF; ++j)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {   // element e: row r0 + (e & 2), dim 16 j + 8 ((lane >> 3) & 1) + 4 (e >> 2) + (lane & 2) + (e & 1)
            const int d = 16 * j + 8 * ((lane >> 3) & 1) + 4 * (e >> 2) + (lane & 2);
            if (e & 2) {
                if (live_b) *reinterpret_cast<float2*>(&o[(pos_b * n_head + head_b) * HD + d]) = make_float2(fo[j].x[e] * ib, fo[j].x[e + 1] * ib);
            } else {
                if (live_a) *reinterpret_cast<float2*>(&o[(pos_a * n_head + head_a) * HD + d]) = make_float2(fo[j].x[e] * ia, fo[j].x[e + 1] * ia);
            }
        }
}

// Block (row, query head), one thread per dim: the splits' rows weighted by their sums times 2^(maximum - the largest one).
__global__ void __launch_bounds__(HD) prompt_wmma8_merge_kernel(const float* __restrict__ part, const float2* __restrict__ stats, int n_head,
                                                               int64_t T, int splits, float* __restrict__ out) {
    const int64_t row = (int64_t) blockIdx.x * n_head + blockIdx.y;
    const int d = threadIdx.x;
    float mx = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float2 st = stats[(int64_t) s * T * n_head + row];
        if (st.y > 0.0f) mx = fmaxf(mx, st.x);
    }
    float num = 0.0f, den = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const int64_t i = (int64_t) s * T * n_head + row;
        const float2 st = stats[i];
        if (st.y > 0.0f) {
            const float w = st.y * exp2f(st.x - mx);
            num = fmaf(w, part[i * HD + d], num);
            den += w;
        }
    }
    out[row * HD + d] = den > 0.0f ? num / den : 0.0f;
}

}  // namespace
}  // namespace basalt::kernels
