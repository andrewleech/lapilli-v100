// src/kernels/cuda/gqa_decode_mma.cuh - the decode of gqa_attn.cu on the tensor cores: the shared-memory layouts, the
// kernel, its shared-memory opt-in and the segment and window launches.
#pragma once

#include "gqa_decode.cuh"
#include "gqa_mma.cuh"

#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- decode on the tensor cores
// Block (split b, KV head, NTL tiles of 16 query rows): the rows are the window's (row, head) pairs of the KV group,
// m = t G + h.  Its chunks b, b + gx, ... of CHUNK cells: K and V decoded to fp16 in shared memory once for every tile,
// S = Q K^T on mma m16n8k16 (fp16 in, fp32 accumulate), an online softmax per row over its cells, O = O alpha + P V (P in
// fp16) on mma; the rows' partials {max, sum, O} go to the merge.  A tile stops at its own rows' last chunk.  Every row's
// arithmetic is its own (mma columns and rows never meet, a row keeps its place in its tile), the chunks follow positions
// and the splits the capacity, so a row's bits are the same at any window width and any NTL.
template <int HD, int NTL>
struct DecodeDynSmem {
    __half qs[16 * NTL][HD];
    __half ks[CHUNK][HD];
    __half vs[CHUNK][HD];
    int64_t rlo[16 * NTL], rhi[16 * NTL];
};

template <int HD, int NTL>
constexpr size_t decode_mma_dyn_smem() {
    if constexpr (HD == 256 && NTL == 2) return sizeof(DecodeDynSmem<HD, NTL>);
    else return 0;
}

template <bool Swizzle>
__device__ __forceinline__ int decode_smem_col(int row, int col) {
    if constexpr (Swizzle) return col ^ ((row & 7) << 3);
    else return col;
}

template <int HD, int NTL, bool Dyn>
struct DecodeStaticSmem {
    __half qs[16 * NTL][HD + 8];
    __half ks[CHUNK][HD + 8];
    __half vs[CHUNK][HD + 8];
    float ss[NTL == 2 ? 1 : 16 * NTL][NTL == 2 ? 1 : CHUNK + 1];
    float rm[NTL == 2 ? 1 : 16 * NTL], rl[NTL == 2 ? 1 : 16 * NTL], ra[NTL == 2 ? 1 : 16 * NTL];
    int64_t rlo[16 * NTL], rhi[16 * NTL];
};
template <int HD, int NTL>
struct DecodeStaticSmem<HD, NTL, true> {};

template <int HD, bool I8, bool F4, int NTL, class SegView = DecSegs>
// Two tiles: warp w takes tile w / 2 and the dims (w % 2) HD / 2 .. of its P V; S, the softmax and P of the tile's rows
// stay in its registers (the tile's two warps compute them alike), each row's sum taken in the order of the one-tile
// path's warp sum over the cell index, so a chunk needs two block barriers and the bits are the one-tile path's.
// (launched through launch_pdl: q and the cache come from the kernels before, read after pdl_wait, so not __restrict__;
// three blocks an SM at head width 128, two blocks an SM at head width 256 with NTL=2 swizzled dynamic shared memory)
// F4 (with I8): the quantized cache is NVFP4 (KvInt8::fp4), each 8 values from 4 code bytes and their group's scale byte
__global__ void __launch_bounds__(128, HD == 128 ? 3 : (NTL == 2 ? 2 : 1))
    decode_mma_kernel(const float* q_all, int n_head, int n_kv, const SegView segs, int n_chunks, float scale, float* part_all) {
    constexpr bool kDyn = (HD == 256 && NTL == 2);
    constexpr int LD = kDyn ? HD : (HD + 8);   // kDyn uses XOR bank-swizzle so two blocks fit in 100 KiB shared memory
    constexpr int NT = HD / 32;                // P V: a warp's 8-dim tiles
    constexpr int R = 16 * NTL;                // the block's rows
    constexpr int PL = CHUNK + 8;              // a probability row (halves): 16-byte aligned rows, ldmatrix without bank conflicts
    __shared__ __align__(16) DecodeStaticSmem<HD, NTL, kDyn> st_smem;
    auto& sm = [&]() -> auto& {
        if constexpr (kDyn) {
            extern __shared__ __align__(16) unsigned char dyn_smem[];
            return *reinterpret_cast<DecodeDynSmem<HD, NTL>*>(dyn_smem);
        } else {
            return st_smem;
        }
    }();
    auto& qs = sm.qs;
    auto& ks = sm.ks;
    auto& vs = sm.vs;
    auto& rlo = sm.rlo;
    auto& rhi = sm.rhi;
    // the chunk's fp16 probabilities, rows of PL, written over its K tile once every warp's S = Q K^T is done (the next
    // chunk's K is staged after the chunk's last barrier)
    [[maybe_unused]] __half* const ps = &ks[0][0];
    static_assert(R * PL <= CHUNK * LD, "decode attention: the probabilities fit the K tile");
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int* tile0 = seg_tile0(segs);
    const int* rows0 = seg_row0(segs);
    const int sk = seg_of(tile0, seg_n(segs), (int) blockIdx.z), row0 = rows0[sk], T = rows0[sk + 1] - row0;
    const Range r = seg_range(segs, sk);
    const __half* kc = seg_kc(segs, sk);
    const __half* vc = seg_vc(segs, sk);
    const KvInt8 q8 = seg_q8(segs, sk);
    const KvFar fr = seg_far(segs, sk);
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G, m0 = ((int) blockIdx.z - tile0[sk]) * R;
    // the chunk's cells [from, to) of K and V as fp16 (int8: code x scale), zero past the last row's cells
    const auto load_kv = [&](int64_t c0, int64_t hi_max, int from, int to) {
        const int64_t cell0 = c0 % r.cap;
        for (int idx = tid; idx < CHUNK * HD / 8; idx += 128) {
            const int cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (cell < from || cell >= to) continue;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                if (q8.k8v5) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const auto* kb = kv_head(reinterpret_cast<const block_q8_0_kv*>(c8.k), c8.cs, ce, n_kv, kvh,
                                             (int64_t) (kv8_key_bytes(HD) / sizeof(block_q8_0_kv))) + d8 / 32;
                    const auto* vb = kv_head(reinterpret_cast<const block_q5_1_kv*>(c8.v), c8.cs, ce, n_kv, kvh,
                                             (int64_t) (kv8_value_bytes(HD) / sizeof(block_q5_1_kv))) + d8 / 32;
                    const int at = d8 % K8V5_BLOCK;
                    __half kh[8], vh[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        kh[e] = __float2half_rn(kv8_q8_value(*kb, at + e));
                        vh[e] = __float2half_rn(kv8_q5_value(*vb, at + e));
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else if constexpr (F4) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const uint8_t* kb = kv_head(reinterpret_cast<const uint8_t*>(c8.k), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2;
                    const uint8_t* vb = kv_head(reinterpret_cast<const uint8_t*>(c8.v), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2;
                    kw = kv4_decode8(*reinterpret_cast<const uint32_t*>(kb),
                                     kv_head(reinterpret_cast<const uint8_t*>(c8.ks), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16]);
                    vw = kv4_decode8(*reinterpret_cast<const uint32_t*>(vb),
                                     kv_head(reinterpret_cast<const uint8_t*>(c8.vs), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16]);
                } else if constexpr (I8) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    const float sk = __half2float(__ushort_as_half(kv_head((const uint16_t*) c8.ks, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64]));
                    const float sv = __half2float(__ushort_as_half(kv_head((const uint16_t*) c8.vs, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<int2*>(kb) = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.k, c8.cs, ce, n_kv, kvh, HD) + d8);
                    *reinterpret_cast<int2*>(vb) = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.v, c8.cs, ce, n_kv, kvh, HD) + d8);
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.k : kc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                    vw = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.v : vc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][decode_smem_col<kDyn>(cell, d8)]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][decode_smem_col<kDyn>(cell, d8)]) = vw;
        }
    };
    // the next chunk's cells are fetched into registers while this one is computed (the same values, the same order of
    // arithmetic: only when the loads are issued changes); an int8 cache's codes take the first two words
    constexpr int NI = CHUNK * HD / 8 / 128;
    using Word = std::conditional_t<I8, uint2, uint4>;
    Word pk[NI], pv[NI];
    uint16_t psk[NI], psv[NI];
    unsigned pmask = 0;
    const auto fetch = [&](int64_t c0, int64_t hi_max, int to = CHUNK) {   // the cells [0, to) of the chunk
        const int64_t cell0 = c0 % r.cap;
        pmask = 0;
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (cell < to && c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                if constexpr (F4) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    psk[j] = kv_head(reinterpret_cast<const uint8_t*>(c8.ks), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16];
                    psv[j] = kv_head(reinterpret_cast<const uint8_t*>(c8.vs), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16];
                    pk[j].x = *reinterpret_cast<const uint32_t*>(kv_head(reinterpret_cast<const uint8_t*>(c8.k), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2);
                    pv[j].x = *reinterpret_cast<const uint32_t*>(kv_head(reinterpret_cast<const uint8_t*>(c8.v), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2);
                } else if constexpr (I8) {
                    const KvInt8& c8 = far_kv ? fr.q8 : q8;
                    psk[j] = kv_head((const uint16_t*) c8.ks, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64];
                    psv[j] = kv_head((const uint16_t*) c8.vs, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64];
                    pk[j] = *reinterpret_cast<const uint2*>(kv_head((const int8_t*) c8.k, c8.cs, ce, n_kv, kvh, HD) + d8);
                    pv[j] = *reinterpret_cast<const uint2*>(kv_head((const int8_t*) c8.v, c8.cs, ce, n_kv, kvh, HD) + d8);
                } else {
                    pk[j] = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.k : kc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                    pv[j] = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.v : vc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                }
                pmask |= 1u << j;
            }
        }
    };
    const auto commit = [&]() {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int idx = tid + j * 128, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
            if ((pmask >> j) & 1u) {
                if constexpr (F4) {
                    kw = kv4_decode8(pk[j].x, psk[j]);
                    vw = kv4_decode8(pv[j].x, psv[j]);
                } else if constexpr (I8) {
                    const float sk = __half2float(__ushort_as_half(psk[j]));
                    const float sv = __half2float(__ushort_as_half(psv[j]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<uint2*>(kb) = pk[j];
                    *reinterpret_cast<uint2*>(vb) = pv[j];
                    __half2 kh[4], vh[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        kh[e] = __floats2half2_rn((float) kb[2 * e] * sk, (float) kb[2 * e + 1] * sk);
                        vh[e] = __floats2half2_rn((float) vb[2 * e] * sv, (float) vb[2 * e + 1] * sv);
                    }
                    kw = *reinterpret_cast<uint4*>(kh);
                    vw = *reinterpret_cast<uint4*>(vh);
                } else {
                    kw = pk[j];
                    vw = pv[j];
                }
            }
            *reinterpret_cast<uint4*>(&ks[cell][decode_smem_col<kDyn>(cell, d8)]) = kw;
            *reinterpret_cast<uint4*>(&vs[cell][decode_smem_col<kDyn>(cell, d8)]) = vw;
        }
    };
    bool staged = false;
    // before the wait: the rows' ranges (positions come from the host) and, of the block's first chunk, the cells below
    // the window's first position, which earlier windows wrote; the window's own cells and the queries come after it
    if (tid < R) {
        const int m = m0 + tid;
        rlo[tid] = m < M ? row_lo(r, m / G) : 0;
        rhi[tid] = m < M ? row_hi(r, m / G) : 0;
        if constexpr (NTL != 2) {
            st_smem.rm[tid] = kNeg;
            st_smem.rl[tid] = 0.0f;
        }
    }
    __syncthreads();
    int64_t hi_max = 0, tile_hi[NTL];   // past every row's cells, past each tile's
#pragma unroll
    for (int j = 0; j < NTL; ++j) {
        tile_hi[j] = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) tile_hi[j] = max(tile_hi[j], rhi[16 * j + i]);
        hi_max = max(hi_max, tile_hi[j]);
    }
    const int64_t own = row_pos0(r);   // cells from the window's first position on are this window's (written just before)
    const int64_t base = row_base_from(r, own);
    const int64_t first_c0 = (base + blockIdx.x) * CHUNK;
    if (first_c0 >= hi_max) return;   // a split past every row's cells: the merge reads none of its rows
    const int pre = (int) max((int64_t) 0, min((int64_t) CHUNK, own - first_c0));
    // An fp16 cache in device memory stages the first chunk and the queries with every load of a thread in flight at
    // once. The int8 and nvfp4 instances and a cache split into host memory keep the one-at-a-time staging: their chunk
    // loop is bound by how its reads are issued, and the code around it changes how the compiler schedules them.
    const bool burst = !I8 && !F4 && fr.at == INT64_MAX;
    if ((int) blockIdx.x < n_chunks && first_c0 < hi_max && pre > 0) {
        if (q8.k8v5 || !burst) {
            load_kv(first_c0, hi_max, 0, pre);
        } else {   // every load in flight at once; the cells from `pre` on are staged again after the wait
            fetch(first_c0, hi_max, pre);
            commit();
        }
    }
    pdl_wait();
    // the float4 query loads need a 16-byte aligned base (the rows' offsets are whole multiples of 4 floats)
    // Two tiles of INT8-cache queries benefit from wide loads too. The
    // cache itself keeps the original one-at-a-time staging above.
    const bool vector_q = burst || (kDyn && I8 && !F4);
    if (!vector_q || reinterpret_cast<uintptr_t>(q) % 16 != 0) {
        for (int idx = tid; idx < R * HD; idx += 128) {
            const int i = idx / HD, d = idx - i * HD, m = m0 + i;
            const float v = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
            qs[i][decode_smem_col<kDyn>(i, d)] = __float2half_rn(v);
        }
    } else {   // the queries: every load of a thread issued before its first store
        constexpr int NQ4 = R * HD / 4 / 128;
        static_assert(NQ4 * 128 * 4 == R * HD, "decode attention: the query tile in float4 per thread");
        float4 qv[NQ4];
#pragma unroll
        for (int j = 0; j < NQ4; ++j) {
            const int idx = tid + j * 128, i = idx / (HD / 4), d = (idx - i * (HD / 4)) * 4, m = m0 + i;
            qv[j] = m < M ? *reinterpret_cast<const float4*>(q + ((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int j = 0; j < NQ4; ++j) {
            const int idx = tid + j * 128, i = idx / (HD / 4), d = (idx - i * (HD / 4)) * 4, m = m0 + i;
            const float4 v = m < M ? make_float4(qv[j].x * scale, qv[j].y * scale, qv[j].z * scale, qv[j].w * scale)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const __half2 lo = __halves2half2(__float2half_rn(v.x), __float2half_rn(v.y));
            const __half2 hi = __halves2half2(__float2half_rn(v.z), __float2half_rn(v.w));
            uint2 u;
            u.x = *reinterpret_cast<const unsigned*>(&lo);
            u.y = *reinterpret_cast<const unsigned*>(&hi);
            *reinterpret_cast<uint2*>(&qs[i][decode_smem_col<kDyn>(i, d)]) = u;   // the swizzle moves whole groups of 8
        }
    }
    [[maybe_unused]] float acc[NTL == 2 ? 1 : NTL][NTL == 2 ? 1 : NT][4];
    if constexpr (NTL != 2) {
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int n = 0; n < NT; ++n) acc[j][n][0] = acc[j][n][1] = acc[j][n][2] = acc[j][n][3] = 0.0f;
    }
    [[maybe_unused]] float acc2[NTL == 2 ? HD / 16 : 1][4], rmr[2] = {kNeg, kNeg}, rlr[2] = {0.0f, 0.0f};   // two tiles: a warp's rows g, g + 8 of its tile
    if constexpr (NTL == 2) {
#pragma unroll
        for (int n = 0; n < HD / 16; ++n) acc2[n][0] = acc2[n][1] = acc2[n][2] = acc2[n][3] = 0.0f;
    }
    for (int chunk = blockIdx.x; chunk < n_chunks; chunk += gx) {
        const int64_t c0 = (base + chunk) * CHUNK;
        if (c0 >= hi_max) break;   // past every row's cells
        if (staged) commit();
        else load_kv(c0, hi_max, chunk == (int) blockIdx.x ? pre : 0, CHUNK);   // the first chunk's earlier cells are in
        staged = false;
        __syncthreads();
        if (!q8.k8v5 && chunk + gx < n_chunks) {   // the chunk after this one, in flight while this one is computed
            const int64_t c02 = (base + chunk + gx) * CHUNK;
            if (c02 < hi_max) {
                fetch(c02, hi_max);
                staged = true;
            }
        }
        if constexpr (NTL == 2) {
            const int j = warp >> 1, dh = warp & 1;
            if (c0 < tile_hi[j]) {
                // S of the tile's 16 rows and the chunk's 32 cells: s[nc] the cells nc 8 .. nc 8 + 7
                float s[CHUNK / 8][4];
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc) s[nc][0] = s[nc][1] = s[nc][2] = s[nc][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < HD; k += 16) {
                    unsigned a0, a1, a2, a3;
                    const int rq = 16 * j + (lane & 15);
                    ldsm_x4(a0, a1, a2, a3, &qs[rq][decode_smem_col<kDyn>(rq, k + (lane >> 4) * 8)]);
#pragma unroll
                    for (int nc = 0; nc < CHUNK / 8; ++nc) {
                        unsigned b0, b1;
                        const int rk = nc * 8 + (lane & 7);
                        ldsm_x2(b0, b1, &ks[rk][decode_smem_col<kDyn>(rk, k + ((lane >> 3) & 1) * 8)]);
                        mma16816(s[nc], a0, a1, a2, a3, b0, b1);
                    }
                }
                // rows ia (s[..][0..1]) and ib (s[..][2..3]), cell nc 8 + 2 c + e; a row's cells are its quad's
                const int ia = 16 * j + g, ib = ia + 8;
                float mxa = kNeg, mxb = kNeg;
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int64_t pos = c0 + nc * 8 + 2 * c + e;
                        s[nc][e] = row_vis(r, (m0 + ia) / G, pos, rlo[ia], rhi[ia], own) ? s[nc][e] : -INFINITY;
                        s[nc][2 + e] = row_vis(r, (m0 + ib) / G, pos, rlo[ib], rhi[ib], own) ? s[nc][2 + e] : -INFINITY;
                        mxa = fmaxf(mxa, s[nc][e]);
                        mxb = fmaxf(mxb, s[nc][2 + e]);
                    }
#pragma unroll
                for (int o = 1; o <= 2; o <<= 1) {
                    mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, o));
                    mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, o));
                }
                const float mna = fmaxf(rmr[0], mxa), mnb = fmaxf(rmr[1], mxb);
#pragma unroll
                for (int nc = 0; nc < CHUNK / 8; ++nc)
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4)
                        s[nc][q4] = s[nc][q4] == -INFINITY ? 0.0f : exp2f(s[nc][q4] - (q4 < 2 ? mna : mnb));
                // each row's sum over the cell index's bits 4, 3 (the n blocks), 2, 1 (the quad), 0 (the pair)
                float l[2];
#pragma unroll
                for (int hr = 0; hr < 2; ++hr) {
                    float w[2];
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float u0 = s[0][2 * hr + e] + s[2][2 * hr + e], u1 = s[1][2 * hr + e] + s[3][2 * hr + e];
                        w[e] = u0 + u1;
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 2);
                        w[e] += __shfl_xor_sync(0xffffffffu, w[e], 1);
                    }
                    l[hr] = w[0] + w[1];
                }
                const float ala = exp2f(rmr[0] - mna), alb = exp2f(rmr[1] - mnb);
                rlr[0] = fmaf(rlr[0], ala, l[0]);
                rlr[1] = fmaf(rlr[1], alb, l[1]);
                rmr[0] = mna;
                rmr[1] = mnb;
#pragma unroll
                for (int n = 0; n < HD / 16; ++n) {
                    acc2[n][0] *= ala;
                    acc2[n][1] *= ala;
                    acc2[n][2] *= alb;
                    acc2[n][3] *= alb;
                }
                // O = O alpha + P V: P as the A fragments (k step kk the cells 16 kk ..), the warp's half of the dims
                const auto h2 = [](float lo, float hi) {
                    const __half2 h = __floats2half2_rn(lo, hi);
                    return *reinterpret_cast<const unsigned*>(&h);
                };
#pragma unroll
                for (int kk = 0; kk < CHUNK / 16; ++kk) {
                    const unsigned a0 = h2(s[2 * kk][0], s[2 * kk][1]), a1 = h2(s[2 * kk][2], s[2 * kk][3]);
                    const unsigned a2 = h2(s[2 * kk + 1][0], s[2 * kk + 1][1]), a3 = h2(s[2 * kk + 1][2], s[2 * kk + 1][3]);
                    const int rv = kk * 16 + (lane & 15);
#pragma unroll
                    for (int n = 0; n < HD / 16; ++n) {
                        unsigned b0, b1;
                        ldsm_x2_t(b0, b1, &vs[rv][decode_smem_col<kDyn>(rv, dh * (HD / 2) + n * 8)]);
                        mma16816(acc2[n], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
        } else {
            // S = Q K^T: warp w the cells 8w .. 8w + 7 of each tile
#pragma unroll
            for (int job = warp; job < NTL * (CHUNK / 8); job += 4) {
                const int j = job / (CHUNK / 8), nc = job - j * (CHUNK / 8);
                if (c0 >= tile_hi[j]) continue;
                float s4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int k = 0; k < HD; k += 16) {
                    unsigned a0, a1, a2, a3, b0, b1;
                    ldsm_x4(a0, a1, a2, a3, &qs[16 * j + (lane & 15)][k + (lane >> 4) * 8]);
                    ldsm_x2(b0, b1, &ks[nc * 8 + (lane & 7)][k + ((lane >> 3) & 1) * 8]);
                    mma16816(s4, a0, a1, a2, a3, b0, b1);
                }
                st_smem.ss[16 * j + g][nc * 8 + 2 * c] = s4[0];
                st_smem.ss[16 * j + g][nc * 8 + 2 * c + 1] = s4[1];
                st_smem.ss[16 * j + g + 8][nc * 8 + 2 * c] = s4[2];
                st_smem.ss[16 * j + g + 8][nc * 8 + 2 * c + 1] = s4[3];
            }
            __syncthreads();
            // each row: the chunk's max over its cells, p = exp2(s - max') there (0 elsewhere), the running {max, sum}
            for (int i = warp; i < R; i += 4) {
                if (c0 >= tile_hi[i / 16]) continue;
                float pv[CHUNK / 32], mx = kNeg;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const int cc = lane + 32 * u;
                    const int64_t pos = c0 + cc;
                    pv[u] = row_vis(r, (m0 + i) / G, pos, rlo[i], rhi[i], own) ? st_smem.ss[i][cc] : -INFINITY;
                    mx = fmaxf(mx, pv[u]);
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float mold = st_smem.rm[i], mnew = fmaxf(mold, mx);
                __syncwarp();   // every lane has read rm[i] before lane 0 writes it
                float l = 0.0f;
#pragma unroll
                for (int u = 0; u < CHUNK / 32; ++u) {
                    const float p = pv[u] == -INFINITY ? 0.0f : exp2f(pv[u] - mnew);
                    ps[i * PL + lane + 32 * u] = __float2half_rn(p);
                    l += p;
                }
                l = warp_sum(l);
                if (lane == 0) {
                    const float alpha = exp2f(mold - mnew);
                    st_smem.ra[i] = alpha;
                    st_smem.rl[i] = fmaf(st_smem.rl[i], alpha, l);
                    st_smem.rm[i] = mnew;
                }
            }
            __syncthreads();
            // O = O alpha + P V: warp w the dims w HD / 4 .. of each tile, a V fragment loaded once for every tile
            {
                bool on[NTL];
#pragma unroll
                for (int j = 0; j < NTL; ++j) {
                    on[j] = c0 < tile_hi[j];
                    if (!on[j]) continue;
                    const float ag = st_smem.ra[16 * j + g], ag8 = st_smem.ra[16 * j + g + 8];
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        acc[j][n][0] *= ag;
                        acc[j][n][1] *= ag;
                        acc[j][n][2] *= ag8;
                        acc[j][n][3] *= ag8;
                    }
                }
#pragma unroll
                for (int kk = 0; kk < CHUNK; kk += 16) {
                    unsigned a[NTL][4];
#pragma unroll
                    for (int j = 0; j < NTL; ++j)
                        if (on[j])
                            ldsm_x4(a[j][0], a[j][1], a[j][2], a[j][3], &ps[(16 * j + (lane & 15)) * PL + kk + (lane >> 4) * 8]);
#pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        unsigned b0, b1;
                        ldsm_x2_t(b0, b1, &vs[kk + (lane & 15)][warp * (HD / 4) + n * 8]);
#pragma unroll
                        for (int j = 0; j < NTL; ++j)
                            if (on[j]) mma16816(acc[j][n], a[j][0], a[j][1], a[j][2], a[j][3], b0, b1);
                    }
                }
            }
        }
        __syncthreads();   // the shared tiles are free for the next chunk
    }
    if constexpr (NTL == 2) {
        const int j = warp >> 1, dh = warp & 1;
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int m = m0 + 16 * j + g + 8 * hr;
            if (m >= M) continue;
            float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
            if (dh == 0 && c == 0) {
                out[0] = rmr[hr];
                out[1] = rlr[hr];
            }
#pragma unroll
            for (int n = 0; n < HD / 16; ++n) {
                const int d = dh * (HD / 2) + n * 8 + 2 * c;
                out[2 + d] = acc2[n][2 * hr];
                out[3 + d] = acc2[n][2 * hr + 1];
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < NTL; ++j)
#pragma unroll
            for (int hr = 0; hr < 2; ++hr) {
                const int i = 16 * j + g + 8 * hr, m = m0 + i;
                if (m >= M) continue;
                float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
                if (warp == 0 && c == 0) {
                    out[0] = st_smem.rm[i];
                    out[1] = st_smem.rl[i];
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int d = warp * (HD / 4) + n * 8 + 2 * c;
                    out[2 + d] = acc[j][n][2 * hr];
                    out[3 + d] = acc[j][n][2 * hr + 1];
                }
            }
    }
}

template <int HD, bool I8, bool F4, class SegView = DecSegs>
bool ensure_decode_dyn_smem(size_t smem) {
    if (smem == 0) return true;
    static std::atomic<int> state[64];   // 0 = unknown, 1 = ok, -1 = unsupported (per specialization and device)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int s = state[dev].load(std::memory_order_acquire);
    if (s != 0) return s > 0;
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if ((size_t) optin < smem) {
        state[dev].store(-1, std::memory_order_release);
        return false;
    }
    const cudaError_t err = cudaFuncSetAttribute(decode_mma_kernel<HD, I8, F4, 2, SegView>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (err == cudaSuccess) {
        state[dev].store(1, std::memory_order_release);
        return true;
    }
    (void) cudaGetLastError();
    if (err != cudaErrorStreamCaptureUnsupported && err != cudaErrorStreamCaptureInvalidated)
        state[dev].store(-1, std::memory_order_release);
    return false;
}

// segs.n and segs.row0 set: the blocks' tiles from the rows, then both kernels over every segment.  A block takes two
// tiles of a segment (K and V staged once for 32 rows) when its split holds at least 4 chunks: below that the second
// tile's latency costs more than the reads it saves.  At head width 256, NTL=2 uses XOR-swizzled dynamic shared memory
// so two blocks fit per SM and wider decode windows share one KV pass.
// ---------------------------------------------------------------- decode on Volta's own tensor cores (Lapilli, V100)
// decode_mma_kernel's mma m16n8k16 and ldmatrix are Ampere's: on a V100 volta_compat.cuh emulates them with shuffles and
// scalar FMAs (gqa_attn_parity: 16 rows x 12K cells in 1.47 ms, ~104 GB/s of K/V).  This kernel computes the same partials
// {max, sum, O} per (row, split) on WMMA 16x16x16 (HMMA: fp16 in, fp32 accumulate), in two passes over the block's chunks:
// the rows' max over their cells first, then p = 2^(s - max) (fp16 for P V, fp32 for the sum) and O = P V accumulated in
// fragments that need no rescaling (WMMA does not expose their layout).  Same grid, chunks, splits and partials: the merge is
// decode_merge_kernel's.  Another rounding than decode_mma_kernel (the tensor cores' sums, S in two halves of the head, one
// max instead of a running one); every row still its own, so a row's bits do not depend on the window's width.
template <int HD, bool POOL>
__global__ void __launch_bounds__(128) decode_wmma_kernel(const float* q_all, int n_head, int n_kv, const DecSegs segs,
                                                          int n_chunks, float scale, float* part_all) {
    using namespace nvcuda;
    constexpr int LD = HD + 8;          // halves (a multiple of 8)
    constexpr int SLD = CHUNK + 4;      // floats (a multiple of 4)
    constexpr int PLD = CHUNK + 8;      // halves
    constexpr int OLD = HD + 4;         // floats: the output tile, over the K/V tiles once the chunks are done
    constexpr int NTW = HD / 16 / 4;    // a warp's 16-dim output tiles
    static_assert(CHUNK == 32 && HD % 64 == 0, "two 16-cell tiles a chunk, the head in 4 warps' tiles");
    __shared__ __align__(32) __half qs[16][LD];
    __shared__ __align__(32) __half kvs[2 * CHUNK][LD];   // K cells 0..31, V cells 32..63; then the output tile
    __shared__ __align__(32) float ss[2][16][SLD];       // S of the head's two halves
    __shared__ __align__(32) __half ps[16][PLD];
    __shared__ float rm[16], rl[16];
    __shared__ int64_t rlo[16], rhi[16];
    static_assert(16 * OLD * 4 <= 2 * CHUNK * LD * 2, "the output tile fits over K and V");
    float (*os)[OLD] = reinterpret_cast<float (*)[OLD]>(&kvs[0][0]);
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int sk = seg_of(segs.tile0, segs.n, (int) blockIdx.z), row0 = segs.row0[sk], T = segs.row0[sk + 1] - row0;
    Range r = segs.r[sk];
    r.base = (int) row_base_from(r, row_pos0(r));   // (a captured sliding window: from its position on the device)
    const __half* kc = segs.kc[sk];
    const __half* vc = segs.vc[sk];
    const KvInt8 q8 = segs.q8[sk];
    const KvFar fr = segs.far_kv[sk];
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G, m0 = ((int) blockIdx.z - segs.tile0[sk]) * 16;
    // A chunk's cells of K (and V), fetched into registers (every load of the chunk in flight at once: one at a time, each
    // waiting for its store, they made the kernel latency-bound), then decoded to fp16 into the tiles (int8: code x scale,
    // as decode_mma_kernel); zero past the last row's cells.  The next chunk is fetched while this one is multiplied.
    constexpr int LPT = CHUNK * HD / 8 / 128;   // 8-value pieces a thread: 8 (HD 256), 4 (HD 128)
    struct Fetch {
        uint4 k[LPT], v[LPT];   // fp16 cells; int8: k[].x/.y the codes, .z the scale's bits
    };
    const bool i8 = q8.k != nullptr;
    const auto fetch = [&](int64_t c0, int64_t hi_max, bool with_v, Fetch& f) {
        const int64_t cell0 = c0 % r.cap;
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            const int idx = tid + 128 * u, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            f.k[u] = f.v[u] = make_uint4(0, 0, 0, 0);
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                // (Lapilli, v0.13) with the KV pool (POOL) every cell through kv_head, a position's cells side by side; without it
                // the v0.12 reads, word for word
                if constexpr (POOL) {
                    if (i8) {
                        const KvInt8& c8 = far_kv ? fr.q8 : q8;
                        const int2 kb = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.k, c8.cs, ce, n_kv, kvh, HD) + d8);
                        f.k[u] = make_uint4((unsigned) kb.x, (unsigned) kb.y, kv_head((const uint16_t*) c8.ks, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64], 0);
                        if (with_v) {
                            const int2 vb = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.v, c8.cs, ce, n_kv, kvh, HD) + d8);
                            f.v[u] = make_uint4((unsigned) vb.x, (unsigned) vb.y, kv_head((const uint16_t*) c8.vs, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64], 0);
                        }
                    } else {
                        f.k[u] = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.k : kc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                        if (with_v) f.v[u] = *reinterpret_cast<const uint4*>(kv_head(far_kv ? (const __half*) fr.v : vc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                    }
                } else {
                    const int64_t row = ce * n_kv + kvh;
                    if (i8) {
                        const KvInt8& c8 = far_kv ? fr.q8 : q8;
                        const int2 kb = *reinterpret_cast<const int2*>(c8.k + row * HD + d8);
                        f.k[u] = make_uint4((unsigned) kb.x, (unsigned) kb.y, c8.ks[row * (HD / 64) + d8 / 64], 0);
                        if (with_v) {
                            const int2 vb = *reinterpret_cast<const int2*>(c8.v + row * HD + d8);
                            f.v[u] = make_uint4((unsigned) vb.x, (unsigned) vb.y, c8.vs[row * (HD / 64) + d8 / 64], 0);
                        }
                    } else {
                        f.k[u] = *reinterpret_cast<const uint4*>((far_kv ? (const __half*) fr.k : kc) + row * HD + d8);
                        if (with_v) f.v[u] = *reinterpret_cast<const uint4*>((far_kv ? (const __half*) fr.v : vc) + row * HD + d8);
                    }
                }
            }
        }
    };
    // 8 int8 codes x their fp16 scale, as decode_mma_kernel rounds them: the code exact in fp16 (dense_decode.cuh's
    // i8x4_to_half, no I2F: a quarter of the rate on a V100), then one fp16 product, the exact product rounded once as
    // the fp32 product (exact: 8 x 11 bits) rounded to fp16 was (measured: the same values)
    const auto dec8 = [](const uint4& w) {
        const __half sch = __ushort_as_half((unsigned short) w.z);
        const __half2 sc2 = __halves2half2(sch, sch);
        __half2 h[4];
        i8x4_to_half(w.x, h[0], h[1]);
        i8x4_to_half(w.y, h[2], h[3]);
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], sc2);
        return *reinterpret_cast<uint4*>(h);
    };
    const auto commit = [&](const Fetch& f, bool with_v) {
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            const int idx = tid + 128 * u, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            *reinterpret_cast<uint4*>(&kvs[cell][d8]) = i8 ? dec8(f.k[u]) : f.k[u];
            if (with_v) *reinterpret_cast<uint4*>(&kvs[CHUNK + cell][d8]) = i8 ? dec8(f.v[u]) : f.v[u];
        }
    };
    // S = Q K^T of the chunk into ss: warp w the 16 cells 16 (w & 1) .. over the head's half w >> 1
    const auto scores = [&]() {
        const int tile = warp & 1, half = warp >> 1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.0f);
#pragma unroll
        for (int k = half * (HD / 2); k < (half + 1) * (HD / 2); k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &qs[0][k], LD);
            wmma::load_matrix_sync(fb, &kvs[tile * 16][k], LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&ss[half][0][tile * 16], fs, SLD, wmma::mem_row_major);
    };
    if (tid < 16) {
        const int m = m0 + tid;
        rlo[tid] = m < M ? row_lo(r, m / G) : 0;
        rhi[tid] = m < M ? row_hi(r, m / G) : 0;
        rm[tid] = kNeg;
        rl[tid] = 0.0f;
    }
    pdl_wait();
    for (int idx = tid; idx < 16 * HD; idx += 128) {
        const int i = idx / HD, d = idx - i * HD, m = m0 + i;
        const float v = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
        qs[i][d] = __float2half_rn(v);
    }
    __syncthreads();
    int64_t hi_max = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) hi_max = max(hi_max, rhi[i]);
    // the block's chunks: b, b + gx, ... below hi_max
    const auto chunk_c0 = [&](int chunk) { return (int64_t) (r.base + chunk) * CHUNK; };
    const auto live = [&](int chunk) { return chunk < n_chunks && chunk_c0(chunk) < hi_max; };
    Fetch f;
    // pass 1: every row's max over its cells of the block's chunks
    if (live(blockIdx.x)) fetch(chunk_c0(blockIdx.x), hi_max, false, f);
    for (int chunk = blockIdx.x; live(chunk); chunk += gx) {
        const int64_t c0 = chunk_c0(chunk);
        commit(f, false);
        __syncthreads();
        if (live(chunk + gx)) fetch(chunk_c0(chunk + gx), hi_max, false, f);   // in flight while this chunk is multiplied
        scores();
        __syncthreads();
        for (int i = warp; i < 16; i += 4) {
            const int64_t pos = c0 + lane;
            const float sc = ss[0][i][lane] + ss[1][i][lane];
            float mx = pos >= rlo[i] && pos < rhi[i] ? sc : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (lane == 0) rm[i] = fmaxf(rm[i], mx);
        }
        __syncthreads();
    }
    // pass 2: p = 2^(s - max) and O = P V
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) wmma::fill_fragment(fo[j], 0.0f);
    if (live(blockIdx.x)) fetch(chunk_c0(blockIdx.x), hi_max, true, f);
    for (int chunk = blockIdx.x; live(chunk); chunk += gx) {
        const int64_t c0 = chunk_c0(chunk);
        commit(f, true);
        __syncthreads();
        if (live(chunk + gx)) fetch(chunk_c0(chunk + gx), hi_max, true, f);
        scores();
        __syncthreads();
        for (int i = warp; i < 16; i += 4) {
            const int64_t pos = c0 + lane;
            const float sc = ss[0][i][lane] + ss[1][i][lane];
            const float pr = pos >= rlo[i] && pos < rhi[i] ? exp2f(sc - rm[i]) : 0.0f;
            ps[i][lane] = __float2half_rn(pr);
            const float l = warp_sum(pr);
            if (lane == 0) rl[i] += l;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < CHUNK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::load_matrix_sync(fp, &ps[0][kk], PLD);
#pragma unroll
            for (int j = 0; j < NTW; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::load_matrix_sync(fv, &kvs[CHUNK + kk][(warp * NTW + j) * 16], LD);
                wmma::mma_sync(fo[j], fp, fv, fo[j]);
            }
        }
        __syncthreads();   // the tiles are free for the next chunk
    }
#pragma unroll
    for (int j = 0; j < NTW; ++j) wmma::store_matrix_sync(&os[0][(warp * NTW + j) * 16], fo[j], OLD, wmma::mem_row_major);
    __syncthreads();
    for (int idx = tid; idx < 16 * HD; idx += 128) {
        const int i = idx / HD, d = idx - i * HD, m = m0 + i;
        if (m >= M) continue;
        float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
        if (d == 0) {
            out[0] = rm[i];
            out[1] = rl[i];
        }
        out[2 + d] = os[i][d];
    }
}

// ---------------------------------------------------------------- the same arithmetic, laid out for the card
// decode_wmma2_kernel: decode_wmma_kernel row for row (the same loads, the same fp16 values, the same mma sequences, the
// same reductions in the same order: the same bits, gqa_attn_parity compares the two), with the work laid out otherwise:
// a chunk's K and V share one tile of shared memory (V staged after the scores: 3 blocks a SM instead of 2), the next
// chunk's K in flight from the moment this one's is staged; and NTB tiles of 16 rows a block (4 warps each), which share
// every chunk: a window of T rows has T G rows a KV head (16 rows, G = 6: 6 tiles), each chunk was read once a tile.
template <int HD, int NTB, bool POOL>
__global__ void __launch_bounds__(128 * NTB) decode_wmma2_kernel(const float* q_all, int n_head, int n_kv, const DecSegs segs,
                                                                int n_chunks, float scale, float* part_all) {
    using namespace nvcuda;
    constexpr int LD = HD + 8, SLD = CHUNK + 4, PLD = CHUNK + 8, OLD = HD + 4, NTW = HD / 16 / 4, NTH = 128 * NTB;
    static_assert(CHUNK == 32 && HD % 64 == 0, "two 16-cell tiles a chunk, the head in 4 warps' tiles");
    __shared__ __align__(32) __half qs[NTB][16][LD];
    __shared__ __align__(32) __half kv[CHUNK][LD];   // the chunk's K, then (pass 2) its V; a tile's output at the end
    __shared__ __align__(32) float ss[NTB][2][16][SLD];
    __shared__ __align__(32) __half ps[NTB][16][PLD];
    __shared__ float rm[NTB][16], rl[NTB][16];
    __shared__ int64_t rlo[NTB][16], rhi[NTB][16];
    static_assert(16 * OLD * 4 <= CHUNK * LD * 2, "a tile's output fits over the K/V tile");
    float (*os)[OLD] = reinterpret_cast<float (*)[OLD]>(&kv[0][0]);
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, w4 = warp & 3;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int sk = seg_of(segs.grp0, segs.n, (int) blockIdx.z), row0 = segs.row0[sk], T = segs.row0[sk + 1] - row0;
    const int tiles = segs.tile0[sk + 1] - segs.tile0[sk], tile1 = ((int) blockIdx.z - segs.grp0[sk]) * NTB;
    const bool mine = tile1 + wg < tiles;   // this warp group has a tile
    Range r = segs.r[sk];
    r.base = (int) row_base_from(r, row_pos0(r));   // (a captured sliding window: from its position on the device)
    const __half* kc = segs.kc[sk];
    const __half* vc = segs.vc[sk];
    const KvInt8 q8 = segs.q8[sk];
    const KvFar fr = segs.far_kv[sk];
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G;
    constexpr int LPT = CHUNK * HD / 8 / NTH;   // 8-value pieces a thread
    const bool i8 = q8.k != nullptr;
    uint4 fk[LPT], fv[LPT];                     // the next chunk's K and V (int8: .x/.y the codes, .z the scale's bits)
    const auto fetch = [&](int64_t c0, int64_t hi_max, bool v_too) {
        const int64_t cell0 = c0 % r.cap;
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            const int idx = tid + NTH * u, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (v_too) fv[u] = make_uint4(0, 0, 0, 0);
            else fk[u] = make_uint4(0, 0, 0, 0);
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                // (Lapilli, v0.13) with the KV pool (POOL) every cell through kv_head, a position's cells side by side; without it
                // the v0.12 reads, word for word
                if constexpr (POOL) {
                    if (i8) {
                        const KvInt8& c8 = far_kv ? fr.q8 : q8;
                        const int8_t* src = v_too ? c8.v : c8.k;
                        const uint16_t* sc = v_too ? c8.vs : c8.ks;
                        const int2 b = *reinterpret_cast<const int2*>(kv_head(src, c8.cs, ce, n_kv, kvh, HD) + d8);
                        const uint4 w = make_uint4((unsigned) b.x, (unsigned) b.y, kv_head(sc, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64], 0);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    } else {
                        const __half* src = v_too ? (far_kv ? (const __half*) fr.v : vc) : (far_kv ? (const __half*) fr.k : kc);
                        const uint4 w = *reinterpret_cast<const uint4*>(kv_head(src, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    }
                } else {
                    const int64_t row = ce * n_kv + kvh;
                    if (i8) {
                        const KvInt8& c8 = far_kv ? fr.q8 : q8;
                        const int8_t* src = v_too ? c8.v : c8.k;
                        const uint16_t* sc = v_too ? c8.vs : c8.ks;
                        const int2 b = *reinterpret_cast<const int2*>(src + row * HD + d8);
                        const uint4 w = make_uint4((unsigned) b.x, (unsigned) b.y, sc[row * (HD / 64) + d8 / 64], 0);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    } else {
                        const __half* src = v_too ? (far_kv ? (const __half*) fr.v : vc) : (far_kv ? (const __half*) fr.k : kc);
                        const uint4 w = *reinterpret_cast<const uint4*>(src + row * HD + d8);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    }
                }
            }
        }
    };
    const auto dec8 = [](const uint4& w) {   // decode_wmma_kernel's: the code exact in fp16, one fp16 product
        const __half sch = __ushort_as_half((unsigned short) w.z);
        const __half2 sc2 = __halves2half2(sch, sch);
        __half2 h[4];
        i8x4_to_half(w.x, h[0], h[1]);
        i8x4_to_half(w.y, h[2], h[3]);
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], sc2);
        return *reinterpret_cast<uint4*>(h);
    };
    const auto commit = [&](bool v_too) {   // the fetched K (or V) into the tile
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            const int idx = tid + NTH * u, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            const uint4 w = v_too ? fv[u] : fk[u];
            *reinterpret_cast<uint4*>(&kv[cell][d8]) = i8 ? dec8(w) : w;
        }
    };
    // S = Q K^T of the chunk for this warp group's tile: warp w4 the 16 cells 16 (w4 & 1) .. over the head's half w4 >> 1
    const auto scores = [&]() {
        const int ct = w4 & 1, half = w4 >> 1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.0f);
#pragma unroll
        for (int k = half * (HD / 2); k < (half + 1) * (HD / 2); k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &qs[wg][0][k], LD);
            wmma::load_matrix_sync(fb, &kv[ct * 16][k], LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&ss[wg][half][0][ct * 16], fs, SLD, wmma::mem_row_major);
    };
    if (tid < NTB * 16) {
        const int g = tid >> 4, i = tid & 15, m = (tile1 + g) * 16 + i;
        const bool ok = tile1 + g < tiles && m < M;
        rlo[g][i] = ok ? row_lo(r, m / G) : 0;
        rhi[g][i] = ok ? row_hi(r, m / G) : 0;
        rm[g][i] = kNeg;
        rl[g][i] = 0.0f;
    }
    pdl_wait();
    for (int idx = tid; idx < NTB * 16 * HD; idx += NTH) {
        const int g = idx / (16 * HD), i = (idx / HD) & 15, d = idx % HD, m = (tile1 + g) * 16 + i;
        const float v = tile1 + g < tiles && m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
        qs[g][i][d] = __float2half_rn(v);
    }
    __syncthreads();
    int64_t hi_max = 0;
#pragma unroll
    for (int g = 0; g < NTB; ++g)
#pragma unroll
        for (int i = 0; i < 16; ++i) hi_max = max(hi_max, rhi[g][i]);
    const auto chunk_c0 = [&](int chunk) { return (int64_t) (r.base + chunk) * CHUNK; };
    const auto live = [&](int chunk) { return chunk < n_chunks && chunk_c0(chunk) < hi_max; };
    // pass 1: every row's max over its cells of the block's chunks
    if (live(blockIdx.x)) fetch(chunk_c0(blockIdx.x), hi_max, false);
    for (int chunk = blockIdx.x; live(chunk); chunk += gx) {
        const int64_t c0 = chunk_c0(chunk);
        commit(false);
        __syncthreads();   // K staged; the previous chunk's maxima are done with ss
        if (live(chunk + gx)) fetch(chunk_c0(chunk + gx), hi_max, false);
        if (mine) scores();
        __syncthreads();   // scores done: the tile is free for the next K
        if (mine)
            for (int i = w4; i < 16; i += 4) {
                const int64_t pos = c0 + lane;
                const float sc = ss[wg][0][i][lane] + ss[wg][1][i][lane];
                float mx = pos >= rlo[wg][i] && pos < rhi[wg][i] ? sc : -INFINITY;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                if (lane == 0) rm[wg][i] = fmaxf(rm[wg][i], mx);
            }
    }
    __syncthreads();
    // pass 2: p = 2^(s - max) and O = P V
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) wmma::fill_fragment(fo[j], 0.0f);
    if (live(blockIdx.x)) {
        fetch(chunk_c0(blockIdx.x), hi_max, false);
        fetch(chunk_c0(blockIdx.x), hi_max, true);
    }
    for (int chunk = blockIdx.x; live(chunk); chunk += gx) {
        const int64_t c0 = chunk_c0(chunk);
        const bool more = live(chunk + gx);
        commit(false);
        __syncthreads();   // K staged (every warp done with the previous V)
        if (more) fetch(chunk_c0(chunk + gx), hi_max, false);
        if (mine) scores();
        __syncthreads();   // scores done: V can take the tile
        commit(true);
        if (mine)
            for (int i = w4; i < 16; i += 4) {
                const int64_t pos = c0 + lane;
                const float sc = ss[wg][0][i][lane] + ss[wg][1][i][lane];
                const float pr = pos >= rlo[wg][i] && pos < rhi[wg][i] ? exp2f(sc - rm[wg][i]) : 0.0f;
                ps[wg][i][lane] = __float2half_rn(pr);
                const float l = warp_sum(pr);
                if (lane == 0) rl[wg][i] += l;
            }
        __syncthreads();   // V and P staged
        if (more) fetch(chunk_c0(chunk + gx), hi_max, true);
        if (mine) {
#pragma unroll
            for (int kk = 0; kk < CHUNK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
                wmma::load_matrix_sync(fp, &ps[wg][0][kk], PLD);
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv8;
                    wmma::load_matrix_sync(fv8, &kv[kk][(w4 * NTW + j) * 16], LD);
                    wmma::mma_sync(fo[j], fp, fv8, fo[j]);
                }
            }
        }
        __syncthreads();   // P V done: the tile is free for the next K
    }
    // the tiles' partials, one tile at a time through the K/V tile
#pragma unroll
    for (int g = 0; g < NTB; ++g) {
        if (wg == g && mine)
#pragma unroll
            for (int j = 0; j < NTW; ++j) wmma::store_matrix_sync(&os[0][(w4 * NTW + j) * 16], fo[j], OLD, wmma::mem_row_major);
        __syncthreads();
        if (tile1 + g < tiles)
            for (int idx = tid; idx < 16 * HD; idx += NTH) {
                const int i = idx / HD, d = idx - i * HD, m = (tile1 + g) * 16 + i;
                if (m >= M) continue;
                float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
                if (d == 0) {
                    out[0] = rm[g][i];
                    out[1] = rl[g][i];
                }
                out[2 + d] = os[i][d];
            }
        __syncthreads();
    }
}

// decode_wmma3_kernel: decode_wmma2_kernel in ONE pass over the chunks (the K of each chunk read once
// instead of twice, two barriers a chunk fewer): an online softmax per row, as decode_mma_kernel does it: the running max,
// the factor alpha = 2^(m_old - m_new) on what came before (the sum, and O's accumulator elements of the row: their rows
// are Volta's WMMA layout, measured), p = 2^(s - m_new).  Another rounding than the two-pass kernels; every row still its
// own (the same steps in the same order at any width, NTB 1 or 2).
// The softmax of a warp's 4 rows runs side by side (one __syncwarp for the 4, the same steps row by
// row as before: the same bits; gqa_attn_parity, int8 cache: -6 to -13 %, 64K cells one row 452 -> 414 us).  nvprof at 32K
// cells, one row: achieved occupancy 0.11 (245 registers a thread at NTB 1: two blocks an SM), 63 % of the stalls on
// execution dependencies.  Capping the registers (__launch_bounds__ minimum of 3 or 4 blocks) spilled: up to 4x slower.
// Tried and removed: every tile of a segment in one block of 8 warps (K and V read once for the window, the same
// bits): slower at every width (64K cells, 1 row 413 -> 575 us, 16 rows 1849 -> 2091).  nvprof at 32K, 1 row: 35 500
// instructions a warp, 45 % integer (the fetch's 64-bit cell and address arithmetic, 8 pieces a thread twice a chunk).
// Also tried and removed: prompt_wmma_kernel's way (a block per tile, its 4 warps 4 sub-splits of the split's cells
// with their own online softmax, no block barrier, O for the whole head in 16 fragments; another rounding, the same at every
// width, 0.000392 against double): 255 registers, no room to fetch ahead (27 % of the stalls on memory): int8 64K cells
// 1 row 351 -> 332 us, 16 rows 1678 -> 1724, the fp16 cache slower.
// ANYQ: the queries may stand off a 16-byte boundary, read one by one (the others four at a time); the same bits
template <int HD, int NTB, bool POOL, class SegView = DecSegs, bool ANYQ = false>
__global__ void __launch_bounds__(128 * NTB) decode_wmma3_kernel(const float* q_all, int n_head, int n_kv, const SegView segs,
                                                                int n_chunks, float scale, float* part_all) {
    using namespace nvcuda;
    constexpr int LD = HD + 8, SLD = CHUNK + 4, PLD = CHUNK + 8, OLD = HD + 4, NTW = HD / 16 / 4, NTH = 128 * NTB;
    static_assert(CHUNK == 32 && HD % 64 == 0, "two 16-cell tiles a chunk, the head in 4 warps' tiles");
    __shared__ __align__(32) __half qs[NTB][16][LD];
    __shared__ __align__(32) __half kv[CHUNK][LD];   // the chunk's K, then (pass 2) its V; a tile's output at the end
    __shared__ __align__(32) float ss[NTB][2][16][SLD];
    __shared__ __align__(32) __half ps[NTB][16][PLD];
    __shared__ float rm[NTB][16], rl[NTB][16], ra[NTB][16];
    __shared__ int64_t rlo[NTB][16], rhi[NTB][16];
    static_assert(16 * OLD * 4 <= CHUNK * LD * 2, "a tile's output fits over the K/V tile");
    float (*os)[OLD] = reinterpret_cast<float (*)[OLD]>(&kv[0][0]);
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, w4 = warp & 3;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int sk = seg_of_block<NTB>(segs, (int) blockIdx.z), row0 = seg_row0(segs)[sk], T = seg_row0(segs)[sk + 1] - row0;
    const int tiles = seg_tile0(segs)[sk + 1] - seg_tile0(segs)[sk], tile1 = ((int) blockIdx.z - seg_grp0<NTB>(segs, sk)) * NTB;
    const bool mine = tile1 + wg < tiles;   // this warp group has a tile
    Range r = seg_range(segs, sk);
    r.base = (int) row_base_from(r, row_pos0(r));   // (a captured sliding window: from its position on the device)
    const __half* kc = seg_kc(segs, sk);
    const __half* vc = seg_vc(segs, sk);
    const KvInt8 q8 = seg_q8(segs, sk);
    const KvFar fr = seg_far(segs, sk);
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G;
    // a split none of whose chunks a row of the block can see: the merge stops before it (decode_merge_kernel), so a short
    // context in a large capacity runs the splits it fills alone
    if ((int) blockIdx.x >= n_chunks ||
        (int64_t) (r.base + (int) blockIdx.x) * CHUNK >= row_hi(r, (min((tile1 + NTB) * 16, M) - 1) / G)) return;
    constexpr int LPT = CHUNK * HD / 8 / NTH;   // 8-value pieces a thread
    const bool i8 = q8.k != nullptr;
    uint4 fk[LPT], fv[LPT];                     // the next chunk's K and V (int8: .x/.y the codes, .z the scale's bits)
    // the same loads as before, the cell and address arithmetic hoisted: a chunk that neither wraps the ring nor
    // crosses the far cache's first cell (always, for one model in one card) steps a thread's pieces by one stride from one
    // pointer (its cells are tid / (HD / 8) + u NTH / (HD / 8)); any other chunk takes the cell by cell path, as before
    const auto fetch = [&](int64_t c0, int64_t hi_max, bool v_too) {
        const int64_t cell0 = c0 < r.cap ? c0 : c0 % r.cap;
        const bool flat = cell0 + CHUNK <= r.cap && (cell0 + CHUNK <= fr.at || cell0 >= fr.at);
        if (flat) {
            constexpr int CPR = HD / 8, CSTEP = NTH / CPR;   // 8-value pieces a cell row, cells between a thread's pieces
            static_assert(NTH % CPR == 0, "a thread's pieces one cell stride apart");
            const int cell_t = tid / CPR, d8 = (tid % CPR) * 8;
            const int lim = (int) max((int64_t) 0, min((int64_t) CHUNK, hi_max - c0));   // the chunk's cells below hi_max
            const bool far_kv = cell0 >= fr.at;
            const int64_t row_t = ((far_kv ? cell0 - fr.at : cell0) + cell_t) * n_kv + kvh;
            const int64_t rstep = (int64_t) CSTEP * n_kv;
            // (Lapilli, v0.13) with the KV pool (POOL, cs bytes from a cell to the next, a position's cells side by side) the
            // same pieces, one cs stride CSTEP cells apart; without it (the only case on a V100 under Windows) the v0.12 reads
            if constexpr (POOL) {
                const int64_t cs = far_kv ? (i8 ? fr.q8.cs : 0) : q8.cs;
                if (cs) {
                    const int64_t cell = (far_kv ? cell0 - fr.at : cell0) + cell_t;
                    const int64_t bstep = (int64_t) CSTEP * cs;
                    if (i8) {
                        const KvInt8& c8 = far_kv ? fr.q8 : q8;
                        const char* src = (const char*) (kv_head((const int8_t*) (v_too ? c8.v : c8.k), cs, cell, n_kv, kvh, HD) + d8);
                        const char* sc = (const char*) (kv_head((const uint16_t*) (v_too ? c8.vs : c8.ks), cs, cell, n_kv, kvh, HD / 64) + d8 / 64);
#pragma unroll
                        for (int u = 0; u < LPT; ++u) {
                            uint4 w = make_uint4(0, 0, 0, 0);
                            if (cell_t + CSTEP * u < lim) {
                                const int2 b2 = *reinterpret_cast<const int2*>(src + u * bstep);
                                w = make_uint4((unsigned) b2.x, (unsigned) b2.y, *reinterpret_cast<const uint16_t*>(sc + u * bstep), 0);
                            }
                            if (v_too) fv[u] = w;
                            else fk[u] = w;
                        }
                    } else {
                        const char* src = (const char*) (kv_head(v_too ? (far_kv ? (const __half*) fr.v : vc) : (far_kv ? (const __half*) fr.k : kc),
                                                                 cs, cell, n_kv, kvh, HD) + d8);
#pragma unroll
                        for (int u = 0; u < LPT; ++u) {
                            uint4 w = make_uint4(0, 0, 0, 0);
                            if (cell_t + CSTEP * u < lim) w = *reinterpret_cast<const uint4*>(src + u * bstep);
                            if (v_too) fv[u] = w;
                            else fk[u] = w;
                        }
                    }
                    return;
                }
            }
            if (i8) {
                const KvInt8& c8 = far_kv ? fr.q8 : q8;
                const int8_t* src = (v_too ? c8.v : c8.k) + row_t * HD + d8;
                const uint16_t* sc = (v_too ? c8.vs : c8.ks) + row_t * (HD / 64) + d8 / 64;
#pragma unroll
                for (int u = 0; u < LPT; ++u) {
                    uint4 w = make_uint4(0, 0, 0, 0);
                    if (cell_t + CSTEP * u < lim) {
                        const int2 b2 = *reinterpret_cast<const int2*>(src + u * rstep * HD);
                        w = make_uint4((unsigned) b2.x, (unsigned) b2.y, sc[u * rstep * (HD / 64)], 0);
                    }
                    if (v_too) fv[u] = w;
                    else fk[u] = w;
                }
            } else {
                const __half* src = (v_too ? (far_kv ? (const __half*) fr.v : vc) : (far_kv ? (const __half*) fr.k : kc)) + row_t * HD + d8;
#pragma unroll
                for (int u = 0; u < LPT; ++u) {
                    uint4 w = make_uint4(0, 0, 0, 0);
                    if (cell_t + CSTEP * u < lim) w = *reinterpret_cast<const uint4*>(src + u * rstep * HD);
                    if (v_too) fv[u] = w;
                    else fk[u] = w;
                }
            }
            return;
        }
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            const int idx = tid + NTH * u, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            if (v_too) fv[u] = make_uint4(0, 0, 0, 0);
            else fk[u] = make_uint4(0, 0, 0, 0);
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                // (Lapilli, v0.13) with the KV pool (POOL) every cell through kv_head, a position's cells side by side; without it
                // the v0.12 reads, word for word
                if constexpr (POOL) {
                    if (i8) {
                        const KvInt8& c8 = far_kv ? fr.q8 : q8;
                        const int8_t* src = v_too ? c8.v : c8.k;
                        const uint16_t* sc = v_too ? c8.vs : c8.ks;
                        const int2 b = *reinterpret_cast<const int2*>(kv_head(src, c8.cs, ce, n_kv, kvh, HD) + d8);
                        const uint4 w = make_uint4((unsigned) b.x, (unsigned) b.y, kv_head(sc, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64], 0);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    } else {
                        const __half* src = v_too ? (far_kv ? (const __half*) fr.v : vc) : (far_kv ? (const __half*) fr.k : kc);
                        const uint4 w = *reinterpret_cast<const uint4*>(kv_head(src, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    }
                } else {
                    const int64_t row = ce * n_kv + kvh;
                    if (i8) {
                        const KvInt8& c8 = far_kv ? fr.q8 : q8;
                        const int8_t* src = v_too ? c8.v : c8.k;
                        const uint16_t* sc = v_too ? c8.vs : c8.ks;
                        const int2 b = *reinterpret_cast<const int2*>(src + row * HD + d8);
                        const uint4 w = make_uint4((unsigned) b.x, (unsigned) b.y, sc[row * (HD / 64) + d8 / 64], 0);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    } else {
                        const __half* src = v_too ? (far_kv ? (const __half*) fr.v : vc) : (far_kv ? (const __half*) fr.k : kc);
                        const uint4 w = *reinterpret_cast<const uint4*>(src + row * HD + d8);
                        if (v_too) fv[u] = w;
                        else fk[u] = w;
                    }
                }
            }
        }
    };
    const auto dec8 = [](const uint4& w) {   // decode_wmma_kernel's: the code exact in fp16, one fp16 product
        const __half sch = __ushort_as_half((unsigned short) w.z);
        const __half2 sc2 = __halves2half2(sch, sch);
        __half2 h[4];
        i8x4_to_half(w.x, h[0], h[1]);
        i8x4_to_half(w.y, h[2], h[3]);
#pragma unroll
        for (int e = 0; e < 4; ++e) h[e] = __hmul2(h[e], sc2);
        return *reinterpret_cast<uint4*>(h);
    };
    const auto commit = [&](bool v_too) {   // the fetched K (or V) into the tile
#pragma unroll
        for (int u = 0; u < LPT; ++u) {
            const int idx = tid + NTH * u, cell = idx / (HD / 8), d8 = (idx - cell * (HD / 8)) * 8;
            const uint4 w = v_too ? fv[u] : fk[u];
            *reinterpret_cast<uint4*>(&kv[cell][d8]) = i8 ? dec8(w) : w;
        }
    };
    // S = Q K^T of the chunk for this warp group's tile: warp w4 the 16 cells 16 (w4 & 1) .. over the head's half w4 >> 1
    const auto scores = [&]() {
        const int ct = w4 & 1, half = w4 >> 1;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> fs;
        wmma::fill_fragment(fs, 0.0f);
#pragma unroll
        for (int k = half * (HD / 2); k < (half + 1) * (HD / 2); k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &qs[wg][0][k], LD);
            wmma::load_matrix_sync(fb, &kv[ct * 16][k], LD);
            wmma::mma_sync(fs, fa, fb, fs);
        }
        wmma::store_matrix_sync(&ss[wg][half][0][ct * 16], fs, SLD, wmma::mem_row_major);
    };
    if (tid < NTB * 16) {
        const int g = tid >> 4, i = tid & 15, m = (tile1 + g) * 16 + i;
        const bool ok = tile1 + g < tiles && m < M;
        rlo[g][i] = ok ? row_lo(r, m / G) : 0;
        rhi[g][i] = ok ? row_hi(r, m / G) : 0;
        rm[g][i] = kNeg;
        rl[g][i] = 0.0f;
    }
    pdl_wait();
#pragma unroll
    for (int u = 0; u < 16 * HD / 4 / 128; ++u) {   // the tiles' rows, four values a load
        const int idx = tid + NTH * u, row = idx / (HD / 4), d = (idx - row * (HD / 4)) * 4, g = row >> 4, m = (tile1 + g) * 16 + (row & 15);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tile1 + g < tiles && m < M) {
            const float* at = q + ((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d;
            if constexpr (ANYQ) v = make_float4(at[0], at[1], at[2], at[3]);
            else v = *reinterpret_cast<const float4*>(at);
        }
        __half2* h = reinterpret_cast<__half2*>(&qs[g][row & 15][d]);
        h[0] = __floats2half2_rn(v.x * scale, v.y * scale);
        h[1] = __floats2half2_rn(v.z * scale, v.w * scale);
    }
    __syncthreads();
    int64_t hi_max = 0;
#pragma unroll
    for (int g = 0; g < NTB; ++g)
#pragma unroll
        for (int i = 0; i < 16; ++i) hi_max = max(hi_max, rhi[g][i]);
    const auto chunk_c0 = [&](int chunk) { return (int64_t) (r.base + chunk) * CHUNK; };
    const auto live = [&](int chunk) { return chunk < n_chunks && chunk_c0(chunk) < hi_max; };
    // pass 2: p = 2^(s - max) and O = P V
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fo[NTW];
#pragma unroll
    for (int j = 0; j < NTW; ++j) wmma::fill_fragment(fo[j], 0.0f);
    if (live(blockIdx.x)) {
        fetch(chunk_c0(blockIdx.x), hi_max, false);
        fetch(chunk_c0(blockIdx.x), hi_max, true);
    }
    for (int chunk = blockIdx.x; live(chunk); chunk += gx) {
        const int64_t c0 = chunk_c0(chunk);
        const bool more = live(chunk + gx);
        commit(false);
        __syncthreads();   // K staged (every warp done with the previous V)
        if (more) fetch(chunk_c0(chunk + gx), hi_max, false);
        if (mine) scores();
        __syncthreads();   // scores done: V can take the tile
        commit(true);
        if (mine) {   // the running max, the factor of what came before, P, the sum: the warp's rows w4, w4 + 4, .. side by side
            const int64_t pos = c0 + lane;
            float sc[4], mx[4], mn[4], al[4], pr[4], l[4];
            bool in[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = w4 + 4 * k;
                in[k] = pos >= rlo[wg][i] && pos < rhi[wg][i];
                sc[k] = ss[wg][0][i][lane] + ss[wg][1][i][lane];
                mx[k] = in[k] ? sc[k] : -INFINITY;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
#pragma unroll
                for (int k = 0; k < 4; ++k) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], o));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = w4 + 4 * k;
                const float m_old = rm[wg][i];
                mn[k] = fmaxf(m_old, mx[k]);
                al[k] = exp2f(m_old - mn[k]);
                pr[k] = in[k] ? exp2f(sc[k] - mn[k]) : 0.0f;
                ps[wg][i][lane] = __float2half_rn(pr[k]);
                l[k] = pr[k];
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)   // warp_sum, the 4 rows interleaved
#pragma unroll
                for (int k = 0; k < 4; ++k) l[k] += __shfl_xor_sync(0xffffffffu, l[k], o);
            __syncwarp();   // every lane has read rm before lane 0 moves it
            if (lane == 0)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = w4 + 4 * k;
                    rm[wg][i] = mn[k];
                    rl[wg][i] = fmaf(rl[wg][i], al[k], l[k]);
                    ra[wg][i] = al[k];
                }
        }
        __syncthreads();   // V, P and the factors staged
        if (more) fetch(chunk_c0(chunk + gx), hi_max, true);
        if (mine) {
            // O = O alpha + P V: a lane's accumulator elements are in rows r0 (elements 0, 1, 4, 5) and r0 + 2 (2, 3, 6, 7)
            // (Volta's WMMA 16x16x16 f32 layout, measured: dense_mmvq_bench --wmma-layout; checked by gqa_wmma_layout_ok)
            const int r0 = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);
            const float a0 = ra[wg][r0], a2 = ra[wg][r0 + 2];
#pragma unroll
            for (int j = 0; j < NTW; ++j)
#pragma unroll
                for (int e = 0; e < 8; ++e) fo[j].x[e] *= (e & 2) ? a2 : a0;
#pragma unroll
            for (int kk = 0; kk < CHUNK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
                wmma::load_matrix_sync(fp, &ps[wg][0][kk], PLD);
#pragma unroll
                for (int j = 0; j < NTW; ++j) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv8;
                    wmma::load_matrix_sync(fv8, &kv[kk][(w4 * NTW + j) * 16], LD);
                    wmma::mma_sync(fo[j], fp, fv8, fo[j]);
                }
            }
        }
        __syncthreads();   // P V done: the tile is free for the next K
    }
    // the tiles' partials, one tile at a time through the K/V tile
#pragma unroll
    for (int g = 0; g < NTB; ++g) {
        if (wg == g && mine)
#pragma unroll
            for (int j = 0; j < NTW; ++j) wmma::store_matrix_sync(&os[0][(w4 * NTW + j) * 16], fo[j], OLD, wmma::mem_row_major);
        __syncthreads();
        if (tile1 + g < tiles)
#pragma unroll
            for (int u = 0; u < 16 * HD / 2 / NTH; ++u) {   // two values a store (a row's partials begin at 8 bytes)
                const int idx = tid + NTH * u, i = idx / (HD / 2), d = (idx - i * (HD / 2)) * 2, m = (tile1 + g) * 16 + i;
                if (m >= M) continue;
                float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
                if (d == 0) *reinterpret_cast<float2*>(out) = make_float2(rm[g][i], rl[g][i]);
                *reinterpret_cast<float2*>(out + 2 + d) = *reinterpret_cast<const float2*>(&os[i][d]);
            }
        __syncthreads();
    }
}







// ---------------------------------------------------------------- decode on Volta's own instruction
// decode_884_kernel: mma.sync.m8n8k4 (mma884.cuh), a warp on its own: no block barrier in the sweep.  A row group = 8 rows
// of the KV group (a quad pair's rows); a warp = one row group and one quarter (sub-split) of the split's chunks, chunk
// b + gx (4 k + sub).  Per chunk of 32 cells: S = Q K^T (quad pair q the cells 8 q .. 8 q + 7; a lane's B column its own
// cell, K and V decoded as the WMMA kernels decode them: the same fp16 values), an online softmax per row (the max and the
// sum over the 32 cells by shuffles xor 2, 4, 8, in that order), P through a warp tile of shared memory into A's layout,
// O = O alpha + P V (quad pair q the dims 64 q .., B row-major: a lane four consecutive dims of one cell).  The block's 4
// sub-splits of a row group then merge in a fixed tree (1 into 0, 3 into 2, then 2 into 0) into the split's partial
// {m, l, O}: decode_merge_kernel's input.  Every row its own: the same steps at any width (RG 1, 2 or 4 row groups a
// block), another rounding than the WMMA kernels.  MEASURED (gqa_attn_parity, 12K cells): right (max abs
// 0.000394 against double, the same bits at every width and in segments) but faster than decode_wmma3_kernel at one row
// only (122 against 141 us) and slower above (5 rows 378 against 251, 16 rows 862 against 581: each row group's warps
// read K and V again, and S is one chain of HD / 4 dependent mma).  One arithmetic at every width
// forbids it at one row and the WMMA kernel above: kept OFF (BASALT_ATTN_V=4), a base for a kernel that shares K and V.
template <int HD, int RG, bool POOL>
__global__ void __launch_bounds__(128 * RG) decode_884_kernel(const float* q_all, int n_head, int n_kv, const DecSegs segs,
                                                             int n_chunks, float scale, float* part_all) {
    constexpr int QLD = HD + 8, PLD = CHUNK + 8, NDT = HD / 32, NE = NDT * 8 + 4;
    static_assert(CHUNK == 32 && HD % 64 == 0, "a chunk = 4 quad pairs x 8 cells; dims by groups of 64");
    __shared__ __align__(16) __half qs[RG][8][QLD];
    __shared__ __align__(16) __half pt[4 * RG][8][PLD];
    __shared__ __align__(16) float slot[2][NE * 32];   // the merge: a warp's O elements, then m, l of its two rows, by lane
    __shared__ int64_t rlo_s[RG][8], rhi_s[RG][8];
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = warp & 3, rgl = warp >> 2;
    const int qp = (lane >> 2) & 3, ab = mma884_ab_index(lane), hh = lane >> 4, r0 = (lane & 1) + 4 * hh;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int sk = seg_of(segs.grp0, segs.n, (int) blockIdx.z), row0 = segs.row0[sk], T = segs.row0[sk + 1] - row0;
    const int M = T * G, groups = (M + 7) / 8, rgi = ((int) blockIdx.z - segs.grp0[sk]) * RG + rgl;
    Range r = segs.r[sk];
    r.base = (int) row_base_from(r, row_pos0(r));   // (a captured sliding window: from its position on the device)
    const __half* kc = segs.kc[sk];
    const __half* vc = segs.vc[sk];
    const KvInt8 q8 = segs.q8[sk];
    const KvFar fr = segs.far_kv[sk];
    const bool i8 = q8.k != nullptr;
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    if (tid < RG * 8) {
        const int g = tid >> 3, i = tid & 7, m = (((int) blockIdx.z - segs.grp0[sk]) * RG + g) * 8 + i;
        rlo_s[g][i] = m < M ? row_lo(r, m / G) : 0;
        rhi_s[g][i] = m < M ? row_hi(r, m / G) : 0;
    }
    pdl_wait();
    for (int idx = tid; idx < RG * 8 * HD; idx += 128 * RG) {
        const int g = idx / (8 * HD), i = (idx / HD) & 7, d = idx % HD;
        const int m = (((int) blockIdx.z - segs.grp0[sk]) * RG + g) * 8 + i;
        const float v = m < M ? q[((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d] * scale : 0.0f;
        qs[g][i][d] = __float2half_rn(v);
    }
    __syncthreads();
    int64_t hi_max = 0;
#pragma unroll
    for (int g = 0; g < RG; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) hi_max = max(hi_max, rhi_s[g][i]);
    const auto chunk_c0 = [&](int chunk) { return (int64_t) (r.base + chunk) * CHUNK; };
    const auto live = [&](int chunk) { return chunk < n_chunks && chunk_c0(chunk) < hi_max; };
    // NV consecutive values of a cell from dim d (one 64-dim scale group), as NV / 2 half2: the WMMA kernels' fp16 (int8:
    // code x scale rounded once); zero past the block's last cell
    struct Cell {
        int64_t row;   // (Lapilli, v0.13) with the KV pool (POOL) the cell, read through kv_head (a position's cells side by side)
        bool far_kv, ok;
    };
    const auto cell_of = [&](int64_t pos) {
        Cell c;
        c.ok = pos < hi_max;
        int64_t ce = pos % r.cap;
        c.far_kv = kv_far(fr, ce);
        c.row = POOL ? ce : ce * n_kv + kvh;   // (v0.13) without the pool the v0.12 row
        return c;
    };
    const auto values = [&](const Cell& c, bool v_side, int d, auto& out) {   // out: NV / 2 unsigned
        constexpr int NV = (int) (sizeof(out) / sizeof(out[0])) * 2;
        if (!c.ok) {
#pragma unroll
            for (int u = 0; u < NV / 2; ++u) out[u] = 0u;
            return;
        }
        if (i8) {
            const KvInt8& c8 = c.far_kv ? fr.q8 : q8;
            // (Lapilli, v0.13) with the KV pool every cell through kv_head; without it the v0.12 reads, word for word
            const int8_t* src = POOL ? kv_head((const int8_t*) (v_side ? c8.v : c8.k), c8.cs, c.row, n_kv, kvh, HD) + d
                                     : (v_side ? c8.v : c8.k) + c.row * HD + d;
            const __half sch = __ushort_as_half(POOL ? kv_head((const uint16_t*) (v_side ? c8.vs : c8.ks), c8.cs, c.row, n_kv, kvh, HD / 64)[d / 64]
                                                     : (v_side ? c8.vs : c8.ks)[c.row * (HD / 64) + d / 64]);
            const __half2 sc2 = __halves2half2(sch, sch);
#pragma unroll
            for (int u = 0; u < NV / 16; ++u) {
                const uint4 w = *reinterpret_cast<const uint4*>(src + 16 * u);
                const unsigned ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    __half2 h0, h1;
                    i8x4_to_half(ws[x], h0, h1);
                    out[8 * u + 2 * x] = h2_bits(__hmul2(h0, sc2));
                    out[8 * u + 2 * x + 1] = h2_bits(__hmul2(h1, sc2));
                }
            }
        } else {
            const __half* src = POOL ? kv_head(v_side ? (c.far_kv ? (const __half*) fr.v : vc) : (c.far_kv ? (const __half*) fr.k : kc),
                                               c.far_kv ? 0 : q8.cs, c.row, n_kv, kvh, HD) + d
                                     : (v_side ? (c.far_kv ? (const __half*) fr.v : vc) : (c.far_kv ? (const __half*) fr.k : kc)) +
                                           c.row * HD + d;
#pragma unroll
            for (int u = 0; u < NV / 8; ++u) {
                const uint4 w = *reinterpret_cast<const uint4*>(src + 8 * u);
                out[4 * u] = w.x;
                out[4 * u + 1] = w.y;
                out[4 * u + 2] = w.z;
                out[4 * u + 3] = w.w;
            }
        }
    };
    float o[NDT][8];
#pragma unroll
    for (int t = 0; t < NDT; ++t)
#pragma unroll
        for (int e = 0; e < 8; ++e) o[t][e] = 0.0f;
    float m0 = kNeg, m2 = kNeg, l0 = 0.0f, l2 = 0.0f;
    const bool rg_ok = rgi < groups;
    const int rowa = r0, rowb = r0 + 2;   // the lane's two rows of the group (accumulator elements 0,1,4,5 and 2,3,6,7)
    const int64_t lo_a = rlo_s[rgl][rowa], hi_a = rhi_s[rgl][rowa], lo_b = rlo_s[rgl][rowb], hi_b = rhi_s[rgl][rowb];
    __half (*pw)[PLD] = pt[warp];
    for (int k = 0; rg_ok; ++k) {
        const int chunk = (int) blockIdx.x + gx * (4 * k + sub);
        if (!live(chunk)) break;
        const int64_t c0 = chunk_c0(chunk);
        // S: the lane's cell 8 qp + ab, the head's dims by groups of 64 (4 at a time into the mma)
        float sacc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) sacc[e] = 0.0f;
        {
            const Cell ck = cell_of(c0 + 8 * qp + ab);
#pragma unroll 1
            for (int g = 0; g < HD / 64; ++g) {
                unsigned kb[32];
                values(ck, false, 64 * g, kb);
#pragma unroll
                for (int s4 = 0; s4 < 16; ++s4) {
                    const uint2 a = *reinterpret_cast<const uint2*>(&qs[rgl][ab][64 * g + 4 * s4]);
                    mma884(sacc, a.x, a.y, kb[2 * s4], kb[2 * s4 + 1]);
                }
            }
        }
        // the online softmax of the lane's two rows over the chunk's 32 cells
        float mxa = -INFINITY, mxb = -INFINITY;
        bool in[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t pos = c0 + 8 * qp + (e & 4) + (lane & 2) + (e & 1);
            in[e] = (e & 2) ? (pos >= lo_b && pos < hi_b) : (pos >= lo_a && pos < hi_a);
            if (in[e]) {
                if (e & 2) mxb = fmaxf(mxb, sacc[e]);
                else mxa = fmaxf(mxa, sacc[e]);
            }
        }
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) {
            mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, x));
            mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, x));
        }
        const float na = fmaxf(m0, mxa), nb = fmaxf(m2, mxb), aa = exp2f(m0 - na), ab2 = exp2f(m2 - nb);
        float sa = 0.0f, sb = 0.0f, pv[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            pv[e] = in[e] ? exp2f(sacc[e] - ((e & 2) ? nb : na)) : 0.0f;
            if (e & 2) sb += pv[e];
            else sa += pv[e];
        }
#pragma unroll
        for (int x = 2; x <= 8; x <<= 1) {
            sa += __shfl_xor_sync(0xffffffffu, sa, x);
            sb += __shfl_xor_sync(0xffffffffu, sb, x);
        }
        m0 = na;
        m2 = nb;
        l0 = fmaf(l0, aa, sa);
        l2 = fmaf(l2, ab2, sb);
#pragma unroll
        for (int t = 0; t < NDT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) o[t][e] *= (e & 2) ? ab2 : aa;
        // P into A's layout: the warp's tile [row][cell], then a lane its row ab, 4 cells a k-step
#pragma unroll
        for (int e = 0; e < 8; ++e)
            pw[r0 + (e & 2)][8 * qp + (e & 4) + (lane & 2) + (e & 1)] = __float2half_rn(pv[e]);
        __syncwarp();
        // O += P V: k-step j = cells 4 j .. 4 j + 3; a lane's B: cell 4 j + (lane & 3), dims 64 qp + 32 hh + 4 t ..
#pragma unroll 2
        for (int j = 0; j < CHUNK / 4; ++j) {
            const uint2 a = *reinterpret_cast<const uint2*>(&pw[ab][4 * j]);
            unsigned vb[2 * NDT];   // dims (HD / 4) qp + (HD / 8) hh .. + HD / 8 of the cell (one scale group)
            values(cell_of(c0 + 4 * j + (lane & 3)), true, (HD / 4) * qp + (HD / 8) * hh, vb);
#pragma unroll
            for (int t = 0; t < NDT; ++t) mma884_rr(o[t], a.x, a.y, vb[2 * t], vb[2 * t + 1]);
        }
        __syncwarp();   // the P tile is free for the next chunk
    }
    // the 4 sub-splits of each row group, merged in a fixed tree, one row group at a time through the slots
    const auto put = [&](float* sl) {
#pragma unroll
        for (int t = 0; t < NDT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) sl[(t * 8 + e) * 32 + lane] = o[t][e];
        sl[(NE - 4) * 32 + lane] = m0;
        sl[(NE - 3) * 32 + lane] = m2;
        sl[(NE - 2) * 32 + lane] = l0;
        sl[(NE - 1) * 32 + lane] = l2;
    };
    const auto take = [&](const float* sl) {   // (m, l, O) <- ours and the slot's, each times 2^(its max - the new max)
        const float M0 = sl[(NE - 4) * 32 + lane], M2 = sl[(NE - 3) * 32 + lane];
        const float L0 = sl[(NE - 2) * 32 + lane], L2 = sl[(NE - 1) * 32 + lane];
        const float na = fmaxf(m0, M0), nb = fmaxf(m2, M2);
        const float xa = exp2f(m0 - na), ya = exp2f(M0 - na), xb = exp2f(m2 - nb), yb = exp2f(M2 - nb);
#pragma unroll
        for (int t = 0; t < NDT; ++t)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float other = sl[(t * 8 + e) * 32 + lane];
                o[t][e] = (e & 2) ? fmaf(o[t][e], xb, other * yb) : fmaf(o[t][e], xa, other * ya);
            }
        l0 = fmaf(l0, xa, L0 * ya);
        l2 = fmaf(l2, xb, L2 * yb);
        m0 = na;
        m2 = nb;
    };
#pragma unroll 1
    for (int g = 0; g < RG; ++g) {
        const bool here = rgl == g;
        __syncthreads();
        if (here && (sub & 1)) put(slot[sub >> 1]);
        __syncthreads();
        if (here && !(sub & 1)) take(slot[sub >> 1]);
        __syncthreads();
        if (here && sub == 2) put(slot[0]);
        __syncthreads();
        if (here && sub == 0 && rg_ok) {
            take(slot[0]);
            // the split's partial of the lane's two rows: m and l from the lanes of quad pair 0 with (lane & 2) == 0
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int mrow = rgi * 8 + r0 + 2 * half;
                if (mrow >= M) continue;
                float* out = part + (((int64_t) (mrow / G) * n_head + (int64_t) kvh * G + mrow % G) * gx + blockIdx.x) * (HD + 2);
                if (qp == 0 && (lane & 2) == 0) {
                    out[0] = half ? m2 : m0;
                    out[1] = half ? l2 : l0;
                }
#pragma unroll
                for (int t = 0; t < NDT; ++t)
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (((e & 2) != 0) != (half != 0)) continue;
                        const int n = (e & 4) + (lane & 2) + (e & 1);
                        out[2 + (HD / 4) * qp + (HD / 8) * (n >> 2) + 4 * t + (n & 3)] = o[t][e];
                    }
            }
        }
    }
}

// decode_wmma_kernel where the card has no mma m16n8k16 (compute capability below 8.0), per device
bool volta_decode() {
    static int known[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (!known[dev]) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) cudaGetLastError();
        const char* e = std::getenv("BASALT_ATTN_WMMA");   // 0: the emulated kernel (an A/B)
        known[dev] = major > 0 && major < 8 && !(e && *e == '0') ? 1 : 2;
    }
    return known[dev] == 1;
}

// a 16x16 matrix of r 16 + c through a WMMA accumulator fragment: each lane's elements, for gqa_wmma_layout_ok
__global__ void wmma_acc_layout_kernel(float* out) {
    using namespace nvcuda;
    __shared__ float m[256];
    for (int i = threadIdx.x; i < 256; i += 32) m[i] = (float) i;
    __syncwarp();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::load_matrix_sync(acc, m, 16, wmma::mem_row_major);
    for (int e = 0; e < 8 && e < acc.num_elements; ++e) out[threadIdx.x * 8 + e] = acc.x[e];
}

// the prompt kernel on Volta: prompt_wmma_kernel, the default (the 27B, 100 blocks of the quality gate: the
// same KLD, +0.000008 +/- 0.000091 row by row; reading +18 % at 16K, +33 % at 32K); BASALT_ATTN_PROMPT=i8 (read once) or
// gqa_set_prompt_wmma(2): the int8 kernel (or the fp16 one); gqa_set_prompt_wmma(1): on (3: the six-warp kernel), 0: as the variable says
int g_prompt_wmma = 0;
bool prompt_wmma_on() {
    if (!volta_decode()) return false;
    if (g_prompt_wmma >= 1 && g_prompt_wmma <= 3) return g_prompt_wmma != 2;
    static const bool on = [] {
        const char* e = std::getenv("BASALT_ATTN_PROMPT");
        return !(e && std::strcmp(e, "i8") == 0);
    }();
    return on;
}

// the decode kernel on Volta: 3 = decode_wmma3_kernel (one pass, the default), 2 = decode_wmma2_kernel, 1 =
// decode_wmma_kernel (2 and 1: the same bits, two passes); BASALT_ATTN_V (read once), or gqa_set_decode_variant (the test)
int g_decode_variant = 0;
int decode_variant() {
    if (g_decode_variant >= 1 && g_decode_variant <= 4) return g_decode_variant;
    static const int v = [] {
        const char* e = std::getenv("BASALT_ATTN_V");
        return e && (*e == '1' || *e == '2' || *e == '4') ? *e - '0' : 3;
    }();
    return v;
}


// segs.n and segs.row0 set: the blocks' tiles from the rows, then both kernels over every segment.  At head width 128 a
// block takes two tiles of a segment (K and V staged once for 32 rows) when its split holds at least 4 chunks: below
// that the second tile's latency costs more than the reads it saves.  At 256 one tile (the static shared-memory budget).
// `wide` (a drafter's call, whose rows need not match gqa_window_attn's bits): a split takes four chunks at least
// and a block both tiles of a segment's rows, reading their keys once; the splits follow n_chunks alone, so at a fixed
// n_chunks a segment's rows are the same in a launch of any segments.
template <int HD>
void launch_segs(const float* q, int n_head, int n_kv, DecSegs& segs, float* scratch, int n_chunks, float* out, cudaStream_t s,
                 const float* gate_q = nullptr, uint16_t* gated16 = nullptr, bool wide = false) {
    check_prior("gqa decode attention");
    const float scale = 1.4426950408889634f / sqrtf((float) HD);
    const int gx = decode_splits(wide ? std::max(1, n_chunks / 4) : n_chunks);
    int tiles_max = 0;
    for (int k = 0; k < segs.n; ++k)
        tiles_max = std::max(tiles_max, ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 15) / 16);
    const bool i8 = segs.q8[0].k != nullptr, f4 = i8 && segs.q8[0].fp4;
    // (Lapilli) a tree verify window's ancestor masks (tree_mask): only upstream's kernels read them (row_vis)
    bool tree = false;
    for (int k = 0; k < segs.n; ++k) tree = tree || segs.r[k].tree_mask != nullptr;
    if (volta_decode() && !f4 && !segs.q8[0].k8v5 && !tree) {   // (Lapilli) the V100's own kernels, one tile a block; they read the int8 cache themselves (not K8V5)
        for (int k = 0; k < segs.n; ++k)
            segs.tile0[k + 1] = segs.tile0[k] + ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 15) / 16;
        // decode_wmma2_kernel where it pays (gqa_attn_parity, 12K cells: 5 rows 333 against 356 us, 16 rows 762
        // against 825; but 1 row 180 against 173 and 8 rows 501 against 452: a tile alone, or a group of two tiles whose second
        // is missing, waits on its extra barriers): every segment with an even number of tiles.  The same bits either way.
        bool pairs = true;
        for (int k = 0; k < segs.n; ++k) pairs = pairs && (segs.tile0[k + 1] - segs.tile0[k]) % 2 == 0;
        // (Lapilli, v0.13) the kernels built for the KV pool's strides only when a segment's cache has one: without (cs 0, the
        // only case under Windows) the v0.12 reads exactly, not a stride tested at every cell
        bool pool = false;
        for (int k = 0; k < segs.n; ++k) pool = pool || segs.q8[k].cs != 0 || segs.far_kv[k].q8.cs != 0;
        const auto go = [&](auto plain, auto pooled, dim3 grid, dim3 block) {
            if (pool) launch_pdl(pooled, grid, block, 0, s, q, n_head, n_kv, segs, n_chunks, scale, scratch);
            else launch_pdl(plain, grid, block, 0, s, q, n_head, n_kv, segs, n_chunks, scale, scratch);
        };
        if (((uintptr_t) q & 15) != 0) {   // a buffer off a 16-byte boundary (no caller of the engine has one): the default's bits, one tile a block
            for (int k = 0; k <= segs.n; ++k) segs.grp0[k] = segs.tile0[k];
            launch_pdl(decode_wmma3_kernel<HD, 1, true, DecSegs, true>, dim3((unsigned) gx, (unsigned) n_kv, (unsigned) segs.grp0[segs.n]), dim3(128), 0, s,
                       q, n_head, n_kv, segs, n_chunks, scale, scratch);
        } else if (decode_variant() == 4) {   // Volta's own instruction: row groups of 8, 1 to 4 a block
            int most = 1;
            for (int k = 0; k < segs.n; ++k) most = std::max(most, ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 7) / 8);
            const int rg = most >= 4 ? 4 : most >= 2 ? 2 : 1;
            segs.grp0[0] = 0;
            for (int k = 0; k < segs.n; ++k)
                segs.grp0[k + 1] = segs.grp0[k] + (((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 7) / 8 + rg - 1) / rg;
            const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) segs.grp0[segs.n]);
            if (rg == 4) go(decode_884_kernel<HD, 4, false>, decode_884_kernel<HD, 4, true>, grid, dim3(512));
            else if (rg == 2) go(decode_884_kernel<HD, 2, false>, decode_884_kernel<HD, 2, true>, grid, dim3(256));
            else go(decode_884_kernel<HD, 1, false>, decode_884_kernel<HD, 1, true>, grid, dim3(128));
        } else if (decode_variant() == 3) {   // one pass: two tiles a block where every segment pairs its tiles
            const int ntb = pairs ? 2 : 1;
            segs.grp0[0] = 0;
            for (int k = 0; k < segs.n; ++k) segs.grp0[k + 1] = segs.grp0[k] + (segs.tile0[k + 1] - segs.tile0[k] + ntb - 1) / ntb;
            const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) segs.grp0[segs.n]);
            if (ntb == 2) go(decode_wmma3_kernel<HD, 2, false>, decode_wmma3_kernel<HD, 2, true>, grid, dim3(256));
            else go(decode_wmma3_kernel<HD, 1, false>, decode_wmma3_kernel<HD, 1, true>, grid, dim3(128));
        } else if (decode_variant() == 2 && pairs) {
            segs.grp0[0] = 0;
            for (int k = 0; k < segs.n; ++k) segs.grp0[k + 1] = segs.grp0[k] + (segs.tile0[k + 1] - segs.tile0[k]) / 2;
            go(decode_wmma2_kernel<HD, 2, false>, decode_wmma2_kernel<HD, 2, true>, dim3((unsigned) gx, (unsigned) n_kv, (unsigned) segs.grp0[segs.n]),
               dim3(256));
        } else {
            go(decode_wmma_kernel<HD, false>, decode_wmma_kernel<HD, true>, dim3((unsigned) gx, (unsigned) n_kv, (unsigned) segs.tile0[segs.n]),
               dim3(128));
        }
    } else {   // upstream's kernels (on a V100 too an NVFP4 or K8V5 cache and a tree's masks, through volta_compat.cuh's emulated mma)
        const size_t smem2 = decode_mma_dyn_smem<HD, 2>();
        bool want_ntl2 = (HD == 128 || (HD == 256 && !basalt::volta::card())) && tiles_max > 1 && (wide || n_chunks >= 4 * gx);
        if constexpr (HD == 256) {
            if (want_ntl2 && smem2 > 0) {
                if (f4) want_ntl2 = ensure_decode_dyn_smem<HD, true, true>(smem2);
                else if (i8) want_ntl2 = ensure_decode_dyn_smem<HD, true, false>(smem2);
                else want_ntl2 = ensure_decode_dyn_smem<HD, false, false>(smem2);
            }
        }
        const int ntl = want_ntl2 ? 2 : 1;
        for (int k = 0; k < segs.n; ++k) {
            const int tiles = ((segs.row0[k + 1] - segs.row0[k]) * (n_head / n_kv) + 15) / 16;
            segs.tile0[k + 1] = segs.tile0[k] + (tiles + ntl - 1) / ntl;
        }
        const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) segs.tile0[segs.n]);
        const size_t dyn_smem = ntl == 2 ? smem2 : 0;
        const auto run = [&](auto kernel) {
            launch_pdl(kernel, grid, dim3(128), dyn_smem, s, q, n_head, n_kv, segs, n_chunks, scale, scratch);
        };
        if constexpr (HD == 128 || HD == 256) {
            if (ntl == 2) {
                if (HD == 256 && f4) run(decode_mma_kernel<256, true, true, 2, DecSegs>);   // a drafter's cache is not NVFP4
                else if (i8) run(decode_mma_kernel<HD, true, false, 2, DecSegs>);
                else run(decode_mma_kernel<HD, false, false, 2, DecSegs>);
            }
        }
        if (ntl == 1) {
            if (HD == 256 && f4) run(decode_mma_kernel<256, true, true, 1, DecSegs>);
            else if (i8) run(decode_mma_kernel<HD, true, false, 1, DecSegs>);
            else run(decode_mma_kernel<HD, false, false, 1, DecSegs>);
        }
    }
    check("gqa decode attention");
    launch_pdl(decode_merge_kernel<HD, DecSegs>, dim3((unsigned) n_head, (unsigned) segs.row0[segs.n]), dim3(HD), 0, s,
               (const float*) scratch, n_head, gx, out, gate_q, gated16, segs);
    check("gqa decode attention/merge");
}

template <int HD>
void launch_window(const float* q, const uint16_t* kc, const uint16_t* vc, int n_head, int n_kv, const Range& r, int T,
                   float* scratch, int n_chunks, float* out, cudaStream_t s, KvInt8 q8 = {}, const float* gate_q = nullptr,
                   uint16_t* gated16 = nullptr, KvFar far_kv = {}) {
    DecSegs segs;
    segs.row0[1] = T;
    segs.kc[0] = (const __half*) kc;
    segs.vc[0] = (const __half*) vc;
    segs.q8[0] = q8;
    segs.far_kv[0] = far_kv;
    segs.r[0] = r;
    launch_segs<HD>(q, n_head, n_kv, segs, scratch, n_chunks, out, s, gate_q, gated16);
}

}  // namespace
}  // namespace basalt::kernels
