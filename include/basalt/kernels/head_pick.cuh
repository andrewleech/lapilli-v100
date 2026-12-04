// include/basalt/kernels/head_pick.cuh - (Lapilli, V100) the search of head_index.hpp's pick, device code only: a block's part of
// it and the merge by the last block to finish.  Each head's .cu wraps it in its kernel, which fills the activations: ROWS reads
// the head's rows (ggml's Q8_0 blocks in head_index.cu, another layout of the same values elsewhere), OUT writes the pick.
#pragma once

#include "basalt/kernels/dense_decode.cuh"
#include "basalt/kernels/dense_mmvq.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_index.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace basalt::kernels::hpick {
namespace {

constexpr int kChunkBytes = kDenseChunk + kDenseChunk / 32 * 2;   // dense_mmvq.cu's: 512 int8, then their 16 fp16 scales
constexpr int kNvBlock = 36;                                      // bytes of 64 NVFP4 values
constexpr int kThreads = 1024;                                    // a block's: 32 warps

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
// the better of two (value, id): the larger value, ties to the lower id
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }
__device__ __forceinline__ void warp_best(float& v, int& i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, i, o);
        if (better(ov, oi, v, i)) { v = ov; i = oi; }
    }
}

// the int8 (value times 2, as ggml's kvalues_fp4) of a code word's nibbles: .x its low nibbles, .y its high ones
__device__ __forceinline__ int2 fp4_int8(uint32_t q4) {
    constexpr uint32_t t0 = 0x03020100u, t1 = 0x0C080604u, t2 = 0xFDFEFF00u, t3 = 0xF4F8FAFCu;
    const uint32_t m = q4 & 0x77777777u, sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        tmp[i] = __byte_perm(__byte_perm(t0, t1, (m >> sh) & 0x7777u), __byte_perm(t2, t3, (m >> sh) & 0x7777u), (sel >> sh) & 0x7777u);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420), (int) __byte_perm(tmp[0], tmp[1], 0x7531));
}

// A block's shared memory: the activations (CH chunks, filled by the kernel), the centres' scores, the slots kept, the warps' bests.
template<int CH> constexpr int kTop = head_index_top(CH * kDenseChunk);
template<int CH>
struct alignas(16) Shared {
    uint8_t x[CH * kChunkBytes];
    float score[kHeadSlots];
    int slot[kTop<CH>];
    float v[32], e[32];
    int i[32];
};

// One block a group of kHeadSlots tiles, 32 warps, the activations in sh.x.  (1) warp w the centres of slots 4 w .. 4 w + 3:
// dense_mmvq's NVFP4 calls (k = lane + 32 i, the same floats added in the same order).  (2) the TOP best slots, ties to the
// lower.  (3) warp w the rows TOP w .. of those tiles' 32 TOP rows (but the ones of `recent`, when there is one: ix.recent,
// ix.recent_bits), and a kHeadHot / 32 of the head's first ones or of `recent`: dense_mmvq's Q8_0 calls.  (4) the block's best row and the sum of exp(score - best) go to part[block]; the last block merges
// them.  ROWS: at<CH>(id) a row, load(row, b, p) the words and the scale of quarter p of its block b of 32 values, words(part, p)
// their eight int8.  OUT(best score, sum of exp(score - best), id) writes the pick.
template<int CH, class ROWS, class OUT>
__device__ __forceinline__ void pick_block(Shared<CH>& sh, const uint8_t* __restrict__ centres, const int32_t* __restrict__ ids,
                                           const ROWS& head, int blocks, int hot, const int32_t* __restrict__ recent,
                                           const uint32_t* __restrict__ recent_bits, float* part, uint32_t* ticket, const OUT& out) {
    constexpr int kRows = kHeadSlots / 32, TOP = kTop<CH>, HOT = kHeadHot / 32, R3 = TOP + HOT;
    constexpr int kCentreBytes = CH * kDenseChunk / 64 * kNvBlock;
    static_assert(kHeadTile == 32, "a tile's rows over the 32 warps");
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const size_t slot0 = (size_t) blockIdx.x * kHeadSlots;

    float s[kRows];
    {
        const uint8_t* c0 = centres + (slot0 + (size_t) w * kRows) * kCentreBytes;
#pragma unroll
        for (int r = 0; r < kRows; ++r) s[r] = 0.0f;
#pragma unroll
        for (int i = 0; i < CH; ++i) {
            const int k = lane + 32 * i, sub = k & 3;
            const int4 q = *(const int4*) (sh.x + i * kChunkBytes + 16 * lane);
            const float d8 = __half2float(*(const __half*) (sh.x + i * kChunkBytes + kDenseChunk + 2 * (lane >> 1)));
            uint32_t w0[kRows], w1[kRows], d[kRows];
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const uint8_t* b = c0 + r * kCentreBytes + (k >> 2) * kNvBlock;
                d[r] = __ldg(b + sub);
                w0[r] = (uint32_t) __ldg((const int*) (b + 4 + 8 * sub));
                w1[r] = (uint32_t) __ldg((const int*) (b + 8 + 8 * sub));
            }
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const int2 a = fp4_int8(w0[r]), b = fp4_int8(w1[r]);
                int sum = DP4A(a.x, q.x, 0);
                sum = DP4A(a.y, q.z, sum);
                sum = DP4A(b.x, q.y, sum);
                sum = DP4A(b.y, q.w, sum);
                s[r] += d8 * nvfp4_scale_dev(d[r]) * (float) sum;
            }
        }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            s[r] = warp_sum(s[r]);
            if (__ldg(ids + (slot0 + (size_t) (w * kRows + r)) * kHeadTile) < 0) s[r] = -INFINITY;   // a tile without rows
            if (lane == r) sh.score[w * kRows + r] = s[r];
        }
    }
    __syncthreads();
    {   // a slot's rank: the slots above it
        static_assert(kHeadSlots == 128, "four slots a lane");
        float o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) o[q] = sh.score[4 * lane + q];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int slot = w * kRows + r;
            int rank = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) rank += __popc(__ballot_sync(0xffffffffu, better(o[q], 4 * lane + q, s[r], slot)));
            if (rank < TOP && lane == 0) sh.slot[rank] = slot;
        }
    }
    __syncthreads();

    float t[R3];
    int id[R3];
    {
        const uint8_t* rr[R3];
#pragma unroll
        for (int j = 0; j < R3; ++j) {
            if (j < TOP) {
                const int n = w * TOP + j;
                id[j] = __ldg(ids + (slot0 + (size_t) sh.slot[n >> 5]) * kHeadTile + (n & 31));
                if (recent_bits && id[j] >= 0 && (__ldg(recent_bits + (id[j] >> 5)) >> (id[j] & 31) & 1u)) id[j] = -1;
            } else {
                id[j] = (int) (blockIdx.x * 32 + w) * HOT + (j - TOP);
                if (id[j] >= hot) id[j] = recent && id[j] - hot < kHeadRecent ? __ldg(recent + (id[j] - hot)) : -1;
            }
            rr[j] = head.template at<CH>(max(id[j], 0));
            t[j] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 2 * CH; ++i) {
            const int k = lane + 32 * i, h = i & 1;
            const uint8_t* c = sh.x + (i >> 1) * kChunkBytes;
            const int2 q = *(const int2*) (c + 256 * h + 8 * lane);
            const float d8 = __half2float(*(const __half*) (c + kDenseChunk + 16 * h + 2 * (lane >> 2)));
            typename ROWS::Part a[R3];
#pragma unroll
            for (int j = 0; j < R3; ++j) a[j] = ROWS::load(rr[j], k >> 2, k & 3);
#pragma unroll
            for (int j = 0; j < R3; ++j) {
                const int2 v = ROWS::words(a[j], k & 3);
                int sum = DP4A(v.x, q.x, 0);
                sum = DP4A(v.y, q.y, sum);
                t[j] += a[j].d * d8 * (float) sum;
            }
        }
#pragma unroll
        for (int j = 0; j < R3; ++j) t[j] = warp_sum(t[j]);
    }
    float bv = -INFINITY, be = 0.0f;
    int bi = 0x7fffffff;
#pragma unroll
    for (int j = 0; j < R3; ++j)
        if (id[j] >= 0 && better(t[j], id[j], bv, bi)) { bv = t[j]; bi = id[j]; }
#pragma unroll
    for (int j = 0; j < R3; ++j)
        if (id[j] >= 0) be += expf(t[j] - bv);
    if (lane == 0) { sh.v[w] = bv; sh.i[w] = bi; sh.e[w] = be; }
    __syncthreads();
    if (w != 0) return;
    const float mv = sh.v[lane], me = sh.e[lane];
    bv = mv;
    bi = sh.i[lane];
    warp_best(bv, bi);
    be = warp_sum(mv == -INFINITY ? 0.0f : me * expf(mv - bv));
    uint32_t mine = 0;
    if (lane == 0) {
        volatile float* p = part + (size_t) blockIdx.x * 4;
        p[0] = bv;
        p[1] = __int_as_float(bi);
        p[2] = be;
        __threadfence();
        mine = atomicAdd(ticket, 1u);
    }
    if (__shfl_sync(0xffffffffu, mine, 0) != (uint32_t) (blocks - 1)) return;
    __threadfence();   // the last block: every part is in
    constexpr int kPer = (kHeadMaxBlocks + 31) / 32;
    float pv[kPer], pe[kPer];
    bv = -INFINITY;
    bi = 0x7fffffff;
#pragma unroll
    for (int n = 0; n < kPer; ++n) {
        const int e = lane + 32 * n;
        pv[n] = -INFINITY;
        pe[n] = 0.0f;
        if (e < blocks) {
            const volatile float* p = part + (size_t) e * 4;
            pv[n] = p[0];
            const int pi = __float_as_int(p[1]);
            pe[n] = p[2];
            if (better(pv[n], pi, bv, bi)) { bv = pv[n]; bi = pi; }
        }
    }
    warp_best(bv, bi);
    be = 0.0f;
#pragma unroll
    for (int n = 0; n < kPer; ++n)
        if (pv[n] != -INFINITY) be += pe[n] * expf(pv[n] - bv);
    be = warp_sum(be);
    if (lane == 0) {
        out(bv, be, bi);
        __threadfence();
        atomicExch(ticket, 0u);
    }
}

}  // namespace
}  // namespace basalt::kernels::hpick
