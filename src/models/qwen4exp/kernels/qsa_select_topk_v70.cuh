// src/models/qwen4exp/kernels/qsa_select_topk_v70.cuh - (Lapilli, V100) the register kernel and the wide one of qsa_select_topk.cuh over the
// complete blocks alone. The unfinished block is always selected and its cells are the last of the row, so it needs no key, no comparison and
// no weight: what is left is the K best of n_bid blocks of R cells, counted in blocks and in 32 bits. Identical ids. (A row's step record is
// qsa_step_fill's: its width without the unfinished block's cells is a multiple of R.)
//
// A V100 gives 1,024 threads 64 registers each. With the unfinished block among the 33 keys a thread holds, the register kernel spills 440 bytes
// a thread, twice what it did when that block was told by its score alone, and a prompt's batch of 256 queries took twice the time (0.25 ms
// against 0.12 at 16,384 cells); here nothing spills (0.06 ms). qsa_topk_parity times both (--exp qsa_topk_v70=0: Basalt's).
#pragma once

#include "qsa_select_common.cuh"
#include "qsa_select_topk.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// The row of query `qi`, or the identity when it sees no more cells than the selection holds (done then).
struct TopkRow {
    const float* score;   // of block 0
    int32_t* out;
    int blocks;           // the complete ones
    int keep;             // how many of them the selection keeps
};

__device__ __forceinline__ bool topk_row(const float* scores, const int32_t* steps, int64_t max_blocks, int64_t cap, int32_t* ids, TopkRow& r) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], width = st[kStepWidth], t = threadIdx.x;
    r.score = scores + qi * max_blocks;
    r.out = ids + qi * cap;
    r.blocks = st[kStepNBid];
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += TK_T) r.out[j] = j;
        return true;
    }
    const int tail = n_kv - r.blocks * R;   // the unfinished block's cells
    r.keep = (width - tail) / R;
    if (t < tail) r.out[width - tail + t] = r.blocks * R + t;
    return false;
}

// One radix pass's digit: the warps' histograms folded into warp 0's, then the largest digit whose blocks, with those above it, reach `keep`.
__device__ __forceinline__ void topk_pass_digit(int (*hist)[256], int& s_digit, int& s_above, int keep, int shift, uint32_t& prefix, int& above) {
    const int t = threadIdx.x;
    __syncthreads();
    if (t < 256) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < TK_T / 32; ++w) sum += hist[w][t];
        hist[0][t] = sum;
    }
    __syncthreads();
    if (t < 32) choose_topk_digit(hist[0], keep, above, s_digit, s_above);
    __syncthreads();
    prefix |= (uint32_t) s_digit << shift;
    above = s_above;
    __syncthreads();
}

// contexts up to 4 * 1024 * PER cells: each thread holds its blocks' keys
template <int PER>
__global__ void __launch_bounds__(TK_T) block_topk_v70_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                                              int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    TopkRow r;
    if (topk_row(scores, steps, max_blocks, cap, ids, r)) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int per = (r.blocks + TK_T - 1) / TK_T, b0 = t * per;       // <= PER (the caller checks)
    const int have = r.blocks - b0 < per ? r.blocks - b0 : per;       // this thread's blocks (none when <= 0)
    const float* mine = r.score + b0;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = j < have ? order_key(mine[j]) : 0u;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (j >= have) break;
            if ((key[j] & hi_mask) == prefix) atomicAdd(&hist[warp][(key[j] >> shift) & 255], 1);
        }
        topk_pass_digit(hist, s_digit, s_above, r.keep, shift, prefix, above);
    }
    const uint32_t thr = prefix;
    int over = 0, tied = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (j >= have) break;
        over += key[j] > thr;
        tied += key[j] == thr;
    }
    int total;
    int left = r.keep - above - block_excl_scan(tied, s_warp, total);   // the tied blocks that fit, lowest index first
    left = left < 0 ? 0 : left > tied ? tied : left;
    int32_t* dst = r.out + (int64_t) R * block_excl_scan(over + left, s_warp, total);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (j >= have) break;
        if (key[j] > thr || (key[j] == thr && left-- > 0)) {
            for (int c = 0; c < R; ++c) dst[c] = (b0 + j) * R + c;
            dst += R;
        }
    }
}

// past that, each key read from memory again on every pass (block_topk_wide_kernel's orders: thread t reads blocks t, t + 1024, ... for the
// histograms, and warp w emits the rows of 32 blocks from block w * 32 * per)
__global__ void __launch_bounds__(TK_T) block_topk_v70_wide_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps,
                                                                   int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_over[TK_T / 32], s_tied[TK_T / 32];
    __shared__ int s_digit, s_above;
    TopkRow r;
    if (topk_row(scores, steps, max_blocks, cap, ids, r)) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, nb = r.blocks;
    const int per = (nb + TK_T - 1) / TK_T;           // rows of 32 blocks per warp
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int b = t; b < nb; b += TK_T) {
            const uint32_t k = order_key(r.score[b]);
            if ((k & hi_mask) == prefix) atomicAdd(&hist[warp][(k >> shift) & 255], 1);
        }
        topk_pass_digit(hist, s_digit, s_above, r.keep, shift, prefix, above);
    }
    const uint32_t thr = prefix;
    const int fit = r.keep - above;                   // the tied blocks that fit, lowest index first
    const int w0 = warp * 32 * per, w1 = w0 + 32 * per < nb ? w0 + 32 * per : nb;
    int over = 0, tied = 0;
    for (int b = w0 + lane; b < w1; b += 32) {
        const uint32_t k = order_key(r.score[b]);
        over += k > thr;
        tied += k == thr;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        over += __shfl_xor_sync(0xffffffffu, over, o);
        tied += __shfl_xor_sync(0xffffffffu, tied, o);
    }
    if (lane == 0) { s_over[warp] = over; s_tied[warp] = tied; }
    __syncthreads();
    if (t == 0) {                                     // per warp: the selected blocks and the tied ones before it
        int sb = 0, tb = 0;
        for (int w = 0; w < TK_T / 32; ++w) {
            const int o = s_over[w], e = s_tied[w], room = fit - tb;
            s_over[w] = sb;
            s_tied[w] = tb;
            sb += o + (room < 0 ? 0 : room > e ? e : room);
            tb += e;
        }
    }
    __syncthreads();
    int run = s_over[warp], run_tied = s_tied[warp];
    for (int r0 = w0; r0 < w1; r0 += 32) {
        const int b = r0 + lane;
        const uint32_t k = b < nb ? order_key(r.score[b]) : 0u;
        const unsigned o = __ballot_sync(0xffffffffu, b < nb && k > thr), e = __ballot_sync(0xffffffffu, b < nb && k == thr);
        if ((o | e) == 0u) continue;                  // a row without a selected block
        const int room = fit - run_tied;
        const auto fitting = [&](unsigned lanes) { const int n = __popc(e & lanes); return room < 0 ? 0 : n < room ? n : room; };
        const unsigned before = (1u << lane) - 1u;
        if ((o >> lane & 1u) != 0u || ((e >> lane & 1u) != 0u && __popc(e & before) < room)) {
            int32_t* dst = r.out + (int64_t) R * (run + __popc(o & before) + fitting(before));
            for (int c = 0; c < R; ++c) dst[c] = b * R + c;
        }
        run += __popc(o) + fitting(0xffffffffu);
        run_tied += __popc(e);
    }
}

}  // namespace
}  // namespace basalt::kernels
