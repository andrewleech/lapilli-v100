// src/kernels/cuda/native_mmvq_multi.cuh - the traits and kernels of native_mmvq.cu for two to eight columns.
//
// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include "native_mmvq_q6k.cuh"
#include "native_mmvq_small.cuh"

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
namespace {

// ============================ ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by mmvq_multi_parity). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return q5_q8_dot_impl(r.vl, r.vh, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return q4_q8_dot_impl(r.v, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = DP4A(r.v[j].x, u0, sumi);
            sumi = DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` keeps the block pointer (their decode is a few integer ops) and `apply` is
// the unchanged small_q8_dot. Their per-column cost is small; the win above is for the K and IQ formats.
template<typename Weight, int Qi>
struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * WARP / Qi;
    __device__ static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W { const Weight* w; };
    __device__ static W load(const Block* __restrict__ w, int) { return W{w}; }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int k) { return small_q8_dot(r.w, x, k); }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
// BASALT_MULTI_EXACT (read once at start, Lapilli, V100): 0 takes the upstream layout for ncols > 1; unset or any
// other value keeps the exact layout. Tests still set it with native_mmvq_set_multi_exact.
static bool multi_exact_from_env() {
    const char* e = std::getenv("BASALT_MULTI_EXACT");
    return !(e != nullptr && e[0] == '0' && e[1] == 0);
}
bool g_multi_exact = multi_exact_from_env();   // the upstream layout is not the default

template<typename F, int NCOLS, int NW, int ROWS>
__device__ __forceinline__ void mmvq_multi_body(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                float* __restrict__ y, int n_in, int n_out, int bx) {
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / F::DIV;
    pdl_wait();
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<typename F, int NCOLS, int NW, int ROWS>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    mmvq_multi_body<F, NCOLS, NW, ROWS>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// Tiles of MAX_NCOLS columns side by side (blockIdx.y: tile): each tile is native_mmvq_multi_kernel's exact layout on
// its columns, so every column keeps a single-column call's bits; ROWS rows a block read each column once per block.
template<typename F, int ROWS>
__launch_bounds__(WARPS * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_tiles_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    const std::size_t tile = blockIdx.y;
    mmvq_multi_body<F, MAX_NCOLS, WARPS, ROWS>(w, x + tile * MAX_NCOLS * (n_in / Q8K), y + tile * MAX_NCOLS * n_out,
                                               n_in, n_out, int(blockIdx.x));
}

template<typename F, int NCOLS>
__launch_bounds__(WARPS * WARP, 4)   // native_mmvq_multi_kernel's bound at one row a block
__global__ void native_mmvq_multi_seg_kernel(const typename F::Block* __restrict__ w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    mmvq_multi_body<F, NCOLS, WARPS, 1>(w + std::size_t(p.row0) * (n_in / F::DIV), p.x, p.y, n_in, p.n_out, p.bx);
}

// ---------------------------------------------------------------- V100 (Lapilli): Q5_K columns, R rows a warp
// BASALT_MULTI_V70=R (read once; 1, 2 or 4 rows a warp; auto: on for compute capability 7.x, 4 rows a warp from 5 columns
// and 2 below, the fastest measured on V100; unset or 0: off, the default; native_mmvq_set_multi_v70 sets it for tests):
// Q5_K calls with ncols > 1 take native_q5_k_multi_v70_kernel. On V100 the layouts above are bound by the activation
// reads, not by the weights: each thread reads its slot's q8_1 words again for every row and every column (36 words for
// 8 weight words at 6 columns). Here a warp takes R rows and walks their slots once: a slot's words for the NCOLS
// columns (two q8_1 blocks each: 4 words and 2 scales, the ones Q5KTraits::apply reads) go into registers once and serve
// the R rows. Same products and scales as Q5KTraits; the sums are grouped by lane (32 per row and column) then warp_sum,
// so not bitwise a single-column call's: float rounding only. Off by default: with it, a row's result depends on how many
// columns its call holds (dec_gdn_parity and q5k_head_parity check that a column is the same at every width), so a
// drafter's verify window could change the text. One model turns it on at load (native_mmvq_default_multi_v70):
// its text already depends on where its experts live, and the layout writes its code ~7 % faster with the drafter.
int g_multi_v70 = [] {   // 0: off (the default); -1: the device decides (on for compute capability 7.x)
    const char* e = std::getenv("BASALT_MULTI_V70");
    if (e == nullptr || *e == 0) return 0;
    if (e[0] == 'a' && e[1] == 'u' && e[2] == 't' && e[3] == 'o' && e[4] == 0) return -1;
    const int r = std::atoi(e);
    return (r == 1 || r == 2 || r == 4) ? r : 0;
}();

// The rows a warp for an NCOLS-column call on the current device, or 0 for the other layouts.
template<int NCOLS>
int multi_v70_rows() {
    if (g_multi_v70 >= 0) return g_multi_v70;
    static int major[64] = {};   // per device, 0 = not read yet, -1 = unreadable
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    if (major[dev] == 0 && cudaDeviceGetAttribute(&major[dev], cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        major[dev] = -1;
    }
    return major[dev] == 7 ? (NCOLS >= 5 ? 4 : 2) : 0;
}
constexpr int kV70Warps = 4;   // warps a block

template<int NCOLS, int R>
__launch_bounds__(kV70Warps * WARP)
__global__ void native_q5_k_multi_v70_kernel(const Q5KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                             float* __restrict__ y, int n_in, int n_out) {
    constexpr int SPB = QI / VDR;                      // slots a block: Q5KTraits::T
    const int lane = int(threadIdx.x);
    const int row0 = (int(blockIdx.x) * kV70Warps + int(threadIdx.y)) * R;
    pdl_wait();
    if (row0 >= n_out) return;
    const int bpr = n_in / QK;                         // Q5_K blocks a row
    const int x_stride = n_in / Q8K;                   // q8_1 blocks a column
    const int slots = bpr * SPB;
    float acc[R][NCOLS] = {};
    for (int s = lane; s < slots; s += WARP) {
        const int kbx = s / SPB;
        const int iqs = VDR * (s % SPB);               // Q5KTraits::kqs
        const int bq8_offset = 2 * ((iqs / 2) / 4);    // Q5KTraits::load's
        // q5_q8_dot_impl split by what each part reads: the activations' words, scales and byte sums (its dot2, the
        // min term's) once a slot for every column; the weights' 5-bit values and scale bytes once a row; the dp4a
        // products and the sums per row and column
        int u[NCOLS][4];
        float d8[NCOLS][2], d8s[NCOLS][2];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {              // Q5KTraits::apply's reads
                const Q81Block* b = x + std::size_t(j) * x_stride + kbx * (QK / Q8K) + bq8_offset + i;
                d8[j][i] = __low2float(b->ds);
                const int* q8 = reinterpret_cast<const int*>(b->qs) + ((iqs / 2) % 4);
                u[j][2 * i] = q8[0];
                u[j][2 * i + 1] = q8[4];
                d8s[j][i] = d8[j][i] * (float) DP4A(0x01010101, u[j][2 * i], DP4A(0x01010101, u[j][2 * i + 1], 0));
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, n_out - 1);  // a short last warp reads a valid row and stores nothing
            const Q5KTraits::W wv = Q5KTraits::load(w + std::size_t(row) * bpr + kbx, iqs);
            const uint32_t scm = pack_scale_min(wv.aux);
            int v[2][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                v[i][0] = ((wv.vl[0] >> (4 * i)) & 0x0f0f0f0f) | (((wv.vh[0] >> i) << 4) & 0x10101010);
                v[i][1] = ((wv.vl[1] >> (4 * i)) & 0x0f0f0f0f) | (((wv.vh[1] >> i) << 4) & 0x10101010);
            }
            const int sc0 = (int) packed_byte(scm, 0), sc1 = (int) packed_byte(scm, 1);
            const float m0 = (float) packed_byte(scm, 2), m1 = (float) packed_byte(scm, 3);
            const float2 dm = __half22float2(wv.dm);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const int dot0 = DP4A(v[0][0], u[j][0], DP4A(v[0][1], u[j][1], 0));
                const int dot1 = DP4A(v[1][0], u[j][2], DP4A(v[1][1], u[j][3], 0));
                const float sd = d8[j][0] * (float) (dot0 * sc0) + d8[j][1] * (float) (dot1 * sc1);
                const float sm = d8s[j][0] * m0 + d8s[j][1] * m1;
                acc[r][j] += dm.x * sd - dm.y * sm;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = warp_sum(acc[r][j]);
            if (lane == 0 && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = v;
        }
    }
}

// The same V100 layout for Q8_0 (SmallTraits<Q80Block, 8>): 4 slots a 32-value block, each 2 weight words and the
// block's scale; a slot's 2 activation words and scale for every column read once for the R rows. Products and scales
// as small_q8_dot (d0 * d1 * sumi), sums grouped by lane then warp_sum: float rounding only.
template<int NCOLS, int R>
__launch_bounds__(kV70Warps * WARP)
__global__ void native_q80_multi_v70_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                            float* __restrict__ y, int n_in, int n_out) {
    constexpr int SPB = 4;                             // SmallTraits<Q80Block, 8>::T
    const int lane = int(threadIdx.x);
    const int row0 = (int(blockIdx.x) * kV70Warps + int(threadIdx.y)) * R;
    pdl_wait();
    if (row0 >= n_out) return;
    const int bpr = n_in / 32;                         // Q8_0 blocks a row (and q8_1 blocks a column)
    const int slots = bpr * SPB;
    float acc[R][NCOLS] = {};
    for (int s = lane; s < slots; s += WARP) {
        const int kbx = s / SPB;
        const int iqs = 2 * (s % SPB);                 // SmallTraits::kqs
        int u[NCOLS][2];
        float d1[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* b = x + std::size_t(j) * bpr + kbx;
            u[j][0] = reinterpret_cast<const int*>(b->qs)[iqs];
            u[j][1] = reinterpret_cast<const int*>(b->qs)[iqs + 1];
            d1[j] = __low2float(b->ds);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, n_out - 1);  // a short last warp reads a valid row and stores nothing
            const Q80Block* wb = w + std::size_t(row) * bpr + kbx;
            const int v0 = load_int_b2(wb->qs, iqs), v1 = load_int_b2(wb->qs, iqs + 1);
            const float d0 = wb->d;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[r][j] += d0 * d1[j] * float(DP4A(v1, u[j][1], DP4A(v0, u[j][0], 0)));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float v = warp_sum(acc[r][j]);
            if (lane == 0 && row0 + r < n_out) y[std::size_t(j) * n_out + row0 + r] = v;
        }
    }
}

template<int NCOLS>
void launch_q80_multi_v70(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int rows, cudaStream_t s) {
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, kV70Warps);
    const auto blocks = [&](int r) { return dim3(unsigned((n_out + kV70Warps * r - 1) / (kV70Warps * r))); };
    if (rows == 4) launch_pdl(native_q80_multi_v70_kernel<NCOLS, 4>, blocks(4), threads, 0, s, w, x, y, n_in, n_out);
    else if (rows == 2) launch_pdl(native_q80_multi_v70_kernel<NCOLS, 2>, blocks(2), threads, 0, s, w, x, y, n_in, n_out);
    else launch_pdl(native_q80_multi_v70_kernel<NCOLS, 1>, blocks(1), threads, 0, s, w, x, y, n_in, n_out);
}

template<int NCOLS>
void launch_q5_k_multi_v70(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int rows, cudaStream_t s) {
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, kV70Warps);
    const auto blocks = [&](int r) { return dim3(unsigned((n_out + kV70Warps * r - 1) / (kV70Warps * r))); };
    if (rows == 4) launch_pdl(native_q5_k_multi_v70_kernel<NCOLS, 4>, blocks(4), threads, 0, s, w, x, y, n_in, n_out);
    else if (rows == 2) launch_pdl(native_q5_k_multi_v70_kernel<NCOLS, 2>, blocks(2), threads, 0, s, w, x, y, n_in, n_out);
    else launch_pdl(native_q5_k_multi_v70_kernel<NCOLS, 1>, blocks(1), threads, 0, s, w, x, y, n_in, n_out);
}

}  // namespace
}  // namespace basalt::kernels
