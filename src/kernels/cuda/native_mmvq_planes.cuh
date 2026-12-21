// src/kernels/cuda/native_mmvq_planes.cuh - the Q8_0 planes and int8 rows kernels of native_mmvq.cu with their
// launches.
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

#include "native_mmvq_small.cuh"

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {

// ============================ Q8_0 in planes (aligned codes [rows][n_in], fp16 scales [rows][n_in/32]) ============================

namespace {

struct Q8Planes {
    const int8_t* codes;
    const half* scales;       // per 32 values of a row, or
    const float* row_scales;  // one per row (the int8-row form: every block's d_w is 1, the sum times the row's scale)
};
// a launch's matrices: segment i's rows are rows of w[i] (the segments of one matrix name it in each)
struct Q8PlanesSegs {
    Q8Planes w[3];
};
__device__ __forceinline__ Q8Planes seg_planes(const Q8PlanesSegs& m, const SegArgs& a, int b) {
    return b < a.end[0] ? m.w[0] : b < a.end[1] ? m.w[1] : m.w[2];
}
// one matrix for every segment: the kernel reads it straight from its parameters
__device__ __forceinline__ Q8Planes seg_planes(const Q8Planes& w, const SegArgs&, int) { return w; }


// Q8_0 planes times Q8_1 columns in one fixed order at every column count: y[col][row] is (c0 + c1) + (c2 + c3), chain c
// the blocks kbx = c, c + 4, .. in order of acc = fmaf(d_w * d_x, float(dot), acc) from 0, dot the block's exact 32-value
// integer dot (then the softcap). Any kernel that computes those operands gives the same bits, so a column's result
// never depends on the columns beside it, and one column (a single stream) and a batch agree. Up to 3 columns: a warp a
// row, 4 lanes a block (dp4a, then a butterfly: the integer dot is exact in any order), 8 blocks a step. More: a block of
// 64 rows x 64 columns on int8 tensor cores (one mma.m16n8k32 a block per 16 x 8 tile), K staged through shared memory
// 4 blocks (one of each chain) a step. K a multiple of 256.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void qc_mma(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ void qc_copy16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void qc_copy8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
// four 8 x 16-byte matrices of shared memory, lane L naming row L % 8 of matrix L / 8: an m16n8k32 int8 A fragment
__device__ __forceinline__ void qc_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"((unsigned) __cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void qc_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void qc_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
#endif
__device__ __forceinline__ float qc_out(float v, float softcap) { return softcap > 0.0f ? softcap * tanhf(v * (1.0f / softcap)) : v; }

// steps in flight: a narrow block computes little a step, so it keeps more of K coming; a wide one two (two blocks an SM)
template<int CT, int CG> constexpr int kQcStages = CT * CG <= 2 ? 8 : 2;
constexpr int kQcStride = 144;   // a column's or a row's 4 blocks a step (144 / 128 bytes) in a 144-byte line: 36 words, so
                                 // the 8 lines of a fragment start 4 banks apart
// a block: RW row tiles of 16 rows times CG column groups of 8 CT columns, a warp each MT row tiles of a column group
// (a column's activations read once for MT tiles)
template<int CT, int CG, int RW> constexpr int kQcStageBytes = (8 * CT * CG + 16 * RW) * kQcStride + 16 * RW * 8;
// past the stages: the current step's scales as floats, the columns' [4][8 CT CG] then the rows' [16 RW][4] (converted once
// a step, not once a fragment)
template<int CT, int CG, int RW> constexpr int kQcSmemBytes = kQcStages<CT, CG> * kQcStageBytes<CT, CG, RW> + 4 * (8 * CT * CG + 16 * RW) * 4;

template<int CT, int CG, int RW, int MT, class W>   // W: Q8Planes or Q8PlanesSegs
__global__ void __launch_bounds__(32 * CG * RW / MT) native_q8p_chain_kernel(W ws, SegArgs a, int n_in, int ncols, float softcap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NS = kQcStages<CT, CG>, ROWS = 16 * RW, COLS = 8 * CT * CG, SB = kQcStageBytes<CT, CG, RW>, NT = 32 * CG * RW / MT;
    extern __shared__ __align__(128) uint8_t qc_smem[];
    const SegPick p = seg_pick(a, int(blockIdx.y));
    const Q8Planes w = seg_planes(ws, a, int(blockIdx.y));
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int nb = n_in / 32, steps = nb / 4;
    const int c0 = int(blockIdx.x) * COLS, nc = min(COLS, ncols - c0);
    const int row0 = p.bx * ROWS;
    const uint8_t* xb = reinterpret_cast<const uint8_t*>(p.x + (size_t) c0 * nb);
    // a step: each column's 4 blocks (9 pieces of 16 bytes), each row's 4 blocks of codes (8 pieces) and scales (8 bytes);
    // piece i of a step is thread i % NT's; the rows' sources sit in shared memory and the columns' piece offsets in
    // registers, so a step's requests do no index arithmetic
    __shared__ const int8_t* s_wrow[ROWS];
    for (int i = tid; i < ROWS; i += NT) s_wrow[i] = w.codes + (size_t) (p.row0 + min(row0 + i, p.n_out - 1)) * n_in;
    __syncthreads();
    constexpr int AP = (9 * COLS + NT - 1) / NT, WPC = (8 * ROWS + NT - 1) / NT;
    int aoff[AP], adst[AP];   // a column piece's source offset (-1: none) and slot offset
#pragma unroll
    for (int k = 0; k < AP; ++k) {
        const int i = tid + k * NT, c = i / 9, part = i - 9 * c;
        aoff[k] = c < nc ? c * nb * 36 + part * 16 : -1;
        adst[k] = c * kQcStride + part * 16;
    }
    const half* const ssrc = w.scales + (w.row_scales != nullptr ? 0 : (size_t) (p.row0 + min(row0 + tid, p.n_out - 1)) * nb);
    const auto request = [&](int st, int slot, bool acts) {
        uint8_t* sm = qc_smem + slot * SB;
        if (acts) {
#pragma unroll
            for (int k = 0; k < AP; ++k)
                if (aoff[k] >= 0) qc_copy16(sm + adst[k], xb + aoff[k] + 144 * st);
        } else {
#pragma unroll
            for (int k = 0; k < WPC; ++k) {
                const int i = tid + k * NT;
                if (8 * ROWS % NT == 0 || i < 8 * ROWS)
                    qc_copy16(sm + COLS * kQcStride + (i >> 3) * kQcStride + (i & 7) * 16, s_wrow[i >> 3] + 128 * st + (i & 7) * 16);
            }
            if (tid < ROWS && w.row_scales == nullptr) qc_copy8(sm + (COLS + ROWS) * kQcStride + tid * 8, ssrc + 4 * st);
        }
    };
    for (int j = 0; j < NS && j < steps; ++j) request(j, j, false);
    pdl_launch_dependents();
    pdl_wait();
    for (int j = 0; j < NS; ++j) {
        if (j < steps) request(j, j, true);
        qc_commit();
    }
    const int rt = wp % (RW / MT), ch = wp / (RW / MT);   // row tiles MT rt .. MT rt + MT - 1
    float acc[4][MT][CT][4] = {};   // [chain]
    float* const dxf = reinterpret_cast<float*>(qc_smem + NS * SB);   // [kb][column]
    float* const dwf = dxf + 4 * COLS;                                // [row][kb]
    for (int st = 0; st < steps; ++st) {
        const uint8_t* sm = qc_smem + (st % NS) * SB;
        qc_wait<NS - 1>();
        __syncthreads();
        const uint8_t* xs = sm;
        const uint8_t* wsm = sm + COLS * kQcStride;
        const half* scs = reinterpret_cast<const half*>(sm + (COLS + ROWS) * kQcStride);
        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c = i >> 2, kb = i & 3;
            dxf[kb * COLS + c] = __low2float(*reinterpret_cast<const half2*>(xs + c * kQcStride + kb * 36));
        }
        if (w.row_scales != nullptr)
            for (int i = tid; i < 4 * ROWS; i += NT) dwf[i] = 1.0f;
        else
            for (int i = tid; i < 4 * ROWS; i += NT) dwf[i] = __half2float(scs[i]);
        __syncthreads();
        // the rows' 4 scales of the step in one 16-byte read each; the codes by ldmatrix (matrices: rows 0-7 and 8-15 of
        // the tile, bytes 0-15 then 16-31 of the block: a0, a1, a2, a3)
        float4 sga[MT], sgb[MT];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            sga[mi] = *reinterpret_cast<const float4*>(dwf + (16 * (MT * rt + mi) + g) * 4);
            sgb[mi] = *reinterpret_cast<const float4*>(dwf + (16 * (MT * rt + mi) + g + 8) * 4);
        }
        const uint8_t* wl = wsm + (16 * MT * rt + (lane & 7) + ((lane >> 3) & 1) * 8) * kQcStride + (lane >> 4) * 16;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0[MT], a1[MT], a2[MT], a3[MT];
            float da[MT], db[MT];
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                qc_ldsm_x4(a0[mi], a1[mi], a2[mi], a3[mi], wl + mi * 16 * kQcStride + kb * 32);
                da[mi] = reinterpret_cast<const float*>(&sga[mi])[kb];
                db[mi] = reinterpret_cast<const float*>(&sgb[mi])[kb];
            }
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * CT * ch + 8 * ct;
                const uint8_t* xg = xs + (cb + g) * kQcStride + kb * 36 + 4 + 4 * t;   // a Q81Block: half2 ds, then 32 values
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xg), b1 = *reinterpret_cast<const uint32_t*>(xg + 16);
                const float2 dx = *reinterpret_cast<const float2*>(dxf + kb * COLS + cb + 2 * t);
                const float dx0 = dx.x, dx1 = dx.y;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    int d[4];
                    qc_mma(d, a0[mi], a1[mi], a2[mi], a3[mi], b0, b1);
                    acc[kb][mi][ct][0] = fmaf(__fmul_rn(da[mi], dx0), float(d[0]), acc[kb][mi][ct][0]);
                    acc[kb][mi][ct][1] = fmaf(__fmul_rn(da[mi], dx1), float(d[1]), acc[kb][mi][ct][1]);
                    acc[kb][mi][ct][2] = fmaf(__fmul_rn(db[mi], dx0), float(d[2]), acc[kb][mi][ct][2]);
                    acc[kb][mi][ct][3] = fmaf(__fmul_rn(db[mi], dx1), float(d[3]), acc[kb][mi][ct][3]);
                }
            }
        }
        __syncthreads();
        if (st + NS < steps) {
            request(st + NS, st % NS, false);
            request(st + NS, st % NS, true);
        }
        qc_commit();
    }
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
    for (int ct = 0; ct < CT; ++ct)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = row0 + 16 * (MT * rt + mi) + g + 8 * (q >> 1), col = 8 * CT * ch + 8 * ct + 2 * t + (q & 1);
            if (row < p.n_out && col < nc) {
                const float v = __fadd_rn(__fadd_rn(acc[0][mi][ct][q], acc[1][mi][ct][q]), __fadd_rn(acc[2][mi][ct][q], acc[3][mi][ct][q]));
                p.y[(size_t) (c0 + col) * p.n_out + row] =
                    w.row_scales != nullptr ? __fmul_rn(v, w.row_scales[p.row0 + row]) : qc_out(v, softcap);
            }
        }
#elif defined(__CUDA_ARCH__)
    __trap();
#endif
}

// (Lapilli, V100) the most columns one launch of the dp4a kernel takes on a card without int8 MMA
constexpr int kGemvColsV70 = 8;

// The segments' (up to 3) rows for ncols columns, in the order above
// up to 3 columns: a warp a row (4 a block), lane group i (4 lanes, 8 bytes of a block each) the block kb0 + i of each
// 8, so groups i and i + 4 hold chain i % 4's two blocks of the step, added in order by group i
// (Lapilli) RS: the int8-row form (Q8Planes::row_scales), a kernel of its own: the planes' loop holds no test of it
template<int NC, bool RS = false>
__global__ void __launch_bounds__(128) native_q8p_chain_gemv_kernel(Q8Planes w, SegArgs a, int n_in, float softcap) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    const int lane = threadIdx.x & 31, gi = lane >> 2, q = lane & 3;
    const int row = p.bx * 4 + int(threadIdx.x >> 5);
    const int nb = n_in / 32;
    const bool valid = row < p.n_out;
    const int r = p.row0 + (valid ? row : p.n_out - 1);
    const int2* wc = reinterpret_cast<const int2*>(w.codes + (size_t) r * n_in) + q;
    const half* ws = w.scales + (RS ? 0 : (size_t) r * nb);
    const float wrow = RS ? __ldg(w.row_scales + r) : 0.0f;   // applied to the sum
    pdl_launch_dependents();
    pdl_wait();
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 2
    for (int kb0 = 0; kb0 < nb; kb0 += 8) {
        const int kbx = kb0 + gi;
        const int2 wq = basalt::volta::ldg_weight(wc + 4 * kbx);
        const float dw = RS ? 1.0f : __half2float(basalt::volta::ldg_weight(ws + kbx));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block* xb = p.x + (size_t) c * nb + kbx;
            const int* u = reinterpret_cast<const int*>(xb->qs) + 2 * q;
            int v = DP4A(wq.x, u[0], DP4A(wq.y, u[1], 0));
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            const float sc = __fmul_rn(dw, __low2float(xb->ds));
            const int v_hi = __shfl_down_sync(0xffffffffu, v, 16);
            const float sc_hi = __shfl_down_sync(0xffffffffu, sc, 16);
            acc[c] = fmaf(sc_hi, float(v_hi), fmaf(sc, float(v), acc[c]));
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // lanes 4 i hold chain i: (c0 + c1) + (c2 + c3)
        const float a1 = __shfl_down_sync(0xffffffffu, acc[c], 4);
        const float s01 = __fadd_rn(acc[c], a1);   // at lane 0: c0 + c1, at lane 8: c2 + c3
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 8);
        if (valid && lane == 0)
            p.y[(size_t) c * p.n_out + row] =
                RS ? __fmul_rn(__fadd_rn(s01, s23), wrow) : qc_out(__fadd_rn(s01, s23), softcap);
    }
}

// The int8-row form up to 3 columns, up to 3 matrices of one input in one launch: the planes' chain above (d_w 1,
// then the sum times the row's scale), a warp a row streaming it 16 bytes a lane - lane pair i the block i of each 16,
// so lanes 8 j + 2 c hold chain c's four blocks of the step (added in order by lane c). The steps' loads of a batch go
// out before any arithmetic, the first batch before the grid dependency wait (the weights do not depend on it).
struct I8Mats {
    const int8_t* w[3];
    const float* s[3];
    float* y[3];
    int n_out[3];
    int end[3];   // a matrix's last block + 1, cumulative
};
__device__ __forceinline__ uint4 i8_stream16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return basalt::volta::ldg_weight(static_cast<const uint4*>(p));   // (Lapilli, V100) the hint its loads have
#else
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
#endif
}
// SW: the input is silu(gate) * up, quantized by each block into its shared memory after the grid dependency wait
// with native_swiglu_quantize_q8_1_kernel's arithmetic (a warp a block), so its q8_1 has that kernel's bits
template<int NC, bool SW = false>
// x, gate and up are the launch before's outputs: no __restrict__, so none of their loads moves above pdl_wait
__global__ void __launch_bounds__(128) native_i8row_gemv_kernel(I8Mats m, const Q81Block* x, int n_in, const float* gate,
                                                                const float* up) {
    extern __shared__ Q81Block i8row_xs[];
    const int bx = int(blockIdx.x), k = bx < m.end[0] ? 0 : bx < m.end[1] ? 1 : 2;
    const int lane = threadIdx.x & 31, row = (bx - (k == 0 ? 0 : m.end[k - 1])) * 4 + int(threadIdx.x >> 5);
    const int n_out = m.n_out[k], nb = n_in / 32, steps = n_in / 512;
    const bool valid = row < n_out;
    const int r = valid ? row : n_out - 1;
    const uint8_t* wr = reinterpret_cast<const uint8_t*>(m.w[k] + (size_t) r * n_in) + 16 * lane;
    const int b = lane >> 1, h = lane & 1, src = 2 * (lane & 3);
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    constexpr int B = 8;
    for (int s0 = 0; s0 < steps; s0 += B) {
        uint4 wq[B];
#pragma unroll
        for (int i = 0; i < B; ++i)
            if (s0 + i < steps) wq[i] = i8_stream16(wr + (size_t) (s0 + i) * 512);
        if (s0 == 0) {
            pdl_launch_dependents();
            pdl_wait();
            if constexpr (SW) {
                // four of a warp's blocks at a time, their gate and up loads all in flight before the first reduction
                constexpr int U = 4;
                for (int j0 = int(threadIdx.x >> 5); j0 < NC * nb; j0 += 4 * U) {
                    float gv[U], uv[U];
#pragma unroll
                    for (int t = 0; t < U; ++t) {
                        const int j = j0 + 4 * t;
                        if (j < NC * nb) {
                            gv[t] = gate[j * 32 + lane];
                            uv[t] = up[j * 32 + lane];
                        }
                    }
#pragma unroll
                    for (int t = 0; t < U; ++t) {
                        const int j = j0 + 4 * t;
                        if (j < NC * nb) {
                            const float gi = gv[t];
                            const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), uv[t]);
                            const float amax = warp_max(fabsf(xi));
                            const float sum = warp_sum(xi);
                            const float d = q8_1_finite(amax / 127.0f);
                            i8row_xs[j].qs[lane] = q8_1_quant(xi, d, amax);
                            if (lane == 0) i8row_xs[j].ds = q8_1_ds(d, sum);
                        }
                    }
                }
                __syncthreads();
                x = i8row_xs;
            }
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            if (s0 + i >= steps) break;
            const int kb = (s0 + i) * 16 + b;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const Q81Block* xb = x + (size_t) c * nb + kb;
                const int* u = reinterpret_cast<const int*>(xb->qs) + 4 * h;
                int v = DP4A(int(wq[i].x), u[0], DP4A(int(wq[i].y), u[1], DP4A(int(wq[i].z), u[2], DP4A(int(wq[i].w), u[3], 0))));
                v += __shfl_xor_sync(0xffffffffu, v, 1);
                const float dx = __low2float(xb->ds);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int vj = __shfl_sync(0xffffffffu, v, src + 8 * j);
                    const float dj = __shfl_sync(0xffffffffu, dx, src + 8 * j);
                    acc[c] = fmaf(dj, float(vj), acc[c]);
                }
            }
        }
    }
    const float sc = valid ? __ldg(m.s[k] + row) : 0.0f;
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // lane i holds chain i: (c0 + c1) + (c2 + c3)
        const float s01 = __fadd_rn(acc[c], __shfl_down_sync(0xffffffffu, acc[c], 1));
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 2);
        if (valid && lane == 0) m.y[k][(size_t) c * n_out + row] = __fmul_rn(__fadd_rn(s01, s23), sc);
    }
}

// (Lapilli, V100) native_q8p_chain_gemv_kernel's sums (the same four fp32 chains of the blocks' exact integer dots, the same
// bits) with the work laid out for a card without int8 MMA: a warp 8 rows, lane 4 r + i row r's chain i, a whole block of 32
// values (two 16-byte loads; the four lanes of a row read one 128-byte line of codes), so a block's integer sum needs no
// shuffle; the columns' activations once a block of threads in shared memory, a step's four blocks side by side (the rows of a
// warp read the same words, the chains neighbouring ones), and the next step's weights loaded ahead.  As many rows a block as
// leave a launch of a few thousand rows about two blocks an SM (kQ8pWarps x 8).
// gemv: 4 lanes a block of 8 bytes each, two shuffles to sum it and two more for the chain's second block, every column's
// activations read by every row from the q8_1 blocks (36 bytes apart): 61 us for a projection of 10 MB at 8
// columns, where the memory reads them in 11.
constexpr int kQ8pWarps = 4, kQ8pAhead = 4;
constexpr size_t q8p_smem(int nc, int n_in) { return (size_t) nc * (size_t) (n_in + n_in / 32 * 4); }
template<int NC>
__global__ void __launch_bounds__(kQ8pWarps * 32) native_q8p_v70_kernel(Q8Planes w, SegArgs a, int n_in, float softcap) {
    extern __shared__ __align__(16) char smem[];
    const SegPick p = seg_pick(a, int(blockIdx.x));
    const int tid = threadIdx.x, lane = tid & 31, ch = lane & 3;
    const int nb = n_in / 32, steps = nb / 4;
    int4* const xs = reinterpret_cast<int4*>(smem);                                    // [steps][NC][4 chains][32 bytes]
    float* const xd = reinterpret_cast<float*>(smem + (size_t) NC * (size_t) n_in);    // [steps][NC][4 chains]
    {
        uint32_t* const xw = reinterpret_cast<uint32_t*>(xs);
        const int words = nb * 9;   // a column: q8_1 blocks of 9 words, contiguous
        for (int i = tid; i < words; i += kQ8pWarps * 32) {
            const int b = i / 9, k = i - 9 * b, at = (b >> 2) * NC * 4 + (b & 3);
            uint32_t v[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) v[c] = __ldg(reinterpret_cast<const uint32_t*>(p.x + (size_t) c * nb) + i);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                if (k == 0) xd[at + 4 * c] = __half2float(__ushort_as_half((unsigned short) (v[c] & 0xffffu)));   // ds.x
                else xw[(at + 4 * c) * 8 + k - 1] = v[c];
            }
        }
    }
    const int row = p.bx * (kQ8pWarps * 8) + (tid >> 5) * 8 + (lane >> 2);
    const bool valid = row < p.n_out;
    const int r = p.row0 + (valid ? row : p.n_out - 1);
    const int4* wc = reinterpret_cast<const int4*>(w.codes + (size_t) r * n_in) + 2 * ch;   // a step: 8 of them
    const half* ws = w.scales + (size_t) r * nb + ch;                                       // a step: 4
    pdl_launch_dependents();
    pdl_wait();
    // the weights of kQ8pAhead steps on their way at any time (a step's loads wait for the memory, its sums take a tenth of it)
    int4 q0[kQ8pAhead], q1[kQ8pAhead];
    half qd[kQ8pAhead];
#pragma unroll
    for (int j = 0; j < kQ8pAhead; ++j) {
        const int tj = min(j, steps - 1);
        q0[j] = basalt::volta::ldg_weight(wc + 8 * tj);
        q1[j] = basalt::volta::ldg_weight(wc + 8 * tj + 1);
        qd[j] = basalt::volta::ldg_weight(ws + 4 * tj);
    }
    __syncthreads();   // the activations are staged
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 1
    for (int t0 = 0; t0 < steps; t0 += kQ8pAhead) {
#pragma unroll
        for (int j = 0; j < kQ8pAhead; ++j) {
            const int t = t0 + j;
            if (t >= steps) break;
            const int4 w0 = q0[j], w1 = q1[j];
            const float dw = __half2float(qd[j]);
            const int tn = min(t + kQ8pAhead, steps - 1);   // the last steps load the last one again: no branch
            q0[j] = basalt::volta::ldg_weight(wc + 8 * tn);
            q1[j] = basalt::volta::ldg_weight(wc + 8 * tn + 1);
            qd[j] = basalt::volta::ldg_weight(ws + 4 * tn);
            const int4* xl = xs + (size_t) (t * NC * 4 + ch) * 2;
            const float* dl = xd + t * NC * 4 + ch;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 x0 = xl[8 * c], x1 = xl[8 * c + 1];
                int v = DP4A(w0.x, x0.x, 0);
                v = DP4A(w0.y, x0.y, v);
                v = DP4A(w0.z, x0.z, v);
                v = DP4A(w0.w, x0.w, v);
                v = DP4A(w1.x, x1.x, v);
                v = DP4A(w1.y, x1.y, v);
                v = DP4A(w1.z, x1.z, v);
                v = DP4A(w1.w, x1.w, v);
                acc[c] = fmaf(__fmul_rn(dw, dl[4 * c]), float(v), acc[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // (c0 + c1) + (c2 + c3), at the row's lane 0
        const float s01 = __fadd_rn(acc[c], __shfl_down_sync(0xffffffffu, acc[c], 1));
        const float s23 = __shfl_down_sync(0xffffffffu, s01, 2);
        if (valid && ch == 0) p.y[(size_t) c * p.n_out + row] = qc_out(__fadd_rn(s01, s23), softcap);
    }
}
// BASALT_Q8P_V70=0 (read once): the kernel above is not used (an A/B on the same binary); native_q8p_v70_set for the tests.
std::atomic<int> q8p_v70_mode{-1};
bool q8p_v70_on() {
    int m = q8p_v70_mode.load(std::memory_order_relaxed);
    if (m < 0) {
        const char* e = std::getenv("BASALT_Q8P_V70");
        m = !(e != nullptr && e[0] == '0' && e[1] == 0);
        q8p_v70_mode.store(m, std::memory_order_relaxed);
    }
    return m != 0;
}

template<int CT, int CG, int RW, int MT, class W>
void launch_q8p_chain_as(const W& w, const SegArgs& a, int tiles, int n_in, int ncols, cudaStream_t s, float softcap) {
    static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(native_q8p_chain_kernel<CT, CG, RW, MT, W>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kQcSmemBytes<CT, CG, RW>) != cudaSuccess)
            throw std::runtime_error("native MMVQ: shared-memory opt-in failed");
        raised[dev].store(true, std::memory_order_release);
    }
    constexpr int COLS = 8 * CT * CG;
    launch_pdl(native_q8p_chain_kernel<CT, CG, RW, MT, W>, dim3(unsigned((ncols + COLS - 1) / COLS), unsigned(tiles)), dim3(32 * CG * RW / MT),
               kQcSmemBytes<CT, CG, RW>, s, w, a, n_in, ncols, softcap);
}

// past 8 columns: 32 x 16 up to 16, else the blocks of `shape` (launch_q8p_chain's)
template<class W>
void launch_q8p_chain_wide(const W& w, const SegArgs& a, int shape, int tiles, int n_in, int ncols, cudaStream_t s, float softcap) {
    if (ncols <= 16) launch_q8p_chain_as<2, 1, 2, 1>(w, a, tiles, n_in, ncols, s, softcap);
    else if (shape == 0) launch_q8p_chain_as<2, 4, 8, 2>(w, a, tiles, n_in, ncols, s, softcap);
    else if (shape == 1) launch_q8p_chain_as<2, 4, 4, 2>(w, a, tiles, n_in, ncols, s, softcap);
    else if (shape == 2) launch_q8p_chain_as<2, 2, 4, 2>(w, a, tiles, n_in, ncols, s, softcap);
    else launch_q8p_chain_as<2, 4, 2, 1>(w, a, tiles, n_in, ncols, s, softcap);
}

// The card's SMs, once per device
int sm_count() {
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

// The segments' (up to 3) rows for ncols columns, in the order above: 4 rows a block up to 3 columns, 32 x 8 up to 8,
// 32 x 16 up to 16, else the widest of 128 x 64, 64 x 64 and 64 x 32 whose blocks fill the card, or 32 x 64 (a small
// matrix: the shared expert's). The wider blocks read the columns' activations once for more rows (a warp 32 rows x 16
// columns); every shape gives a value the same chain. `tiles`: 1 to 3 columns take the 32 x 8 blocks too. Segment i's
// rows are rows of w[i]; the four-row blocks take one matrix's segments. Past 8 columns a launch of one matrix takes the
// kernel that reads it from its parameters (no per-block select); up to 8 every launch takes the per-segment one.
void launch_q8p_chain(const Q8Planes* w, const int* row0, const int* n_out, const Q81Block* const* x, float* const* y, int n_seg, int n_in,
                      int ncols, cudaStream_t s, float softcap, bool tiles = false) {
    if (n_in % 256 != 0) throw std::invalid_argument("native MMVQ: Q8_0 planes need K a multiple of 256");
    bool one = true;   // every segment's rows are rows of w[0]
    for (int i = 1; i < n_seg && i < 3; ++i)
        one = one && w[i].codes == w[0].codes && w[i].scales == w[0].scales && w[i].row_scales == w[0].row_scales;
    // (Lapilli, V100) native_q8p_chain_kernel's body is int8 MMA (sm_80+), compiled EMPTY for a V100: on a card without it
    // every column goes through the dp4a kernels, up to kGemvColsV70 of them a launch (as many as Lapilli v0.7's Q8-plane
    // kernels took). A column's sums are its own, in the same order whatever the columns beside it: the bits of one column
    // alone. (Three at a time read each matrix three times for a verify window of 8 rows: on 2x V100, 9.2 ms a window in
    // these products against v0.7's 4.8.) Those kernels read one matrix's segments: segments of several matrices run one
    // call per segment there (`tiles` asks for the MMA tiles, which a V100 does not have).
    const bool no_mma = mmvq_mma_sms() == 0;
    if (no_mma && !one) {
        for (int i = 0; i < n_seg && i < 3; ++i) launch_q8p_chain(w + i, row0 + i, n_out + i, x + i, y + i, 1, n_in, ncols, s, softcap, tiles);
        return;
    }
    const bool gemv = (ncols <= 3 && !tiles) || no_mma;
    // (Lapilli) native_q8p_v70_kernel, as many columns a launch as its shared memory holds (the 48 KB of any kernel), up to 16
    const int fit = (int) std::min<size_t>(16, (48 * 1024) / q8p_smem(1, n_in));
    // where it wins (a V100, us, the kernel before it / this one): [5120 x 2304] 23 / 23 at 3 columns, 28 / 23 at 4, 49 / 26 at 8,
    // 100 / 36 at 16; [2304 x 3072] 15 / 18 at 3, 19 / 18 at 4, 35 / 22 at 8; [576 x 2304] 8.0 / 8.4 at 5, 10.9 / 9.0 at 6;
    // [200064 x 2304] 612 / 633 at 2, 662 / 642 at 3, 1360 / 696 at 8
    int rows_all = 0;
    for (int i = 0; i < n_seg && i < 3; ++i) rows_all += n_out[i];
    const int from = rows_all >= 100000 ? 3 : rows_all >= 2000 ? 4 : 6;
    const bool v70 = no_mma && w[0].row_scales == nullptr && q8p_v70_on() && fit > 0 && ncols >= from;
    const int most = v70 ? fit : w[0].row_scales != nullptr ? 3 : no_mma ? kGemvColsV70 : 3;
    if (gemv && ncols > most) {
        const int nb = n_in / 32;
        for (int c0 = 0; c0 < ncols; c0 += most) {
            const Q81Block* xc[3] = {};
            float* yc[3] = {};
            for (int i = 0; i < n_seg && i < 3; ++i) {
                xc[i] = x[i] + (size_t) c0 * (size_t) nb;
                yc[i] = y[i] + (size_t) c0 * (size_t) n_out[i];
            }
            launch_q8p_chain(w, row0, n_out, xc, yc, n_seg, n_in, std::min(most, ncols - c0), s, softcap, tiles);
        }
        return;
    }
    // shape: 0 = 128 x 64, 1 = 64 x 64, 2 = 64 x 32, 3 = 32 x 64 (rows x columns)
    int shape = 3;
    if (ncols > 16) {
        constexpr int sr[3] = {128, 64, 64}, sc[3] = {64, 64, 32};
        for (int c = 0; c < 3 && shape == 3; ++c) {
            long blocks = 0;
            for (int i = 0; i < n_seg; ++i) blocks += (n_out[i] + sr[c] - 1) / sr[c];
            if (blocks * ((ncols + sc[c] - 1) / sc[c]) >= sm_count()) shape = c;
        }
    }
    const int rows = v70 ? kQ8pWarps * 8 : gemv ? 4 : ncols <= 16 ? 32 : shape == 0 ? 128 : shape == 3 ? 32 : 64;
    SegArgs a{};
    Q8PlanesSegs ws{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < n_seg ? i : n_seg - 1;
        if (i < n_seg) end += (n_out[k] + rows - 1) / rows;
        ws.w[i] = w[k];
        a.end[i] = end;
        a.row0[i] = row0[k];
        a.n_out[i] = n_out[k];
        a.x[i] = x[k];
        a.y[i] = y[k];
        if (((uintptr_t) x[k] & 15) != 0) throw std::invalid_argument("native MMVQ: Q8_1 columns must be 16-byte aligned");
    }
    if (gemv && !one) throw std::invalid_argument("native MMVQ: the four-row blocks take one matrix's segments");
    if (v70) {
        const size_t sm = q8p_smem(ncols, n_in);
        switch (ncols) {
#define LAPILLI_Q8P(N) case N: launch_pdl(native_q8p_v70_kernel<N>, dim3(unsigned(end)), dim3(kQ8pWarps * 32), sm, s, w[0], a, n_in, softcap); break;
            LAPILLI_Q8P(1) LAPILLI_Q8P(2) LAPILLI_Q8P(3) LAPILLI_Q8P(4) LAPILLI_Q8P(5) LAPILLI_Q8P(6) LAPILLI_Q8P(7) LAPILLI_Q8P(8)
            LAPILLI_Q8P(9) LAPILLI_Q8P(10) LAPILLI_Q8P(11) LAPILLI_Q8P(12) LAPILLI_Q8P(13) LAPILLI_Q8P(14) LAPILLI_Q8P(15)
            LAPILLI_Q8P(16)
#undef LAPILLI_Q8P
        }
    } else if (gemv && w[0].row_scales != nullptr) {
        switch (ncols) {
        case 1: launch_pdl(native_q8p_chain_gemv_kernel<1, true>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        case 2: launch_pdl(native_q8p_chain_gemv_kernel<2, true>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        default: launch_pdl(native_q8p_chain_gemv_kernel<3, true>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        }
    } else if (gemv) {
        switch (ncols) {
        case 1: launch_pdl(native_q8p_chain_gemv_kernel<1>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        case 2: launch_pdl(native_q8p_chain_gemv_kernel<2>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        case 3: launch_pdl(native_q8p_chain_gemv_kernel<3>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        // (Lapilli, V100) 4 to kGemvColsV70 columns: a card without int8 MMA only
        case 4: launch_pdl(native_q8p_chain_gemv_kernel<4>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        case 5: launch_pdl(native_q8p_chain_gemv_kernel<5>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        case 6: launch_pdl(native_q8p_chain_gemv_kernel<6>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        case 7: launch_pdl(native_q8p_chain_gemv_kernel<7>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        default: launch_pdl(native_q8p_chain_gemv_kernel<8>, dim3(unsigned(end)), dim3(128), 0, s, w[0], a, n_in, softcap); break;
        }
    } else if (ncols <= 8) {
        launch_q8p_chain_as<1, 1, 2, 1>(ws, a, end, n_in, ncols, s, softcap);
    } else if (one) {
        launch_q8p_chain_wide(w[0], a, shape, end, n_in, ncols, s, softcap);
    } else {
        launch_q8p_chain_wide(ws, a, shape, end, n_in, ncols, s, softcap);
    }
}

}  // namespace

}  // namespace basalt::kernels
