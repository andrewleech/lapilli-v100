// src/kernels/cuda/dense_mmvq.cu - see include/basalt/kernels/dense_mmvq.hpp.
//
// The two dot products are iq_kernels.cu's Split<40> and Split<8> (llama.cpp's vec_dot_nvfp4_q8_1 and vec_dot_q8_0_q8_1,
// ggml/src/ggml-cuda/vecdotq.cuh at llama.cpp commit 3cf03257f219afbe7334045ff7c6a06ac68c627d; MIT, Copyright (c)
// 2023-2026 The ggml authors, see THIRD_PARTY_LICENSES), split into the weight part, the activation part and the apply,
// the activation part read from this file's layout.  The quantizer is iq_kernels.cu's q8_1_store without the sum.
#include "basalt/kernels/dense_mmvq.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/mma884.cuh"
#include "basalt/kernels/dense_decode.cuh"
#include "basalt/kernels/weight_load.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

constexpr int kQ8_0 = 8, kNvfp4 = 40;

// ---------------------------------------------------------------- llama.cpp helpers (vecdotq.cuh), as iq_kernels.cu has them
// get_int_b2 / get_int_b4 (vecdotq.cuh) on the weights, through the read-only path (ld.global.nc), whatever the pointer's
// provenance: read from a launch's table of matrices, ptxas no longer proved them constant and used plain loads (measured:
// NVFP4 15-46% slower).  The same bytes.
__device__ __forceinline__ int ldg_int_b4(const void* x, int i32) { return __ldg((const int*) x + i32); }
__device__ __forceinline__ int ldg_int_b2(const void* x, int i32) {
    const unsigned short* x16 = (const unsigned short*) x;
    int x32 = (int) __ldg(x16 + 2 * i32 + 0) << 0;
    x32 |= (int) __ldg(x16 + 2 * i32 + 1) << 16;
    return x32;
}
// __byte_perm on a selector whose nibbles are 0 to 7 (bit 3 would replicate a sign): without the mask __byte_perm adds
__device__ __forceinline__ uint32_t prmt_clean(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
// the table bytes of a word's nibbles in order (t0 t1 the positive codes', t2 t3 the negative ones'): .x nibbles 0-3, .y 4-7
__device__ __forceinline__ uint2 nibble_table(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t m = q4 & 0x77777777u, sel = 0x32103210u | ((q4 >> 1) & 0x44444444u), m1 = m >> 16, sel1 = sel >> 16;
    return make_uint2(prmt_clean(prmt_clean(t0, t1, m), prmt_clean(t2, t3, m), sel),
                      prmt_clean(prmt_clean(t0, t1, m1), prmt_clean(t2, t3, m1), sel1));
}
__device__ __forceinline__ int2 get_int_from_table_16(const int& q4, const int8_t* table) {
    const uint32_t* table32 = (const uint32_t*) table;
    uint32_t tmp[2];
    const uint32_t low_high_selection_indices = (0x32103210 | ((q4 & 0x88888888) >> 1));
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16 * i;
        const uint32_t low = __byte_perm(table32[0], table32[1], q4 >> shift);
        const uint32_t high = __byte_perm(table32[2], table32[3], q4 >> shift);
        tmp[i] = __byte_perm(low, high, low_high_selection_indices >> shift);
    }
    return make_int2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}
// nvfp4_scale_dev: dense_decode.cuh
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The layout (dense_mmvq.hpp): chunk j of kDenseChunk values, row t of the window at (j T + t) kChunkBytes: its 512
// int8 then its 16 fp16 scales.
constexpr int kChunkBytes = kDenseChunk + kDenseChunk / 32 * 2;   // 544

// The calls of a weight row as iq_kernels.cu's Fmt<TY> numbers them (call k: block kbx = k / ipb, iqs = step (k % ipb));
// W what the weight gives a call, A what the activation gives it, apply the call's float.  at(): the iteration's
// activation bytes and scale of column 0 (column c at + c kChunkBytes); iteration i is the calls k = lane + 32 i.
template<int TY> struct Dense;
template<> struct Dense<kNvfp4> {   // Fmt<40>: one call per 16-value sub-block; an iteration = one chunk
    static constexpr int qk = 64, ipb = 4, step = 1, iters_per_chunk = 1;
    struct W { int2 v[2]; float d4; };
    struct A { int4 q; float d8; };
    __device__ static W load(const uint8_t* __restrict__ row, int kbx, int iqs) {
        const block_nvfp4* b = (const block_nvfp4*) row + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = get_int_from_table_16(ldg_int_b4(b->qs, 2 * iqs + i), kvalues_fp4);
        r.d4 = nvfp4_scale_dev(__ldg(&b->d[iqs]));
        return r;
    }
    // call k = lane + 32 i: values [16 k, +16) = chunk i, bytes 16 lane; its q8_1 block's scale is the chunk's lane / 2
    template<int NC>
    __device__ static void at(const uint8_t* __restrict__ x, int i, int lane, const uint8_t*& q, const uint8_t*& s) {
        const uint8_t* c = x + (size_t) i * (NC * kChunkBytes);
        q = c + 16 * lane;
        s = c + kDenseChunk + 2 * (lane >> 1);
    }
    __device__ static A act(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s) {
        A a;
        a.q = *(const int4*) q;
        a.d8 = __half2float(*(const __half*) s);
        return a;
    }
    // Split<40>'s words a0 + i and a0 + i + 2: the low nibbles of weight word i meet activation word i, the high ones i + 2
    __device__ static float apply(const W& r, const A& a) {
        int sumi = 0;
        sumi = DP4A(r.v[0].x, a.q.x, sumi);
        sumi = DP4A(r.v[0].y, a.q.z, sumi);
        sumi = DP4A(r.v[1].x, a.q.y, sumi);
        sumi = DP4A(r.v[1].y, a.q.w, sumi);
        return a.d8 * r.d4 * (float) sumi;
    }
};
template<> struct Dense<kQ8_0> {   // Fmt<8>: VDR 2, one call per 8 values; two iterations = one chunk
    static constexpr int qk = 32, ipb = 4, step = 2, iters_per_chunk = 2;
    struct W { int q[2]; float d; };
    struct A { int2 q; float d8; };
    __device__ static W load(const uint8_t* __restrict__ row, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*) row + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.q[i] = ldg_int_b2(b->qs, iqs + i);
        r.d = __half2float(__ushort_as_half(__ldg((const unsigned short*) &b->d)));
        return r;
    }
    // call k = lane + 32 i: values [8 k, +8) = chunk i / 2, bytes 256 (i & 1) + 8 lane; scale (256 (i & 1) + 8 lane) / 32
    template<int NC>
    __device__ static void at(const uint8_t* __restrict__ x, int i, int lane, const uint8_t*& q, const uint8_t*& s) {
        const uint8_t* c = x + (size_t) (i >> 1) * (NC * kChunkBytes);
        const int h = i & 1;
        q = c + 256 * h + 8 * lane;
        s = c + kDenseChunk + 16 * h + 2 * (lane >> 2);
    }
    __device__ static A act(const uint8_t* __restrict__ q, const uint8_t* __restrict__ s) {
        A a;
        a.q = *(const int2*) q;
        a.d8 = __half2float(*(const __half*) s);
        return a;
    }
    // Split<8>'s words iqs, iqs + 1 of q8_1 block kbx
    __device__ static float apply(const W& r, const A& a) {
        int sumi = 0;
        sumi = DP4A(r.q[0], a.q.x, sumi);
        sumi = DP4A(r.q[1], a.q.y, sumi);
        return r.d * a.d8 * (float) sumi;
    }
};

// The matrices of one launch (one format, the same x and n_in): blocks [first[i], first[i + 1]) are matrix i's, each with
// its rows, output and tensor scale.  EPI_STORE: y[c][r] = scale * sum (one FMUL, scale_values' after the store; no scale:
// the sum); EPI_ADD_BF16 (one matrix): the BF16 residual [c][r] += scale * sum, add_scaled's FMUL then FADD (its SASS:
// not contracted) and the same rounding.
constexpr int EPI_STORE = 0, EPI_ADD_BF16 = 1;
struct Segs {
    const uint8_t* w[kDenseMaxSegs];
    float* y[kDenseMaxSegs];
    const float* scale[kDenseMaxSegs];
    int rows[kDenseMaxSegs];
    int first[kDenseMaxSegs + 1];
    int n;
    __nv_bfloat16* resid;
};

// the warp's sums, every lane holding every one after warp_sum: lane (r NC + c) % 32 stores (row r, column c) of the rows
// below n_out, through the launch's epilogue
template<int R, int NC, int EPI>
__device__ __forceinline__ void store_sums(const Segs& sg, int seg, int n_out, int row0, int lane, const float (&s)[R][NC]) {
    const float* sc_ = sg.scale[seg];
    float* y = sg.y[seg];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (lane == ((r * NC + c) & 31) && row0 + r < n_out) {
                const size_t o = (size_t) c * n_out + row0 + r;
                const float v = sc_ ? __fmul_rn(s[r][c], *sc_) : s[r][c];
                if constexpr (EPI == EPI_STORE) y[o] = v;
                else sg.resid[o] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sg.resid[o]), v));
            }
}

// R weight rows a warp, NC columns.  Per (row, column): mmvq_multi_kernel's calls k = lane + 32 i in order, the same
// float per call added in the same order, then the same warp_sum; the weight part of a call is decoded once for the
// NC columns and the activation part once for the R rows, G columns' activations loaded before their products.  The
// next call's weight words are loaded before this call's products (the first ones before pdl_wait, weights being
// constant).  After warp_sum every lane holds every sum: lane (r NC + c) % 32 stores (row r, column c).
template<int TY, int NC, int R, int EPI>
__global__ void __launch_bounds__(128) dense_mmvq_kernel(const Segs sg, size_t row_bytes, const uint8_t* __restrict__ x,
                                                         int n_in) {
    using D = Dense<TY>;
    constexpr int G = NC < (R >= 4 ? 4 : 8) ? NC : (R >= 4 ? 4 : 8);   // columns a group
    int seg = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxSegs; ++i)
        if (i < sg.n && (int) blockIdx.x >= sg.first[i]) seg = i;
    const int n_out = sg.rows[seg];
    const int row0 = (int) ((blockIdx.x - sg.first[seg]) * 4 + threadIdx.y) * R;
    if (row0 >= n_out) return;
    const uint8_t* __restrict__ w = sg.w[seg];
    const int lane = threadIdx.x;
    const int iters = n_in / kDenseChunk * D::iters_per_chunk;   // every lane makes the same calls
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = w + (size_t) min(row0 + r, n_out - 1) * row_bytes;
    float s[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
    typename D::W cur[R];
#pragma unroll
    for (int r = 0; r < R; ++r) cur[r] = D::load(wr[r], lane / D::ipb, D::step * (lane % D::ipb));
    pdl_wait();
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        const int kn = lane + 32 * (i + 1 < iters ? i + 1 : i);   // the last iteration loads its own words again (an L1 hit)
        typename D::W nxt[R];
#pragma unroll
        for (int r = 0; r < R; ++r) nxt[r] = D::load(wr[r], kn / D::ipb, D::step * (kn % D::ipb));
        const uint8_t *q, *sc;
        D::template at<NC>(x, i, lane, q, sc);
#pragma unroll
        for (int c0 = 0; c0 < NC; c0 += G) {
            typename D::A a[G];
#pragma unroll
            for (int g = 0; g < G; ++g)
                if (c0 + g < NC) a[g] = D::act(q + (c0 + g) * kChunkBytes, sc + (c0 + g) * kChunkBytes);
#pragma unroll
            for (int g = 0; g < G; ++g)
                if (c0 + g < NC)
#pragma unroll
                    for (int r = 0; r < R; ++r) s[r][c0 + g] += D::apply(cur[r], a[g]);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) cur[r] = nxt[r];
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = warp_sum(s[r][c]);
    store_sums<R, NC, EPI>(sg, seg, n_out, row0, lane, s);
}

// The same products with the window's activations staged in shared memory one chunk ahead: a chunk of 512
// values of the NC rows is NC kChunkBytes contiguous in x (the layout), read by the block's 128 threads into registers
// while the chunk before is multiplied, then stored into the other buffer, one __syncthreads a chunk; each warp reads its
// columns there at immediate offsets, of a short fixed latency, the block's 4 warps sharing one read of x.  (The direct
// kernel's speed shifted up to 2x with ptxas's schedule of its activation loads from L1 / L2.)  The same values, calls and
// sums: the same bits.  No warp returns early (every warp stages and syncs): rows past n_out compute on the last row and
// store nothing.
template<int TY, int NC, int R, int EPI>
__global__ void __launch_bounds__(128) dense_mmvq_staged_kernel(const Segs sg, size_t row_bytes,
                                                                const uint8_t* __restrict__ x, int n_in) {
    using D = Dense<TY>;
    constexpr int G = NC < (R >= 4 ? 4 : 8) ? NC : (R >= 4 ? 4 : 8);   // columns a group
    constexpr int CB = NC * kChunkBytes, V = CB / 16, PER = (V + 127) / 128;
    __shared__ alignas(16) uint8_t sm[2][CB];
    int seg = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxSegs; ++i)
        if (i < sg.n && (int) blockIdx.x >= sg.first[i]) seg = i;
    const int n_out = sg.rows[seg];
    const int row0 = (int) ((blockIdx.x - sg.first[seg]) * 4 + threadIdx.y) * R;
    const uint8_t* __restrict__ w = sg.w[seg];
    const int lane = threadIdx.x, tid = threadIdx.y * 32 + threadIdx.x;
    const int chunks = n_in / kDenseChunk, iters = chunks * D::iters_per_chunk;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = w + (size_t) min(row0 + r, n_out - 1) * row_bytes;
    float s[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
    typename D::W cur[R];
#pragma unroll
    for (int r = 0; r < R; ++r) cur[r] = D::load(wr[r], lane / D::ipb, D::step * (lane % D::ipb));
    pdl_wait();
    int4 st[PER];
#pragma unroll
    for (int p = 0; p < PER; ++p)
        if (tid + 128 * p < V) st[p] = __ldg((const int4*) x + tid + 128 * p);
#pragma unroll
    for (int p = 0; p < PER; ++p)
        if (tid + 128 * p < V) ((int4*) sm[0])[tid + 128 * p] = st[p];
    __syncthreads();
#pragma unroll 1
    for (int j = 0; j < chunks; ++j) {
        const int b = j & 1;
        if (j + 1 < chunks) {
            const int4* nx = (const int4*) (x + (size_t) (j + 1) * CB);
#pragma unroll
            for (int p = 0; p < PER; ++p)
                if (tid + 128 * p < V) st[p] = __ldg(nx + tid + 128 * p);
        }
#pragma unroll
        for (int h = 0; h < D::iters_per_chunk; ++h) {
            const int i = j * D::iters_per_chunk + h;
            const int kn = lane + 32 * (i + 1 < iters ? i + 1 : i);
            typename D::W nxt[R];
#pragma unroll
            for (int r = 0; r < R; ++r) nxt[r] = D::load(wr[r], kn / D::ipb, D::step * (kn % D::ipb));
            const uint8_t *q, *sc;
            D::template at<NC>(sm[b], h, lane, q, sc);   // the chunk's own bytes: as chunk 0 of the layout
#pragma unroll
            for (int c0 = 0; c0 < NC; c0 += G) {
                typename D::A a[G];
#pragma unroll
                for (int g = 0; g < G; ++g)
                    if (c0 + g < NC) a[g] = D::act(q + (c0 + g) * kChunkBytes, sc + (c0 + g) * kChunkBytes);
#pragma unroll
                for (int g = 0; g < G; ++g)
                    if (c0 + g < NC)
#pragma unroll
                        for (int r = 0; r < R; ++r) s[r][c0 + g] += D::apply(cur[r], a[g]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) cur[r] = nxt[r];
        }
        if (j + 1 < chunks) {
#pragma unroll
            for (int p = 0; p < PER; ++p)
                if (tid + 128 * p < V) ((int4*) sm[b ^ 1])[tid + 128 * p] = st[p];
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = warp_sum(s[r][c]);
    store_sums<R, NC, EPI>(sg, seg, n_out, row0, lane, s);
}

// (Lapilli, V100) The Q8_0 products with the weights of kAhead iterations on their way at any time and the window's activations
// staged whole, once a block of threads (the kernel above waits for each chunk's weights in turn, a __syncthreads a chunk: 18 to
// 27 us for the 8.9 MB of a 2,048 x 4,096 matrix, where the memory reads them in 11).  A call's 8 values come in two aligned
// 8-byte words (34-byte blocks: they start 0, 2, 4 or 6 bytes into the first, by the lane) and its scale, kept as loaded until
// used: wide loads, which the streaming hint does not slow (weight_load.cuh; in 2-byte pieces it costs 5 to 13 %).  The same
// values, calls and sums: the same bits.  The activations' bytes are the shared memory of the launch.
constexpr int kAhead = 4;
struct Q8Raw {
    uint2 a, b;
    unsigned short d;
};
__device__ __forceinline__ Q8Raw q8_fetch(const uint8_t* __restrict__ row, int k) {
    const int kbx = k >> 2, o = 34 * kbx + 2 + 8 * (k & 3);
    const uint2* p = reinterpret_cast<const uint2*>(row + (o & ~7));
    const unsigned short* d = reinterpret_cast<const unsigned short*>(row + 34 * kbx);
    const int second = (o & 7) ? 1 : 0;   // aligned: its 8 bytes are the first word (the row's last call has no next word)
    Q8Raw r;
    r.a = basalt::volta::ldg_weight(p);
    r.b = basalt::volta::ldg_weight(p + second);
    r.d = basalt::volta::ldg_weight(d);
    return r;
}
template<int NC, int R, int EPI>
__global__ void __launch_bounds__(128) dense_q8_ahead_kernel(const Segs sg, size_t row_bytes, const uint8_t* __restrict__ x, int n_in) {
    using D = Dense<kQ8_0>;
    constexpr int G = NC < (R >= 4 ? 4 : 8) ? NC : (R >= 4 ? 4 : 8);   // columns a group
    extern __shared__ __align__(16) uint8_t sm[];
    int seg = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxSegs; ++i)
        if (i < sg.n && (int) blockIdx.x >= sg.first[i]) seg = i;
    const int n_out = sg.rows[seg];
    const int row0 = (int) ((blockIdx.x - sg.first[seg]) * 4 + threadIdx.y) * R;
    const uint8_t* __restrict__ w = sg.w[seg];
    const int lane = threadIdx.x, tid = threadIdx.y * 32 + threadIdx.x;
    const int chunks = n_in / kDenseChunk, iters = chunks * D::iters_per_chunk;
    const uint8_t* wr[R];
#pragma unroll
    for (int r = 0; r < R; ++r) wr[r] = w + (size_t) min(row0 + r, n_out - 1) * row_bytes;
    Q8Raw ring[kAhead][R];   // weights before the wait: they do not depend on the previous launch
#pragma unroll
    for (int j = 0; j < kAhead; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) ring[j][r] = q8_fetch(wr[r], lane + 32 * min(j, iters - 1));
    pdl_wait();
    const int words = chunks * NC * kChunkBytes / 16;
    for (int i = tid; i < words; i += 128) reinterpret_cast<int4*>(sm)[i] = __ldg(reinterpret_cast<const int4*>(x) + i);
    __syncthreads();
    const int at = (2 * (lane >> 2) + 2) & 7, e = at >> 2, sh = (at & 3) * 8;   // where the lane's 8 values start in its two words
    float s[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = 0.0f;
#pragma unroll 1
    for (int i0 = 0; i0 < iters; i0 += kAhead) {
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            const int i = i0 + j;
            if (i >= iters) break;
            typename D::W cur[R];
            const int kn = lane + 32 * min(i + kAhead, iters - 1);   // the last iterations load the last one's again: no branch
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const Q8Raw& g = ring[j][r];
                const unsigned u0 = e ? g.a.y : g.a.x, u1 = e ? g.b.x : g.a.y, u2 = e ? g.b.y : g.b.x;
                cur[r].q[0] = (int) __funnelshift_rc(u0, u1, sh);
                cur[r].q[1] = (int) __funnelshift_rc(u1, u2, sh);
                cur[r].d = __half2float(__ushort_as_half(g.d));
                ring[j][r] = q8_fetch(wr[r], kn);
            }
            const uint8_t *q, *sc;
            D::template at<NC>(sm, i, lane, q, sc);
#pragma unroll
            for (int c0 = 0; c0 < NC; c0 += G) {
                typename D::A a[G];
#pragma unroll
                for (int g = 0; g < G; ++g)
                    if (c0 + g < NC) a[g] = D::act(q + (c0 + g) * kChunkBytes, sc + (c0 + g) * kChunkBytes);
#pragma unroll
                for (int g = 0; g < G; ++g)
                    if (c0 + g < NC)
#pragma unroll
                        for (int r = 0; r < R; ++r) s[r][c0 + g] += D::apply(cur[r], a[g]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < NC; ++c) s[r][c] = warp_sum(s[r][c]);
    store_sums<R, NC, EPI>(sg, seg, n_out, row0, lane, s);
}

// value i of the rows (the warp holds 32 values of one q8_1 block: n_cols % 32 == 0): q8_1_store's d and int8, at their
// place in the chunked layout
__global__ void dense_quantize_q8_kernel(const float* __restrict__ x, uint8_t* __restrict__ y, long long n, int n_cols,
                                         int n_rows) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long r = i / n_cols, p = i - r * n_cols;
    uint8_t* c = y + ((size_t) (p / kDenseChunk) * n_rows + (size_t) r) * kChunkBytes;
    const int o = (int) (p % kDenseChunk);
    ((int8_t*) c)[o] = q;
    if ((o & 31) == 0) ((__half*) (c + kDenseChunk))[o >> 5] = __float2half(q8_1_finite(d));
}

// q8_1_store's value for v (the warp holds the 32 values of its q8_1 block), written at column p of row r of the layout
__device__ __forceinline__ void dense_store_q8(float v, uint8_t* __restrict__ y, int n_rows, long long r, long long p) {
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(v, d, amax);
    uint8_t* c = y + ((size_t) (p / kDenseChunk) * n_rows + (size_t) r) * kChunkBytes;
    const int o = (int) (p % kDenseChunk);
    ((int8_t*) c)[o] = q;
    if ((o & 31) == 0) ((__half*) (c + kDenseChunk))[o >> 5] = __float2half(q8_1_finite(d));
}

// dense_ops.cu's block_sum (blockDim.x a multiple of 32): the same sums in the same order
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}

// dense_ops.cu's rms_norm_rows_bf16_kernel (512 threads a row, the same loops and sums: the same xn), each value then
// quantized as dense_quantize_q8_kernel does from xn (n_cols a multiple of 512: every warp holds whole q8_1 blocks)
__global__ void __launch_bounds__(512) dense_norm_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                                  const float* __restrict__ w, float* __restrict__ out,
                                                                  int cols, float eps, uint8_t* __restrict__ y, int n_rows) {
    __shared__ float red[32];
    const __nv_bfloat16* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * cols;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]) * inv * w[c];
        yr[c] = v;
        dense_store_q8(v, y, n_rows, blockIdx.x, c);
    }
}

// The same for the usual widths (N = cols / 512 values a thread): every value of a thread loaded before its sums, so the loads
// overlap instead of waiting for each other (11.2 us a call at 5,120 columns before, most of it latency).  The same sums in the
// same order.
template<int N>
__global__ void __launch_bounds__(512) dense_norm_quantize_n_kernel(const __nv_bfloat16* __restrict__ x,
                                                                    const float* __restrict__ w, float* __restrict__ out,
                                                                    float eps, uint8_t* __restrict__ y, int n_rows) {
    __shared__ float red[32];
    constexpr int cols = N * 512;
    const __nv_bfloat16* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * cols;
    float xv[N], wv[N];
#pragma unroll
    for (int i = 0; i < N; ++i) xv[i] = __bfloat162float(xr[threadIdx.x + 512 * i]);
#pragma unroll
    for (int i = 0; i < N; ++i) wv[i] = __ldg(w + threadIdx.x + 512 * i);
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < N; ++i) ss = fmaf(xv[i], xv[i], ss);
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int c = threadIdx.x + 512 * i;
        const float v = xv[i] * inv * wv[i];
        yr[c] = v;
        dense_store_q8(v, y, n_rows, blockIdx.x, c);
    }
}

// dense_ops.cu's swiglu_scaled_kernel (the same expression: h = silu(sg g) (su u)), each h quantized as
// dense_quantize_q8_kernel does from h (width a multiple of 32); h itself is not written
__global__ void dense_swiglu_quantize_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                             const float* __restrict__ sg, const float* __restrict__ su, long long n,
                                             int width, int n_rows, uint8_t* __restrict__ y) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const long long r = i / width, c = i % width;
    const float gv = g[r * width + c] * (sg ? *sg : 1.0f), uv = u[r * width + c] * (su ? *su : 1.0f);
    const float h = gv / (1.0f + expf(-gv)) * uv;
    dense_store_q8(h, y, n_rows, r, c);
}

int g_rows_per_warp = 0;
// Measured on a V100 (dense_mmvq_bench, the 27B's shapes: per width, us per call of a layer's
// matrices of the type, gate + up + down for NVFP4, qkv + out for Q8_0, each width's best of the six variants, a staged
// one where it is within 2% of the best: the staged kernel is the steadier from one build to the next): the variant for
// each width, 1/2/4 rows a warp on the direct kernel, 11/12/14 on the staged one.  Every width beats MMQ now (NVFP4: 0.37
// of it at 1 row to 0.86 at 16; Q8_0: 0.58 to 0.88); against the direct kernel of the morning (v0), the sum over the 16
// widths is 11.7% lower (NVFP4 12 to 15 rows: -14 to -22%).  A negative entry would send that width to MMQ.
// (Then dense_forward_bench, a whole forward's products as forward.cpp launches them, picked NVFP4 5 rows and the Q8_0 head
// at 9, 12 and 15 rows: 5-7% each; the other widths agree within 1%.)
constexpr signed char kRows[2][kDenseMaxRows + 1] = {
    {0, 11, 12, 12, 12, 14, 12, 14, 14, 14, 14, 14, 12, 14, 14, 14, 14},   // NVFP4
    {0, 11, 12, 12, 12, 12, 12, 14, 14, 4, 14, 14, 14, 4, 4, 14, 4}};       // Q8_0
// (dense_forward_bench, the Qwen3.6-35B-A3B's forward: ms of its 160 Q8_0 launches of 1,024 to 12,288 rows, the best variant at
// each width against the table's) a small Q8_0 launch does better on fewer rows a warp: 8 rows 3.43 ms on the staged R2
// against 3.83, 9: 3.91 against 4.61, 10: 3.80 against 4.76, 16: 5.11 against 6.57.  The same bits whichever.
constexpr signed char kRowsSmall[kDenseMaxRows + 1] = {0, 1, 11, 11, 12, 12, 12, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12};
constexpr int kSmallRows = 32768;   // rows of a launch below which kRowsSmall is taken
int table_dp4a(int t, int ncols, int rows) {
    if (t == kQ8_0 && rows > 0 && rows < kSmallRows && ncols >= 1 && ncols <= kDenseMaxRows) return kRowsSmall[ncols];
    const int v = ncols >= 1 && ncols <= kDenseMaxRows ? kRows[t == kNvfp4 ? 0 : 1][ncols] : 1;
    return v < 0 ? -v : v;
}
// (dense_forward_bench) the widths where variant 23, the tensor cores with dp4a's bits, beats the dp4a table over a whole
// forward of the 27B's NVFP4 products: 5 rows 23.9 ms against 24.1, 6: 24.2 against 26.2, 7: 24.4 against 26.5, 8: 24.6 against
// 29.1 (one tile), then 12: 35.2 against 40.0, 13: 35.6 against 43.6, 16: 36.3 against 50.6 (two; 9 and 10 stay on dp4a:
// 34.4 against 31.2, 34.7 against 33.4).  A row's result is the same at every width, so the widths are chosen by speed alone.
constexpr bool kExact[2][kDenseMaxRows + 1] = {
    {false, false, false, false, false, true, true, true, true, false, false, true, true, true, true, true, true},       // NVFP4
    {false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, false}};   // Q8_0
bool g_exact_on = true;
// (dense_forward_bench: a whole forward's NVFP4 products as forward.cpp launches them, ms) the widths
// where variant 21, the tensor cores, beats the table above: NVFP4 from 5 rows (5: 23.34 against 24.08; 8: 23.88 against
// 29.04; 12: 30.26 against 39.97; 16: 31.35 against 50.57), Q8_0 at 15 and 16 (the head: 2.73 against 2.73, 2.74 against
// 2.87; dense_mmvq_bench's Q8_0 shapes at 16: 117.8 against 128.6 and 76.3 against 77.9 us).  Not the same bits as the
// table's dp4a variants (fp16: ~2e-4 of the largest value).  OFF by default (one arithmetic at
// every width): with the dp4a variants alone a row's result is the same at every width (the drafter changes
// the speed, never the answer: the same text with and without it), the arithmetic is the one checked bit for bit against
// iq_mmvq, and an int8 activation cannot overflow (fp16 tops at 65504: no guard yet).  Mixing the two made the greedy text
// change from one run to the next (the drafter picks its widths from measured times).  dense_mmvq_set_tensor_cores(true):
// the widths below go to the tensor cores.
constexpr bool kMma[2][kDenseMaxRows + 1] = {
    {false, false, false, false, false, true, true, true, true, true, true, true, true, true, true, true, true},       // NVFP4
    {false, false, false, false, false, false, false, false, false, false, false, false, false, false, false, true, true}};   // Q8_0
bool g_mma_on = false;
// (then variant 22, NVFP4's warp-wide weight reads: 5 rows 21.84, 8 rows 22.47, 12 rows 26.45, 16 rows 27.38 ms; 4 rows
// 21.49 against the table's 21.62, left to dp4a): NVFP4 goes to 22, Q8_0 to 21.
int table_rows(int t, int ncols, int rows) {
    const bool width = ncols >= 1 && ncols <= kDenseMaxRows;
    if (g_mma_on && width && kMma[t == kNvfp4 ? 0 : 1][ncols]) return t == kNvfp4 ? 22 : 21;
    if (g_exact_on && width && kExact[t == kNvfp4 ? 0 : 1][ncols]) return 23;
    return table_dp4a(t, ncols, rows);
}
// the variant for a call of `ncols` columns (the same bits whichever): 1, 2, 4 weight rows a warp on the direct kernel,
// 11, 12, 14 on the staged one
int rows_per_warp(int t, int ncols, int rows) {
    const int v = g_rows_per_warp;
    if (v == 1 || v == 2 || v == 4 || v == 11 || v == 12 || v == 14 || v == 21 || v == 22 || v == 23) return v;
    if ((v == 31 || v == 32) && t == kQ8_0) return v;
    return table_rows(t, ncols, rows);
}

template<int TY, int NC, int R, int EPI, bool STAGED>
void go(Segs sg, size_t rb, const uint8_t* x, int n_in, cudaStream_t s) {
    for (int i = 0; i < sg.n; ++i) sg.first[i + 1] = sg.first[i] + (sg.rows[i] + 4 * R - 1) / (4 * R);
    if constexpr (STAGED)
        launch_pdl(dense_mmvq_staged_kernel<TY, NC, R, EPI>, dim3((unsigned) sg.first[sg.n]), dim3(32, 4), 0, s, sg, rb, x, n_in);
    else
        launch_pdl(dense_mmvq_kernel<TY, NC, R, EPI>, dim3((unsigned) sg.first[sg.n]), dim3(32, 4), 0, s, sg, rb, x, n_in);
}
template<int TY, int R, int EPI, bool STAGED>
void by_width(int nc, const Segs& sg, size_t rb, const uint8_t* x, int n_in, cudaStream_t s) {
    switch (nc) {
#define DENSE_NC(N) case N: go<TY, N, R, EPI, STAGED>(sg, rb, x, n_in, s); break;
        DENSE_NC(1) DENSE_NC(2) DENSE_NC(3) DENSE_NC(4) DENSE_NC(5) DENSE_NC(6) DENSE_NC(7) DENSE_NC(8)
        DENSE_NC(9) DENSE_NC(10) DENSE_NC(11) DENSE_NC(12) DENSE_NC(13) DENSE_NC(14) DENSE_NC(15) DENSE_NC(16)
#undef DENSE_NC
        default: break;
    }
}
// (Lapilli, V100) dense_q8_ahead_kernel's variants: 31, 32 (1, 2 rows a warp), up to 8 columns and a launch's 48 KB of shared memory
constexpr size_t kAheadSmem = 48 * 1024;
template<int NC, int R, int EPI>
void go_ahead(Segs sg, size_t rb, const uint8_t* x, int n_in, cudaStream_t s) {
    for (int i = 0; i < sg.n; ++i) sg.first[i + 1] = sg.first[i] + (sg.rows[i] + 4 * R - 1) / (4 * R);
    launch_pdl(dense_q8_ahead_kernel<NC, R, EPI>, dim3((unsigned) sg.first[sg.n]), dim3(32, 4),
               (size_t) (n_in / kDenseChunk) * NC * kChunkBytes, s, sg, rb, x, n_in);
}
// The look-ahead kernel's variant where it beats the table's (dense_forward_bench, the A3B's 160 Q8_0 launches a forward: 1 column
// 2.62 ms -> 2.39, 2: 2.71 -> 2.49, 3: 2.83 -> 2.63, 4: 2.92 -> 2.79, 5: 3.04 -> 2.97; 6 and more, and heads, which read the
// memory at its speed, stay on the table), else 0.
int ahead_variant(int nc, int rows, int n_in) {
    if (rows >= kSmallRows) return 0;
    if (nc == 1) return 31;
    if (n_in < 2048) return 0;
    return nc <= 3 ? 31 : nc <= 5 ? 32 : 0;
}
// false: not these columns or matrices (the caller takes another variant)
template<int EPI>
bool by_ahead(int nc, int v, const Segs& sg, size_t rb, const uint8_t* x, int n_in, cudaStream_t s) {
    if (nc < 1 || nc > 8 || (size_t) (n_in / kDenseChunk) * nc * kChunkBytes > kAheadSmem) return false;
    for (int i = 0; i < sg.n; ++i)
        if ((uintptr_t) sg.w[i] & 7) return false;
    switch (nc) {
#define AHEAD_NC(N) \
        case N: \
            if (v == 31) go_ahead<N, 1, EPI>(sg, rb, x, n_in, s); \
            else go_ahead<N, 2, EPI>(sg, rb, x, n_in, s); \
            return true;
        AHEAD_NC(1) AHEAD_NC(2) AHEAD_NC(3) AHEAD_NC(4) AHEAD_NC(5) AHEAD_NC(6) AHEAD_NC(7) AHEAD_NC(8)
#undef AHEAD_NC
        default: return false;
    }
}
template<int TY, int EPI>
void by_rows(int nc, int r, const Segs& sg, size_t rb, const uint8_t* x, int n_in, cudaStream_t s) {
    if constexpr (TY == kQ8_0)
        if (r == 31 || r == 32) {
            if (by_ahead<EPI>(nc, r, sg, rb, x, n_in, s)) return;
            r = kRowsSmall[nc];
        }
    switch (r) {
        case 14: by_width<TY, 4, EPI, true>(nc, sg, rb, x, n_in, s); break;
        case 12: by_width<TY, 2, EPI, true>(nc, sg, rb, x, n_in, s); break;
        case 11: by_width<TY, 1, EPI, true>(nc, sg, rb, x, n_in, s); break;
        case 4: by_width<TY, 4, EPI, false>(nc, sg, rb, x, n_in, s); break;
        case 2: by_width<TY, 2, EPI, false>(nc, sg, rb, x, n_in, s); break;
        default: by_width<TY, 1, EPI, false>(nc, sg, rb, x, n_in, s); break;
    }
}
// ---------------------------------------------------------------- wide windows on Volta's tensor cores
// dense_mmvq's products cost a dp4a chain per (row, column, call): at 16 columns a layer's NVFP4 products took ~2.5x
// their bytes' time.  Variant 21 runs them on HMMA (mma884.cuh: m8n8k4, fp16 in, fp32 accumulate).  A lane holds ONE
// weight row (A .row: 4 consecutive values a k-step), decoded in registers: NVFP4 code x sub-block scale, EXACT in fp16
// for each of the 4096 code x scale-byte pairs (the code's fp16 high byte from a 16-byte table, PRMT), Q8_0 q x d rounded
// to fp16; the window's columns (8 a tile, one or two tiles) come from shared memory, where the block stages each chunk
// of 512 activations as fp16 (dense_quantize_q8's int8 x its scale, rounded), one chunk ahead.  A quad pair = 8 rows x 8
// columns; QS quad pairs share their rows and split each chunk's values (QS = 1: 32 rows a warp, 2: 16, 4: 8, chosen
// from the launch's rows so that a small matrix still fills the card), summed by shuffles at the end, in a fixed order.
// Another rounding than dense_mmvq (fp16 activations, the tensor cores' sums; ~2e-4 of the largest value at the 27B's
// shapes): dense_mmvq_bench reports its error instead of a bitwise check, and the quality gate runs through it.  The
// first version (WMMA 16x16x16, weights through shared memory, commit 3d68a178) was 2.5 to 4 times slower than
// dense_mmvq: each warp waited for its loads, then its decode, then its products.
// (the decoding: dense_decode.cuh)
constexpr int kMmaWarps = 8;
template<int QS, int NT> struct MmaShape {
    static constexpr int RW = 32 / QS;              // weight rows a warp
    static constexpr int ROWS = kMmaWarps * RW;     // a block
    static constexpr int KQC = 128 / QS;            // k-quads (4 values) of a chunk per class
    static constexpr int NG = 4 / QS;               // 128-value groups of a chunk per class
    // a chunk's activations: [k-quad][tile][8 columns][4 halves].  An 8-byte shared load or store runs as two half warps
    // (nvprof: 4 transactions a request before these pads): one tile, 64 bytes more every 4 k-quads (a staging half warp
    // writes rows kq and kq + 4: on the two halves of the banks); QS > 1, 128 / QS more per class (a half warp's QS
    // classes then read QS distinct quarters or halves of the banks)
    static constexpr int PADQ = NT == 1 ? 64 : 0, PADC = QS > 1 ? 128 / QS : 0;
    static constexpr int BUF = 128 * NT * 64 + 32 * PADQ + (QS - 1) * PADC;
    __host__ __device__ static constexpr int off(int kq, int t, int col) {
        return kq * (NT * 64) + (kq >> 2) * PADQ + (kq / KQC) * PADC + t * 64 + col * 8;
    }
};
// a lane's 128 weight values: GW 8-byte loads (GB bytes) at offset (group) GB of its class in each chunk of CB bytes
template<int TY> struct MmaW;
template<> struct MmaW<kNvfp4> { static constexpr int GW = 9, GB = 72, CB = 288; };    // 2 blocks of 36 bytes
template<> struct MmaW<kQ8_0> { static constexpr int GW = 17, GB = 136, CB = 544; };   // 4 blocks of 34 bytes
template<int GW>
__device__ __forceinline__ void mma_load(const uint8_t* p, uint2 (&g)[GW]) {
#pragma unroll
    for (int i = 0; i < GW; ++i) g[i] = __ldg(reinterpret_cast<const uint2*>(p) + i);
}
template<int GW>
__device__ __forceinline__ uint32_t mma_word(const uint2 (&g)[GW], int k) { return (k & 1) ? g[k >> 1].y : g[k >> 1].x; }

// one k-quad (4 values) against the window's tiles: the lane's A fragment, its B column from the staged chunk
template<int NT>
__device__ __forceinline__ void mma_kq(const uint8_t* bq, unsigned a0, unsigned a1, float (&acc)[NT][8]) {
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const uint2 b = *reinterpret_cast<const uint2*>(bq + t * 64);
        mma884(acc[t], a0, a1, b.x, b.y);
    }
}
// a lane's 128 values (32 k-quads in order), bg: its B column at the group's first k-quad
template<int TY, int QS, int NT>
__device__ __forceinline__ void mma_group(const uint2 (&g)[MmaW<TY>::GW], const uint8_t* bg, float (&acc)[NT][8]) {
    using Sh = MmaShape<QS, NT>;
    auto at = [&](int dk) { return bg + dk * (NT * 64) + (dk >> 2) * Sh::PADQ; };   // the group starts at a multiple of 4
    if constexpr (TY == kNvfp4) {   // 2 blocks: word 9 b = the 4 sub-block scales, words 9 b + 1 + 2 s + w the codes
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint32_t sw = mma_word(g, 9 * b);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const unsigned s2 = nvfp4_scale_h2(sw >> (8 * s));
#pragma unroll
                for (int w = 0; w < 2; ++w) {   // values 4 w .. 4 w + 3 (low nibbles) and 8 + 4 w .. (high nibbles)
                    unsigned lo[2], hi[2];
                    fp4_frags(mma_word(g, 9 * b + 1 + 2 * s + w), s2, lo, hi);
                    const int kq = 16 * b + 4 * s + w;
                    mma_kq<NT>(at(kq), lo[0], lo[1], acc);
                    mma_kq<NT>(at(kq + 2), hi[0], hi[1], acc);
                }
            }
        }
    } else {   // 4 blocks of 34 bytes: d, then 32 int8; block i's words start 2 bytes off a word when i is even
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b0 = 34 * i;
            const uint32_t dw = mma_word(g, b0 / 4);
            const __half d = __ushort_as_half((unsigned short) (b0 % 4 == 0 ? dw & 0xFFFF : dw >> 16));
            const __half2 d2 = __halves2half2(d, d);
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int s0 = b0 + 2 + 4 * m;
                const uint32_t q = s0 % 4 == 0 ? mma_word(g, s0 / 4)
                                                : __byte_perm(mma_word(g, s0 / 4), mma_word(g, s0 / 4 + 1), 0x5432);
                __half2 h0, h1;
                i8x4_to_half(q, h0, h1);
                mma_kq<NT>(at(8 * i + m), h2_bits(__hmul2(h0, d2)), h2_bits(__hmul2(h1, d2)), acc);
            }
        }
    }
}

template<int TY, int QS, int NT, int EPI>
__global__ void __launch_bounds__(kMmaWarps * 32, 2) dense_mma_kernel(const Segs sg, size_t row_bytes,
                                                                    const uint8_t* __restrict__ x, int n_in, int ncols) {
    using Sh = MmaShape<QS, NT>;
    using Wf = MmaW<TY>;
    __shared__ __align__(16) uint8_t bsm[2][Sh::BUF];
    int seg = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxSegs; ++i)
        if (i < sg.n && (int) blockIdx.x >= sg.first[i]) seg = i;
    const int n_out = sg.rows[seg];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int qp = (lane >> 2) & 3, rs = qp / QS, kc = qp % QS, ab = mma884_ab_index(lane);
    const int row0 = ((int) blockIdx.x - sg.first[seg]) * Sh::ROWS + warp * Sh::RW + rs * 8;   // the quad pair's 8 rows
    const uint8_t* __restrict__ wrow = sg.w[seg] + (size_t) min(row0 + ab, n_out - 1) * row_bytes + kc * Sh::NG * Wf::GB;
    const int chunks = n_in / kDenseChunk, groups = chunks * Sh::NG;
    auto gaddr = [&](int n) { return wrow + (size_t) (n / Sh::NG) * Wf::CB + (n % Sh::NG) * Wf::GB; };
    // the staging of a chunk: thread tid takes column sc and values [VPT sp, +VPT) (16 or 32: within one q8 block)
    constexpr int CPB = NT * 8, VPT = 4096 * NT / (kMmaWarps * 32), XW = VPT / 16;
    const int sc = tid % CPB, sp = tid / CPB;
    const bool live = sc < ncols;   // a column past the window reads the last one and stores zeros (its scale 0): no branch
    const uint8_t* xcol = x + (size_t) min(sc, ncols - 1) * kChunkBytes + sp * VPT;
    int4 xq[XW];
    unsigned short xd = 0;
    auto fetch = [&](int j) {
        const uint8_t* xc = xcol + (size_t) j * ncols * kChunkBytes;
#pragma unroll
        for (int i = 0; i < XW; ++i) xq[i] = __ldg(reinterpret_cast<const int4*>(xc) + i);
        xd = __ldg(reinterpret_cast<const unsigned short*>(xc - sp * VPT + kDenseChunk) + sp * VPT / 32);
    };
    auto commit = [&](uint8_t* buf) {
        const __half d = __ushort_as_half(live ? xd : (unsigned short) 0);
        const __half2 d2 = __halves2half2(d, d);
#pragma unroll
        for (int i = 0; i < VPT / 4; ++i) {
            const int4 q = xq[i / 4];
            __half2 h0, h1;
            i8x4_to_half((unsigned) ((i & 3) == 0 ? q.x : (i & 3) == 1 ? q.y : (i & 3) == 2 ? q.z : q.w), h0, h1);
            *reinterpret_cast<uint2*>(buf + Sh::off(sp * (VPT / 4) + i, sc / 8, sc % 8)) =
                make_uint2(h2_bits(__hmul2(h0, d2)), h2_bits(__hmul2(h1, d2)));
        }
    };
    float acc[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    uint2 ga[Wf::GW], gb[Wf::GW];
    mma_load(gaddr(0), ga);   // weights before the wait: they do not depend on the previous launch
    pdl_wait();
    fetch(0);
    commit(bsm[0]);
    const int bcol = Sh::off(kc * Sh::KQC, 0, ab);   // the lane's B column at its class's first k-quad
    // group n of the lane (chunk n / NG): the chunk's B was staged one chunk ahead; cur holds n, n + 1 loads into nxt.
    // No branch: the last group and chunk load themselves again, the last commit fills the buffer no one reads any more.
    auto step = [&](int n, uint2 (&cur)[Wf::GW], uint2 (&nxt)[Wf::GW]) {
        const int j = n / Sh::NG, g = n % Sh::NG;
        if (g == 0) {
            __syncthreads();   // chunk j staged; every warp is done with the other buffer
            fetch(min(j + 1, chunks - 1));
        }
        mma_load(gaddr(min(n + 1, groups - 1)), nxt);
        mma_group<TY, QS, NT>(cur, bsm[j & 1] + bcol + Sh::off(32 * g, 0, 0), acc);
        if (g == Sh::NG - 1) commit(bsm[(j + 1) & 1]);
    };
#pragma unroll 1
    for (int n = 0; n < groups; n += 2) {
        step(n, ga, gb);
        if (n + 1 < groups) step(n + 1, gb, ga);
    }
    // the classes of a quad-pair group hold partial sums of the same cells: xor 4 (QS 2), then 8 (QS 4)
    if constexpr (QS > 1) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 4);
                if constexpr (QS == 4) acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 8);
            }
    }
    if (kc != 0) return;
    const float* sc_ = sg.scale[seg];
    float* y = sg.y[seg];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = row0 + mma884_c_row(lane, i), col = 8 * t + mma884_c_col(lane, i);
            if (row >= n_out || col >= ncols) continue;
            const size_t o = (size_t) col * n_out + row;
            const float v = sc_ ? __fmul_rn(acc[t][i], *sc_) : acc[t][i];
            if constexpr (EPI == EPI_STORE) y[o] = v;
            else sg.resid[o] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sg.resid[o]), v));
        }
}
int g_mma_qs = 0;   // 0: chosen from the launch's rows
template<int TY, int QS, int NT, int EPI>
void go_mma(Segs sg, size_t rb, const uint8_t* x, int n_in, int ncols, cudaStream_t s) {
    constexpr int rows = MmaShape<QS, NT>::ROWS;
    for (int i = 0; i < sg.n; ++i) sg.first[i + 1] = sg.first[i] + (sg.rows[i] + rows - 1) / rows;
    launch_pdl(dense_mma_kernel<TY, QS, NT, EPI>, dim3((unsigned) sg.first[sg.n]), dim3(kMmaWarps * 32), 0, s, sg, rb, x, n_in,
               ncols);
}
template<int TY, int NT, int EPI>
void mma_by_split(int qs, const Segs& sg, size_t rb, const uint8_t* x, int n_in, int ncols, cudaStream_t s) {
    if (qs == 1) go_mma<TY, 1, NT, EPI>(sg, rb, x, n_in, ncols, s);
    else if (qs == 2) go_mma<TY, 2, NT, EPI>(sg, rb, x, n_in, ncols, s);
    else go_mma<TY, 4, NT, EPI>(sg, rb, x, n_in, ncols, s);
}
// whether variant 21 can take the launch: 8-byte aligned matrices (its loads), then the split for its rows: at least
// ~1000 warps when it can (the card holds 16 a SM)
bool mma_ok(const Segs& sg) {
    for (int i = 0; i < sg.n; ++i)
        if (reinterpret_cast<uintptr_t>(sg.w[i]) % 8 != 0) return false;
    return true;
}
template<int TY, int EPI>
void launch_mma(const Segs& sg, size_t rb, const uint8_t* x, int n_in, int ncols, cudaStream_t s) {
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.rows[i];
    // QS 4 by default: the weight reads alone (dense_mmvq_bench's probe) reach 700-770 GB/s with 8 rows a warp, 240-570 with
    // 32 (each load then spans 32 rows), and the split sweep at the 27B's shapes agrees
    (void) rows;
    const int qs = g_mma_qs == 1 || g_mma_qs == 2 || g_mma_qs == 4 ? g_mma_qs : 4;
    if (ncols <= 8) mma_by_split<TY, 1, EPI>(qs, sg, rb, x, n_in, ncols, s);
    else mma_by_split<TY, 2, EPI>(qs, sg, rb, x, n_in, ncols, s);
}

// ---------------------------------------------------------------- variant 22: NVFP4, a warp's weights read whole
// nvprof on variant 21 (gate/up, 8 rows): each 8-byte weight load touched 28 to 30 sectors (8 rows x 4 pieces 72 bytes
// apart), 31 % of the stalls waited for data and 13 % on the memory pipe.  Here a warp loads its 8 rows' chunk (8 x 288
// bytes) as consecutive 8-byte pieces (a load: 256 bytes of at most two rows) and hands them over through shared memory to
// the lanes that decode them (each lane its row's 72 bytes, as in variant 21; neither the stores nor the loads conflict).
// And a sub-block's values pair as get_int_from_table_16 leaves them before its last two byte permutes: (0, 8), (1, 9) ...
// (fp4_frags_paired); the staged activations follow that order (act_pairs).  QS 4 (8 rows a warp, the 4 quad pairs one
// class of the chunk each).  One tile: the activations double-buffered (one barrier a chunk); two: single (two barriers).
template<int NT> struct Mma3Shape {
    static constexpr int ROWS = kMmaWarps * 8, KQC = 32;
    static constexpr int PADQ = NT == 1 ? 64 : 0, PADC = 32;
    static constexpr int BUF = 128 * NT * 64 + 32 * PADQ + 3 * PADC;
    static constexpr bool DB = NT == 1;
    static constexpr int WB = 8 * 288;   // a warp's 8 rows of a chunk
    __host__ __device__ static constexpr int off(int kq, int t, int col) {
        return kq * (NT * 64) + (kq >> 2) * PADQ + (kq / KQC) * PADC + t * 64 + col * 8;
    }
};
template<int NT>
__device__ __forceinline__ void mma3_group(const uint2 (&g)[9], const uint8_t* bg, float (&acc)[NT][8]) {
    using Sh = Mma3Shape<NT>;
    auto at = [&](int dk) { return bg + dk * (NT * 64) + (dk >> 2) * Sh::PADQ; };
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const uint32_t sw = mma_word(g, 9 * b);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const unsigned s2 = nvfp4_scale_h2(sw >> (8 * s));
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                unsigned q0[2], q1[2];
                fp4_frags_paired(mma_word(g, 9 * b + 1 + 2 * s + w), s2, q0, q1);
                const int kq = 16 * b + 4 * s + 2 * w;
                mma_kq<NT>(at(kq), q0[0], q0[1], acc);
                mma_kq<NT>(at(kq + 1), q1[0], q1[1], acc);
            }
        }
    }
}
template<int NT, int EPI>
__global__ void __launch_bounds__(kMmaWarps * 32, 2) dense_mma3_kernel(const Segs sg, size_t row_bytes,
                                                                     const uint8_t* __restrict__ x, int n_in, int ncols) {
    using Sh = Mma3Shape<NT>;
    __shared__ __align__(16) uint8_t bsm[Sh::DB ? 2 : 1][Sh::BUF];
    __shared__ __align__(16) uint8_t wsm[kMmaWarps][Sh::WB];
    int seg = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxSegs; ++i)
        if (i < sg.n && (int) blockIdx.x >= sg.first[i]) seg = i;
    const int n_out = sg.rows[seg];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kc = (lane >> 2) & 3, ab = mma884_ab_index(lane);
    const int row0 = ((int) blockIdx.x - sg.first[seg]) * Sh::ROWS + warp * 8;
    // the warp's pieces: piece p = 32 i + lane of its rows' chunk, row p / 36, bytes 8 (p % 36); in wsm at 8 p
    const uint8_t* __restrict__ wbase = sg.w[seg];
    uint32_t po[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int p = 32 * i + lane, r = p / 36;
        po[i] = (uint32_t) min(row0 + r, n_out - 1) * (uint32_t) row_bytes + 8u * (uint32_t) (p - 36 * r);
    }
    uint8_t* const wmine = wsm[warp];
    const uint8_t* const wlane = wmine + ab * 288 + 72 * kc;   // the lane's 72 bytes (2 blocks of its row)
    const int chunks = n_in / kDenseChunk;
    auto wload = [&](int j, uint2 (&raw)[9]) {
        const uint8_t* c = wbase + (size_t) j * 288;
#pragma unroll
        for (int i = 0; i < 9; ++i) raw[i] = __ldg(reinterpret_cast<const uint2*>(c + po[i]));
    };
    auto wpass = [&](const uint2 (&raw)[9], uint2 (&cur)[9]) {   // the warp's pieces to its lanes (after __syncwarp)
#pragma unroll
        for (int i = 0; i < 9; ++i) *reinterpret_cast<uint2*>(wmine + 256 * i + 8 * lane) = raw[i];
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 9; ++i) cur[i] = *reinterpret_cast<const uint2*>(wlane + 8 * i);
        __syncwarp();   // every lane has its pieces before the next chunk's are stored
    };
    // the activations' staging: thread tid takes column sc and values [VPT sp, +VPT) (one or two sub-blocks)
    constexpr int CPB = NT * 8, VPT = 4096 * NT / (kMmaWarps * 32), XW = VPT / 16;
    const int sc = tid % CPB, sp = tid / CPB;
    const bool live = sc < ncols;
    const uint8_t* xcol = x + (size_t) min(sc, ncols - 1) * kChunkBytes;
    int4 xq[XW];
    unsigned short xd = 0;
    auto fetch = [&](int j) {
        const uint8_t* xc = xcol + (size_t) j * ncols * kChunkBytes;
#pragma unroll
        for (int i = 0; i < XW; ++i) xq[i] = __ldg(reinterpret_cast<const int4*>(xc + sp * VPT) + i);
        xd = __ldg(reinterpret_cast<const unsigned short*>(xc + kDenseChunk) + sp * VPT / 32);
    };
    auto commit = [&](uint8_t* buf) {
        const __half d = __ushort_as_half(live ? xd : (unsigned short) 0);
        const __half2 d2 = __halves2half2(d, d);
#pragma unroll
        for (int u = 0; u < XW; ++u)       // sub-block u of the thread's values
#pragma unroll
            for (int w = 0; w < 2; ++w) {   // its words w and w + 2: k-quads 2 w and 2 w + 1
                const int4 q = xq[u];
                uint32_t k0, k1;
                act_pairs((uint32_t) (w ? q.y : q.x), (uint32_t) (w ? q.w : q.z), k0, k1);
                __half2 h0, h1, h2, h3;
                i8x4_to_half(k0, h0, h1);
                i8x4_to_half(k1, h2, h3);
                const int kq = sp * (VPT / 4) + 4 * u + 2 * w;
                *reinterpret_cast<uint2*>(buf + Sh::off(kq, sc / 8, sc % 8)) =
                    make_uint2(h2_bits(__hmul2(h0, d2)), h2_bits(__hmul2(h1, d2)));
                *reinterpret_cast<uint2*>(buf + Sh::off(kq + 1, sc / 8, sc % 8)) =
                    make_uint2(h2_bits(__hmul2(h2, d2)), h2_bits(__hmul2(h3, d2)));
            }
    };
    float acc[NT][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
    uint2 raw[9], cur[9];
    wload(0, raw);   // weights before the wait: they do not depend on the previous launch
    pdl_wait();
    fetch(0);
    commit(bsm[0]);
    wpass(raw, cur);
    __syncthreads();
    const int bcol = Sh::off(kc * Sh::KQC, 0, ab);
#pragma unroll 1
    for (int j = 0; j < chunks; ++j) {
        const int jn = min(j + 1, chunks - 1);   // the last chunk loads itself again: no branch
        wload(jn, raw);
        fetch(jn);
        mma3_group<NT>(cur, bsm[Sh::DB ? (j & 1) : 0] + bcol, acc);
        if constexpr (Sh::DB) {
            commit(bsm[(j + 1) & 1]);
        } else {
            __syncthreads();   // every warp is done with chunk j's activations
            commit(bsm[0]);
        }
        wpass(raw, cur);
        __syncthreads();       // chunk j + 1's activations staged
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 4);
            acc[t][i] += __shfl_xor_sync(0xffffffffu, acc[t][i], 8);
        }
    if (kc != 0) return;
    const float* sc_ = sg.scale[seg];
    float* y = sg.y[seg];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = row0 + mma884_c_row(lane, i), col = 8 * t + mma884_c_col(lane, i);
            if (row >= n_out || col >= ncols) continue;
            const size_t o = (size_t) col * n_out + row;
            const float v = sc_ ? __fmul_rn(acc[t][i], *sc_) : acc[t][i];
            if constexpr (EPI == EPI_STORE) y[o] = v;
            else sg.resid[o] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sg.resid[o]), v));
        }
}
template<int NT, int EPI>
void go_mma3(Segs sg, size_t rb, const uint8_t* x, int n_in, int ncols, cudaStream_t s) {
    constexpr int rows = Mma3Shape<NT>::ROWS;
    for (int i = 0; i < sg.n; ++i) sg.first[i + 1] = sg.first[i] + (sg.rows[i] + rows - 1) / rows;
    launch_pdl(dense_mma3_kernel<NT, EPI>, dim3((unsigned) sg.first[sg.n]), dim3(kMmaWarps * 32), 0, s, sg, rb, x, n_in, ncols);
}
// ---------------------------------------------------------------- variant 23: NVFP4 on the tensor cores, dp4a's bits
// Variant 22's reads, but dense_mmvq's arithmetic, so its bits.  The activations stay the int8 they are (exact in fp16) and
// the A fragment is the code times its sub-block's scale (exact in fp16: 2 and 4 significant bits), so the tensor cores'
// fp32 sum over a sub-block's 16 values is the scale times dp4a's integer sum EXACTLY (19 bits), and fmaf(d8, it, s) rounds
// the same real number as dp4a's fmaf(d8 d4, sum, s): d8 (11 bits) times d4 (4 bits) is exact in fp32.  The order of the
// sums is kept too: dp4a adds the calls of a LANE in chunk order (call k: lane k % 32), then warp_sum's tree adds the
// lanes.  Here a quad-pair class holds some of dp4a's lanes, a partial sum each (a cell, a tile), then adds them in the same
// tree.  One arithmetic at every width (a row's result does not depend on the window it is in), the widths picked by speed
// alone.  Two kernels: up to 8 columns (one tile) dense_mma6_kernel, below; 9 to 16 (two tiles) dense_mma4_kernel<2>, one
// warp an 8-row group as variant 22: class kc holds dp4a's lanes 8 kc .. 8 kc + 7 (64 partial sums a tile a lane), xor 16 and 8
// are the classes' (shuffles), xor 4, 2, 1 the class's own partials.  (Q8_0 done the same way was slower than its dp4a kernels
// at every width.)  ptxas: equal code, refactored, made both kernels slower (1.3 and 0.7 ms a forward of the 27B): measure
// again (dense_forward_bench) after any change here.
// warp_sum's tree over dp4a's 32 lanes, then the launch's epilogue (store_sums'): xor 16 (kc ^ 2) and 8 (kc ^ 1) are the
// classes', xor 4, 2, 1 the class's own partials; every class ends with the same sums, class 0 stores them
template<int NT, int EPI>
__device__ __forceinline__ void store_exact(const Segs& sg, int seg, int n_out, int row0, int lane, int ncols,
                                            const float (&part)[NT][8][8]) {
    const int kc = (lane >> 2) & 3;
    const float* sc_ = sg.scale[seg];
    float* y = sg.y[seg];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                p[m] = part[t][m][i];
                p[m] += __shfl_xor_sync(0xffffffffu, p[m], 8);
                p[m] += __shfl_xor_sync(0xffffffffu, p[m], 4);
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) p[m] += p[m + 4];
#pragma unroll
            for (int m = 0; m < 2; ++m) p[m] += p[m + 2];
            const float sum = p[0] + p[1];
            const int row = row0 + mma884_c_row(lane, i), col = 8 * t + mma884_c_col(lane, i);
            if (kc == 0 && row < n_out && col < ncols) {
                const size_t o = (size_t) col * n_out + row;
                const float v = sc_ ? __fmul_rn(sum, *sc_) : sum;
                if constexpr (EPI == EPI_STORE) y[o] = v;
                else sg.resid[o] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sg.resid[o]), v));
            }
        }
}
// fp4_frags_paired (dense_decode.cuh) with the selectors masked once: the same fragments
__device__ __forceinline__ void fp4_frags_clean(uint32_t word, unsigned s2, unsigned (&q0)[2], unsigned (&q1)[2]) {
    const uint2 t = nibble_table(word, kFp4T0, kFp4T1, kFp4T2, kFp4T3);
    q0[0] = hmul2_bits(prmt_clean(0u, t.x, 0x5040), s2);
    q0[1] = hmul2_bits(prmt_clean(0u, t.x, 0x7060), s2);
    q1[0] = hmul2_bits(prmt_clean(0u, t.y, 0x5040), s2);
    q1[1] = hmul2_bits(prmt_clean(0u, t.y, 0x7060), s2);
}
template<int NT>
__device__ __forceinline__ void mma4_group(const uint32_t* wl, const uint8_t* bg, const float* dg, float (&part)[NT][8][8]) {
    using Sh = Mma3Shape<NT>;
    auto at = [&](int dk) { return bg + dk * (NT * 64) + (dk >> 2) * Sh::PADQ; };
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const uint32_t sw = wl[9 * b];
        float2 d0[NT], d1[NT];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int m = 4 * b + s;
            if ((s & 1) == 0)   // the activation scales of this q8 block (two sub-blocks), the lane's four columns a tile
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float* d = dg + (m >> 1) * (NT * 8) + 8 * t;
                    d0[t] = *reinterpret_cast<const float2*>(d);
                    d1[t] = *reinterpret_cast<const float2*>(d + 4);
                }
            const unsigned s2 = nvfp4_scale_h2(sw >> (8 * s));
            float acc[NT][8];
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                unsigned q0[2], q1[2];
                fp4_frags_clean(wl[9 * b + 1 + 2 * s + w], s2, q0, q1);
                const int kq = 16 * b + 4 * s + 2 * w;
                mma_kq<NT>(at(kq), q0[0], q0[1], acc);
                mma_kq<NT>(at(kq + 1), q1[0], q1[1], acc);
            }
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float2 dp = (i & 4) ? d1[t] : d0[t];
                    part[t][m][i] = fmaf((i & 1) ? dp.y : dp.x, acc[t][i], part[t][m][i]);
                }
        }
    }
}
template<int NT, int EPI>
__global__ void __launch_bounds__(kMmaWarps * 32, NT == 1 ? 2 : 1) dense_mma4_kernel(const Segs sg, size_t row_bytes,
                                                                                   const uint8_t* __restrict__ x, int n_in,
                                                                                   int ncols) {
    using Sh = Mma3Shape<NT>;
    constexpr int NB = Sh::DB ? 2 : 1;
    __shared__ __align__(16) uint8_t bsm[NB][Sh::BUF];
    __shared__ __align__(16) float dsm[NB][16 * NT * 8];   // a chunk's activation scales: [q8 block][column]
    __shared__ __align__(16) uint8_t wsm[kMmaWarps][Sh::WB];
    int seg = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxSegs; ++i)
        if (i < sg.n && (int) blockIdx.x >= sg.first[i]) seg = i;
    const int n_out = sg.rows[seg];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kc = (lane >> 2) & 3, ab = mma884_ab_index(lane);
    const int row0 = ((int) blockIdx.x - sg.first[seg]) * Sh::ROWS + warp * 8;
    // the warp's pieces, as variant 22's
    const uint8_t* __restrict__ wbase = sg.w[seg];
    uint32_t po[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int p = 32 * i + lane, r = p / 36;
        po[i] = (uint32_t) min(row0 + r, n_out - 1) * (uint32_t) row_bytes + 8u * (uint32_t) (p - 36 * r);
    }
    uint8_t* const wmine = wsm[warp];
    const uint32_t* const wlane = reinterpret_cast<const uint32_t*>(wmine + ab * 288 + 72 * kc);
    const int chunks = n_in / kDenseChunk;
    auto wload = [&](int j, uint2 (&raw)[9]) {
        const uint8_t* c = wbase + (size_t) j * 288;
#pragma unroll
        for (int i = 0; i < 9; ++i) raw[i] = __ldg(reinterpret_cast<const uint2*>(c + po[i]));
    };
    auto wstore = [&](const uint2 (&raw)[9]) {
#pragma unroll
        for (int i = 0; i < 9; ++i) *reinterpret_cast<uint2*>(wmine + 256 * i + 8 * lane) = raw[i];
    };
    // the activations' staging, as variant 22's, the int8 values unscaled; their scales beside them
    constexpr int CPB = NT * 8, VPT = 4096 * NT / (kMmaWarps * 32), XW = VPT / 16;
    const int sc = tid % CPB, sp = tid / CPB;
    const uint8_t* xcol = x + (size_t) min(sc, ncols - 1) * kChunkBytes;
    int4 xq[XW];
    unsigned short xd = 0;
    auto fetch = [&](int j) {
        const uint8_t* xc = xcol + (size_t) j * ncols * kChunkBytes;
#pragma unroll
        for (int i = 0; i < XW; ++i) xq[i] = __ldg(reinterpret_cast<const int4*>(xc + sp * VPT) + i);
        xd = __ldg(reinterpret_cast<const unsigned short*>(xc + kDenseChunk) + sp * VPT / 32);
    };
    auto commit = [&](int b) {
        if (sp * VPT % 32 == 0) dsm[b][sp * VPT / 32 * CPB + sc] = __half2float(__ushort_as_half(xd));
#pragma unroll
        for (int u = 0; u < XW; ++u)
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const int4 q = xq[u];
                uint32_t k0, k1;
                act_pairs((uint32_t) (w ? q.y : q.x), (uint32_t) (w ? q.w : q.z), k0, k1);
                __half2 h0, h1, h2, h3;
                i8x4_to_half(k0, h0, h1);
                i8x4_to_half(k1, h2, h3);
                const int kq = sp * (VPT / 4) + 4 * u + 2 * w;
                *reinterpret_cast<uint2*>(bsm[b] + Sh::off(kq, sc / 8, sc % 8)) = make_uint2(h2_bits(h0), h2_bits(h1));
                *reinterpret_cast<uint2*>(bsm[b] + Sh::off(kq + 1, sc / 8, sc % 8)) = make_uint2(h2_bits(h2), h2_bits(h3));
            }
    };
    float part[NT][8][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) part[t][m][i] = 0.0f;
    uint2 raw[9];
    wload(0, raw);   // weights before the wait: they do not depend on the previous launch
    pdl_wait();
    fetch(0);
    commit(0);
    wstore(raw);
    __syncthreads();
    const int bcol = Sh::off(kc * Sh::KQC, 0, ab);
#pragma unroll 1
    for (int j = 0; j < chunks; ++j) {
        const int jn = min(j + 1, chunks - 1);   // the last chunk loads itself again: no branch
        const int b = NB == 2 ? (j & 1) : 0;
        wload(jn, raw);
        fetch(jn);
        mma4_group<NT>(wlane, bsm[b] + bcol, dsm[b] + 4 * kc * CPB + (lane & 2), part);
        if constexpr (NB == 2) {
            commit(b ^ 1);
            __syncwarp();      // every lane of the warp is done with its pieces of chunk j
        } else {
            __syncthreads();   // and every warp with chunk j's activations
            commit(0);
        }
        wstore(raw);
        __syncthreads();       // chunk j + 1 staged
    }
    store_exact<NT, EPI>(sg, seg, n_out, row0, lane, ncols, part);
}
template<int NT, int EPI>
void go_mma4(Segs sg, size_t rb, const uint8_t* x, int n_in, int ncols, cudaStream_t s) {
    constexpr int rows = Mma3Shape<NT>::ROWS;
    for (int i = 0; i < sg.n; ++i) sg.first[i + 1] = sg.first[i] + (sg.rows[i] + rows - 1) / rows;
    launch_pdl(dense_mma4_kernel<NT, EPI>, dim3((unsigned) sg.first[sg.n]), dim3(kMmaWarps * 32), 0, s, sg, rb, x, n_in, ncols);
}

// ---------------------------------------------------------------- variant 23, one tile: S warps an 8-row group
// With one warp a group (dense_mma4_kernel<1>) nvprof saw 43 % of the stalls waiting for data against 12 % for variant 22, for 19 %
// more instructions: 64 partial sums a lane leave no register to hold the weight words ahead, so each sub-block waits for its
// shared loads.  Here S warps share their 8 rows (the engine takes S = 2, blocks of 8 warps, 128 registers: 22.8 to 24.6 ms a
// forward of the 27B against 34.0 to 34.6 with one; 4 warps, blocks of 16 or other register bounds: 25.5 to 29.6): each quad-pair
// class (4 S of them) holds CL = 8 / S of dp4a's lanes, 64 / S partial sums a tile, the lane's weight words in registers.
// A warp loads its 8 rows' 8 / S blocks (288 / S bytes a row) as consecutive words and hands them over through shared memory.
// warp_sum's tree: 16 (and 8 with 4 warps) are the group's other warps (through shared memory at the end), the next two
// the classes of a warp (shuffles), the last ones the class's partials.  The same bits.
template<int NT, int S, int KW> struct Mma6Shape {       // KW warps a block
    static constexpr int CL = 8 / S;                        // dp4a lanes (sub-blocks of 16 values) a class
    static constexpr int ROWS = KW / S * 8;
    static constexpr int PADQ = NT == 1 ? 64 : 0, PADC = 32;   // a warp's classes on distinct banks, staged or read
    static constexpr int BUF = 128 * NT * 64 + 32 * PADQ + 4 * S * PADC;
    static constexpr bool DB = NT == 1;
    static constexpr int DS = S == 2 ? 20 : 24;             // floats from one q8 block's scales to the next
    static constexpr int SPAN = 72 / S;                     // words of a row's chunk a warp reads
    static constexpr int NL = (8 * SPAN + 31) / 32;         // its loads a lane
    static constexpr int NW = 1 + 2 * CL;                   // the words a lane works on: the block's scales, its codes
    __host__ __device__ static constexpr int off(int kq, int t, int col) {
        return kq * (NT * 64) + (kq >> 2) * PADQ + (kq / (4 * CL)) * PADC + t * 64 + col * 8;
    }
};
template<int NT, int S, int KW>
__device__ __forceinline__ void mma6_group(const uint32_t (&w)[Mma6Shape<NT, S, KW>::NW], int s0, const uint8_t* bg, const float* dg,
                                           float (&part)[NT][8 / S][8]) {
    using Sh = Mma6Shape<NT, S, KW>;
    auto at = [&](int dk) { return bg + dk * (NT * 64) + (dk >> 2) * Sh::PADQ; };
    float2 d0[NT], d1[NT];
#pragma unroll
    for (int s = 0; s < Sh::CL; ++s) {
        if ((s & 1) == 0)
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* d = dg + (s >> 1) * Sh::DS + 8 * t;
                d0[t] = *reinterpret_cast<const float2*>(d);
                d1[t] = *reinterpret_cast<const float2*>(d + 4);
            }
        const unsigned s2 = nvfp4_scale_h2(w[0] >> (8 * (s0 + s)));   // s0: the class's first sub-block in its 64-value block
        float acc[NT][8];
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            unsigned q0[2], q1[2];
            fp4_frags_clean(w[1 + 2 * s + k], s2, q0, q1);
            mma_kq<NT>(at(4 * s + 2 * k), q0[0], q0[1], acc);
            mma_kq<NT>(at(4 * s + 2 * k + 1), q1[0], q1[1], acc);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float2 dp = (i & 4) ? d1[t] : d0[t];
                part[t][s][i] = fmaf((i & 1) ? dp.y : dp.x, acc[t][i], part[t][s][i]);
            }
    }
}
template<int NT, int S, int KW, int MB, int EPI>
__global__ void __launch_bounds__(KW * 32, MB)
dense_mma6_kernel(const Segs sg, size_t row_bytes, const uint8_t* __restrict__ x, int n_in, int ncols) {
    using Sh = Mma6Shape<NT, S, KW>;
    constexpr int NB = Sh::DB ? 2 : 1, CL = Sh::CL;
    __shared__ __align__(16) uint8_t bsm[NB][Sh::BUF];
    __shared__ __align__(16) float dsm[NB][16 * Sh::DS];   // a chunk's activation scales: [q8 block][column]
    __shared__ __align__(16) uint32_t wsm[KW][32 * Sh::NL];
    int seg = 0;
#pragma unroll
    for (int i = 1; i < kDenseMaxSegs; ++i)
        if (i < sg.n && (int) blockIdx.x >= sg.first[i]) seg = i;
    const int n_out = sg.rows[seg];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, sub = warp % S;
    const int kc = (lane >> 2) & 3, ab = mma884_ab_index(lane), cls = 4 * sub + kc;   // the class: dp4a's lanes CL cls ..
    const int row0 = ((int) blockIdx.x - sg.first[seg]) * Sh::ROWS + (warp / S) * 8;
    // the warp's words of a chunk: its 8 rows' blocks 8 / S sub ..: word n = 32 i + lane is word n % SPAN of row n / SPAN
    const uint8_t* __restrict__ wbase = sg.w[seg];
    uint32_t po[Sh::NL];
#pragma unroll
    for (int i = 0; i < Sh::NL; ++i) {
        const int n = min(32 * i + lane, 8 * Sh::SPAN - 1), r = n / Sh::SPAN;
        po[i] = (uint32_t) min(row0 + r, n_out - 1) * (uint32_t) row_bytes + 4u * (uint32_t) (Sh::SPAN * sub + n - Sh::SPAN * r);
    }
    uint32_t* const wmine = wsm[warp];
    const int s0 = S == 4 ? 2 * (kc & 1) : 0;   // the class's first sub-block of its block (S 4: two classes a block)
    const uint32_t* const wlane = wmine + ab * Sh::SPAN + 9 * (S == 4 ? kc >> 1 : kc);   // its block's scale word
    const int chunks = n_in / kDenseChunk;
    auto wload = [&](int j, uint32_t (&raw)[Sh::NL]) {
        const uint8_t* c = wbase + (size_t) j * 288;
#pragma unroll
        for (int i = 0; i < Sh::NL; ++i) raw[i] = __ldg(reinterpret_cast<const uint32_t*>(c + po[i]));
    };
    auto wpass = [&](const uint32_t (&raw)[Sh::NL], uint32_t (&cur)[Sh::NW]) {   // the warp's words to its lanes
        __syncwarp();
#pragma unroll
        for (int i = 0; i < Sh::NL; ++i) wmine[32 * i + lane] = raw[i];
        __syncwarp();
        cur[0] = wlane[0];
#pragma unroll
        for (int i = 1; i < Sh::NW; ++i) cur[i] = wlane[2 * s0 + i];
        __syncwarp();
    };
    constexpr int CPB = NT * 8, VPT = 4096 * NT / (KW * 32), XW = VPT / 16;
    const int sc = tid % CPB, sp = tid / CPB;
    const uint8_t* xcol = x + (size_t) min(sc, ncols - 1) * kChunkBytes;
    int4 xq[XW];
    unsigned short xd = 0;
    auto fetch = [&](int j) {
        const uint8_t* xc = xcol + (size_t) j * ncols * kChunkBytes;
#pragma unroll
        for (int i = 0; i < XW; ++i) xq[i] = __ldg(reinterpret_cast<const int4*>(xc + sp * VPT) + i);
        xd = __ldg(reinterpret_cast<const unsigned short*>(xc + kDenseChunk) + sp * VPT / 32);
    };
    auto commit = [&](int b) {
        if (sp * VPT % 32 == 0) dsm[b][sp * VPT / 32 * Sh::DS + sc] = __half2float(__ushort_as_half(xd));
#pragma unroll
        for (int u = 0; u < XW; ++u)
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const int4 q = xq[u];
                uint32_t k0, k1;
                act_pairs((uint32_t) (w ? q.y : q.x), (uint32_t) (w ? q.w : q.z), k0, k1);
                __half2 h0, h1, h2, h3;
                i8x4_to_half(k0, h0, h1);
                i8x4_to_half(k1, h2, h3);
                const int kq = sp * (VPT / 4) + 4 * u + 2 * w;
                *reinterpret_cast<uint2*>(bsm[b] + Sh::off(kq, sc / 8, sc % 8)) = make_uint2(h2_bits(h0), h2_bits(h1));
                *reinterpret_cast<uint2*>(bsm[b] + Sh::off(kq + 1, sc / 8, sc % 8)) = make_uint2(h2_bits(h2), h2_bits(h3));
            }
    };
    float part[NT][CL][8];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int m = 0; m < CL; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) part[t][m][i] = 0.0f;
    uint32_t raw[Sh::NL], cur[Sh::NW];
    wload(0, raw);   // weights before the wait: they do not depend on the previous launch
    pdl_wait();
    fetch(0);
    commit(0);
    wpass(raw, cur);
    __syncthreads();
    const int bcol = Sh::off(4 * CL * cls, 0, ab);
    const int dcol = cls * (CL / 2) * Sh::DS + (lane & 2);   // the class's q8 blocks (CL / 2 of them), the lane's first column
#pragma unroll 1
    for (int j = 0; j < chunks; ++j) {
        const int jn = min(j + 1, chunks - 1);   // the last chunk loads itself again: no branch
        const int b = NB == 2 ? (j & 1) : 0;
        wload(jn, raw);
        fetch(jn);
        mma6_group<NT, S, KW>(cur, s0, bsm[b] + bcol, dsm[b] + dcol, part);
        if constexpr (NB == 2) {
            commit(b ^ 1);
        } else {
            __syncthreads();   // every warp is done with chunk j's activations
            commit(0);
        }
        wpass(raw, cur);
        __syncthreads();       // chunk j + 1 staged
    }
    // xor 16 (and 8): the group's other warps, a few partial sums at a time through the staging buffer
    float* ex = reinterpret_cast<float*>(bsm[0]);
    constexpr int FR = KW == 16 ? 8 : 16;   // floats a thread a round (16 KB)
    auto cross = [&](int partner) {
#pragma unroll
        for (int k = 0; k < NT * CL * 8; k += FR) {   // partial k: tile k / (8 CL), lane k / 8 % CL, cell k % 8
#pragma unroll
            for (int u = k; u < k + FR && u < NT * CL * 8; ++u) ex[(u - k) * (KW * 32) + tid] = part[u / (8 * CL)][u / 8 % CL][u % 8];
            __syncthreads();
#pragma unroll
            for (int u = k; u < k + FR && u < NT * CL * 8; ++u) part[u / (8 * CL)][u / 8 % CL][u % 8] += ex[(u - k) * (KW * 32) + (tid ^ partner)];
            __syncthreads();
        }
    };
    if constexpr (S == 4) cross(64);   // class ^ 8: two warps on
    cross(32);                         // S 2: class ^ 4 (xor 16); S 4: class ^ 4 (xor 8)
    const float* sc_ = sg.scale[seg];
    float* y = sg.y[seg];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float p[CL];
#pragma unroll
            for (int m = 0; m < CL; ++m) {
                p[m] = part[t][m][i];
                p[m] += __shfl_xor_sync(0xffffffffu, p[m], 8);
                p[m] += __shfl_xor_sync(0xffffffffu, p[m], 4);
            }
            if constexpr (CL == 4) {
                p[0] += p[2];
                p[1] += p[3];
            }
            const float sum = p[0] + p[1];
            const int row = row0 + mma884_c_row(lane, i), col = 8 * t + mma884_c_col(lane, i);
            if (sub == 0 && kc == 0 && row < n_out && col < ncols) {
                const size_t o = (size_t) col * n_out + row;
                const float v = sc_ ? __fmul_rn(sum, *sc_) : sum;
                if constexpr (EPI == EPI_STORE) y[o] = v;
                else sg.resid[o] = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sg.resid[o]), v));
            }
        }
}
template<int NT, int S, int KW, int MB, int EPI>
void go_mma6(Segs sg, size_t rb, const uint8_t* x, int n_in, int ncols, cudaStream_t s) {
    constexpr int rows = Mma6Shape<NT, S, KW>::ROWS;
    for (int i = 0; i < sg.n; ++i) sg.first[i + 1] = sg.first[i] + (sg.rows[i] + rows - 1) / rows;
    launch_pdl(dense_mma6_kernel<NT, S, KW, MB, EPI>, dim3((unsigned) sg.first[sg.n]), dim3(KW * 32), 0, s, sg, rb, x, n_in, ncols);
}

// variant 22's offsets are 32-bit: a matrix of NVFP4 rows within 4 GB
bool mma3_ok(const Segs& sg, size_t rb) {
    for (int i = 0; i < sg.n; ++i)
        if ((size_t) sg.rows[i] * rb >= (size_t) 0xFFFFFFFFu) return false;
    return mma_ok(sg);
}

template<int EPI>
void launch_segs(int t, const Segs& sg, const void* x, int n_in, int ncols, cudaStream_t s) {
    const size_t rb = t == kNvfp4 ? (size_t) (n_in / 64) * sizeof(block_nvfp4) : (size_t) (n_in / 32) * sizeof(block_q8_0);
    int rows = 0;
    for (int i = 0; i < sg.n; ++i) rows += sg.rows[i];
    int r = rows_per_warp(t, ncols, rows);
    if (t == kQ8_0 && g_rows_per_warp == 0) {   // (Lapilli) few columns: the look-ahead kernel
        const int a = ahead_variant(ncols, rows, n_in);
        if (a > 0 && by_ahead<EPI>(ncols, a, sg, rb, (const uint8_t*) x, n_in, s)) return;
    }
    if (r == 23) {   // the tensor cores, dp4a's bits
        if (t == kNvfp4 && mma3_ok(sg, rb)) {
            if (ncols <= 8) go_mma6<1, 2, 8, 2, EPI>(sg, rb, (const uint8_t*) x, n_in, ncols, s);
            else go_mma4<2, EPI>(sg, rb, (const uint8_t*) x, n_in, ncols, s);
            return;
        }
        r = table_dp4a(t, ncols, rows);   // Q8_0, a matrix not 8-byte aligned, or past 4 GB: the same bits without the tensor cores
    }
    if (r == 22 && (t != kNvfp4 || !mma3_ok(sg, rb))) r = 21;   // variant 22 is NVFP4's; Q8_0 keeps 21
    if (r == 22) {
        if (ncols <= 8) go_mma3<1, EPI>(sg, rb, (const uint8_t*) x, n_in, ncols, s);
        else go_mma3<2, EPI>(sg, rb, (const uint8_t*) x, n_in, ncols, s);
        return;
    }
    if (r == 21 && !mma_ok(sg)) {
        static bool told = false;   // said once: the engine's matrices are expected aligned
        if (!told) basalt::log::warn("basalt", "dense_mmvq: a matrix not 8-byte aligned, the dp4a variants instead of the tensor cores");
        told = true;
        r = table_dp4a(t, ncols, rows);
    }
    if (r == 21) {   // the tensor cores
        if (t == kNvfp4) launch_mma<kNvfp4, EPI>(sg, rb, (const uint8_t*) x, n_in, ncols, s);
        else launch_mma<kQ8_0, EPI>(sg, rb, (const uint8_t*) x, n_in, ncols, s);
        return;
    }
    if (t == kNvfp4) by_rows<kNvfp4, EPI>(ncols, r, sg, rb, (const uint8_t*) x, n_in, s);
    else by_rows<kQ8_0, EPI>(ncols, r, sg, rb, (const uint8_t*) x, n_in, s);
}
bool dense_args_ok(const char* what, int t, int n_in, int ncols) {
    if (dense_mmvq_supported(t) && n_in % kDenseChunk == 0 && ncols >= 1 && ncols <= kDenseMaxRows) return true;
    basalt::log::error("basalt", "%s: type %d, %d inputs, %d columns is not supported", what, t, n_in, ncols);
    std::exit(1);
}

}  // namespace

bool dense_mmvq_supported(int t) noexcept { return t == kQ8_0 || t == kNvfp4; }
bool dense_mmvq_faster(int t, int ncols) noexcept {
    return dense_mmvq_supported(t) && ncols >= 1 && ncols <= kDenseMaxRows && kRows[t == kNvfp4 ? 0 : 1][ncols] > 0;
}
size_t dense_q8_bytes(int64_t n_cols, int64_t n_rows) noexcept {
    return (size_t) n_rows * (size_t) ((n_cols + kDenseChunk - 1) / kDenseChunk) * kChunkBytes;
}
void dense_mmvq_set_rows_per_warp(int r) { g_rows_per_warp = r; }
void dense_mmvq_set_mma_split(int qs) { g_mma_qs = qs; }
void dense_mmvq_set_tensor_cores(bool on) { g_mma_on = on; }
void dense_mmvq_set_exact(bool on) { g_exact_on = on; }

void dense_quantize_q8(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    if (n_cols % kDenseChunk != 0) {
        basalt::log::error("basalt", "dense_quantize_q8: %lld columns", (long long) n_cols);
        std::exit(1);
    }
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    dense_quantize_q8_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (uint8_t*) y, n, (int) n_cols,
                                                                                            (int) n_rows);
    check("dense_quantize_q8");
}

void dense_mmvq(int t, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, void* stream) {
    const DenseSeg one{w, n_out, nullptr, y};
    dense_mmvq_segs(t, &one, 1, x, n_in, ncols, stream);
}

void dense_mmvq_segs(int t, const DenseSeg* segs, int n_segs, const void* x, int n_in, int ncols, void* stream) {
    dense_args_ok("dense_mmvq", t, n_in, ncols);
    if (n_segs < 1 || n_segs > kDenseMaxSegs) {
        basalt::log::error("basalt", "dense_mmvq: %d matrices in one launch", n_segs);
        std::exit(1);
    }
    Segs sg{};
    sg.n = n_segs;
    for (int i = 0; i < n_segs; ++i) {
        sg.w[i] = (const uint8_t*) segs[i].w;
        sg.y[i] = segs[i].y;
        sg.scale[i] = segs[i].scale;
        sg.rows[i] = segs[i].rows;
    }
    launch_segs<EPI_STORE>(t, sg, x, n_in, ncols, (cudaStream_t) stream);
    check("dense_mmvq");
}

void dense_mmvq_add_bf16(int t, const void* w, const float* scale, const void* x, uint16_t* resid, int n_in, int n_out,
                         int ncols, void* stream) {
    dense_args_ok("dense_mmvq_add_bf16", t, n_in, ncols);
    Segs sg{};
    sg.n = 1;
    sg.w[0] = (const uint8_t*) w;
    sg.scale[0] = scale;
    sg.rows[0] = n_out;
    sg.resid = reinterpret_cast<__nv_bfloat16*>(resid);
    launch_segs<EPI_ADD_BF16>(t, sg, x, n_in, ncols, (cudaStream_t) stream);
    check("dense_mmvq_add_bf16");
}

void dense_norm_quantize(const uint16_t* x, const float* w, float* xn, float eps, int64_t n_rows, int64_t n_cols, void* y,
                         void* stream) {
    if (n_cols % kDenseChunk != 0) {
        basalt::log::error("basalt", "dense_norm_quantize: %lld columns", (long long) n_cols);
        std::exit(1);
    }
    if (n_rows <= 0) return;
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    const cudaStream_t s = (cudaStream_t) stream;
    switch (n_cols) {
        case 2048: dense_norm_quantize_n_kernel<4><<<(unsigned) n_rows, 512, 0, s>>>(xb, w, xn, eps, (uint8_t*) y, (int) n_rows); break;
        case 2560: dense_norm_quantize_n_kernel<5><<<(unsigned) n_rows, 512, 0, s>>>(xb, w, xn, eps, (uint8_t*) y, (int) n_rows); break;
        case 5120: dense_norm_quantize_n_kernel<10><<<(unsigned) n_rows, 512, 0, s>>>(xb, w, xn, eps, (uint8_t*) y, (int) n_rows); break;
        default: dense_norm_quantize_kernel<<<(unsigned) n_rows, 512, 0, s>>>(xb, w, xn, (int) n_cols, eps, (uint8_t*) y, (int) n_rows);
    }
    check("dense_norm_quantize");
}

void dense_swiglu_quantize(const float* g, const float* u, const float* sg, const float* su, int64_t n_rows, int64_t width,
                           void* y, void* stream) {
    if (width % kDenseChunk != 0) {
        basalt::log::error("basalt", "dense_swiglu_quantize: width %lld", (long long) width);
        std::exit(1);
    }
    const long long n = (long long) n_rows * width;
    if (n <= 0) return;
    dense_swiglu_quantize_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(g, u, sg, su, n, (int) width,
                                                                                                (int) n_rows, (uint8_t*) y);
    check("dense_swiglu_quantize");
}

}  // namespace basalt::kernels
