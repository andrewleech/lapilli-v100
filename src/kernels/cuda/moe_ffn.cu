// src/kernels/cuda/moe_ffn.cu - the routed-expert FFN steps of moe_ffn.hpp.
//
// The expert products run on INT8 dot products (dp4a): the activations are rounded to INT8 with a scale per 16 values, in the
// order the weights' nibbles come (so a 32-bit word of weights meets four activations per half), and an E2M1 code becomes
// twice its value as an INT8 through two byte permutes.  A group's integer sum scales by the weight's UE4M3 scale, half
// (for the doubled codes) and the activation scale; the tensor scale applies once at the end.
// (Lapilli) A V100's decode windows keep these products: upstream's tensor-core ones (moe_tile.cu, expert_tile.cuh) have
// no body below sm_90.
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/weight_load.cuh"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels::moe {
namespace {

constexpr int kWarps = 4;              // warps of an expert-product block
constexpr int kRowsPerWarp = 4;        // output rows a warp computes
constexpr int kRowsPerBlock = kWarps * kRowsPerWarp;
constexpr int kMaxExperts = 512;       // top_k's shared probabilities
constexpr int kMaxUsed = 16;

// half the value of a UE4M3 code (the codes of finite scales: below 127): 2^-10 m for the subnormals, (8 + m) 2^(e - 11) else.
// (Lapilli, V100) without I2F nor branches: a normal code's float is the code's bits moved into place, a subnormal's those of
// 2^-7 (1 + m / 8) less 2^-7 (exact).
__device__ __forceinline__ float ue4m3_half(unsigned c) {
    const float sub = __uint_as_float((c << 20) + 0x3C000000u) - 0.0078125f, nor = __uint_as_float((c << 20) + 0x3B800000u);
    return c < 8u ? sub : nor;
}

// (Lapilli, V100) an integer dot product as a float without I2F (half the rate of an FADD there): the chain starts at the bits
// of 1.5 2^23, whose ulp is 1, and the same number comes off in float: exact for every |sum| < 2^22.
constexpr int kSumBias = 0x4B400000;             // 12582912.0f
__device__ __forceinline__ float biased_sum(int s) { return __int_as_float(s) - 12582912.0f; }

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// E2M1 codes (the nibbles of a word, the lowest first) as INT8 holding twice their values (0 1 2 3 4 6 8 12, then negated): the
// byte of the positive or the negative table, as llama.cpp's get_int_from_table_16 (vecdotq.cuh, MIT, see THIRD_PARTY_LICENSES)
// picks it ((Lapilli) __vsub4 on a sign mask is emulated on a V100)
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned s) {   // __byte_perm on a clean selector (no mask)
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ int2 e2m1x8_s8(unsigned w) {   // a word's eight codes, .x its nibbles 0-3, .y 4-7
    const unsigned m = w & 0x77777777u, sel = 0x32103210u | ((w >> 1) & 0x44444444u), m1 = m >> 16, sel1 = sel >> 16;
    const unsigned p0 = prmt(0x03020100u, 0x0C080604u, m), n0 = prmt(0xFDFEFF00u, 0xF4F8FAFCu, m);
    const unsigned p1 = prmt(0x03020100u, 0x0C080604u, m1), n1 = prmt(0xFDFEFF00u, 0xF4F8FAFCu, m1);
    return make_int2((int) prmt(p0, n0, sel), (int) prmt(p1, n1, sel1));
}

// one 16-value group's integer dot product, as a float: its two code words against 16 INT8 activations in the weights'
// nibble order (16-byte aligned)
__device__ __forceinline__ float group_dot(unsigned wa, unsigned wb, const int* __restrict__ xq4) {
    const int4 a = *reinterpret_cast<const int4*>(xq4);
    const int2 va = e2m1x8_s8(wa), vb = e2m1x8_s8(wb);
    int acc = __dp4a(va.x, a.x, kSumBias);
    acc = __dp4a(va.y, a.y, acc);
    acc = __dp4a(vb.x, a.z, acc);
    return biased_sum(__dp4a(vb.y, a.w, acc));
}

// Rows of `cols` values (cols / 64 blocks of 36 bytes) of x against the activations in shared memory (INT8 in the nibble
// order, a scale per group), one block a lane.  ((Lapilli) In shared memory the groups lie [group of a block][block]: a warp's
// lanes then read 32 consecutive pieces of 16 bytes (or 32 floats), without a bank conflict; by blocks they were 64 bytes
// apart, 16 of the 32 lanes on the same banks.)
__device__ __forceinline__ float row_dot(const uint8_t* __restrict__ row, int blocks, const int8_t* xq, const float* xs, int lane) {
    float sum = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(row + (size_t) b * 36);
        uint32_t v[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) v[i] = __ldg(w + i);   // (Lapilli) the read-only path: plain loads were LDG.E.SYS here
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gi = group_dot(v[1 + 2 * s], v[2 + 2 * s], reinterpret_cast<const int*>(xq + 16 * (s * blocks + b)));
            sum += gi * (ue4m3_half((v[0] >> (8 * s)) & 0xFF) * xs[s * blocks + b]);
        }
    }
    return warp_sum(sum);
}

// (Lapilli, V100) A row's 36-byte block as loaded: five aligned 8-byte words hold its nine 4-byte ones (they start at the first or
// the second of them by the block), so that a row's loads are five wide ones and not nine; nothing waits for them until they are
// used: a warp has its next row on its way while it computes one.  8-byte aligned rows.
struct Raw36 {
    uint2 w[5];
};
__device__ __forceinline__ Raw36 fetch36(const uint8_t* row, int b) {
    const uint2* p = reinterpret_cast<const uint2*>(row + b * 36 - 4 * (b & 1));
    Raw36 r;
#pragma unroll
    for (int i = 0; i < 5; ++i) r.w[i] = basalt::volta::ldg_weight(p + i);
    return r;
}
__device__ __forceinline__ void words36(const Raw36& r, int b, uint32_t (&v)[9]) {
    const bool odd = b & 1;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const uint32_t even_w = (i & 1) ? r.w[i >> 1].y : r.w[i >> 1].x, odd_w = (i & 1) ? r.w[(i + 1) >> 1].x : r.w[i >> 1].y;
        v[i] = odd ? odd_w : even_w;
    }
}
__device__ __forceinline__ bool rows_ahead(const Experts& e, const uint8_t* blob) {   // a lane a block of every row, 8-byte aligned rows
    return e.hidden == 2048 && e.ff % kRowsPerBlock == 0 && ((uintptr_t) blob & 7) == 0;
}

// 16 values (16-byte aligned) rounded to INT8 with their scale amax / 127, stored in the order v0 v8 v1 v9, then the same pairs up to v7 v15
__device__ __forceinline__ void quantize_group(const float* __restrict__ x16, int8_t* __restrict__ q16, float* __restrict__ scale) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f = reinterpret_cast<const float4*>(x16)[i];
        v[4 * i] = f.x; v[4 * i + 1] = f.y; v[4 * i + 2] = f.z; v[4 * i + 3] = f.w;
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    *scale = amax / 127.0f;
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    uint32_t out[4];
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t word = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int slot = 4 * w + b, src = (slot & 1) ? (slot >> 1) + 8 : (slot >> 1);
            word |= (uint32_t) (uint8_t) (int8_t) __float2int_rn(v[src] * inv) << (8 * b);
        }
        out[w] = word;
    }
    *reinterpret_cast<uint4*>(q16) = make_uint4(out[0], out[1], out[2], out[3]);
}

// The routed experts' chain (router, top-k, quantize, gate/up, down) runs as programmatic dependents: each kernel waits for
// the one before it first (the router after loading its constant weights), then lets the next start.
__global__ void quantize_kernel(const float* __restrict__ x, int groups, int8_t* __restrict__ q, float* __restrict__ s) {
    pdl_wait();
    pdl_launch_dependents();
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < groups) quantize_group(x + (size_t) g * 16, q + (size_t) g * 16, s + g);
}

// gate and up of expert idx[p] over x_t: a block computes kRowsPerBlock output rows (a warp kRowsPerWarp of them, both matrices)
__global__ void __launch_bounds__(32 * kWarps) gate_up_kernel(Experts e, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                                              const int32_t* __restrict__ idx, int n_used, float* __restrict__ h) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + e.hidden);
    const int p = blockIdx.y, t = p / n_used, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int blocks = e.hidden / 64;
    for (int i = threadIdx.x; i < e.hidden / 16; i += blockDim.x) {   // group i: group i % 4 of block i / 4
        const int at = (i & 3) * blocks + (i >> 2);
        reinterpret_cast<uint4*>(sq)[at] = __ldg(reinterpret_cast<const uint4*>(xq + (size_t) t * e.hidden) + i);
        ss[at] = __ldg(xs + (size_t) t * (e.hidden / 16) + i);
    }
    __syncthreads();
    const uint8_t* blob = e.base + (size_t) idx[p] * e.blob;
    const size_t row_bytes = (size_t) (e.hidden / 64) * 36, mat = (size_t) e.ff * row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + 3 * mat);
    const float s_gate = tail[0], s_up = tail[1];
#pragma unroll
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int r = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp + j;
        if (r >= e.ff) break;
        const float g = row_dot(blob + (size_t) r * row_bytes, e.hidden / 64, sq, ss, lane) * s_gate;
        const float u = row_dot(blob + mat + (size_t) r * row_bytes, e.hidden / 64, sq, ss, lane) * s_up;
        if (lane == 0) h[(size_t) p * e.ff + r] = silu(g) * u;
    }
}

// down of expert idx[p] over h_p (rounded to INT8 here, once per block): a lane a group of 16 of the ff inputs
__global__ void __launch_bounds__(32 * kWarps) down_kernel(Experts e, const float* __restrict__ h, const int32_t* __restrict__ idx,
                                                           float* __restrict__ y) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + e.ff);
    const int p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (threadIdx.x < e.ff / 16) quantize_group(h + (size_t) p * e.ff + 16 * threadIdx.x, sq + 16 * threadIdx.x, ss + threadIdx.x);
    __syncthreads();
    const uint8_t* blob = e.base + (size_t) idx[p] * e.blob;
    const size_t gu_row = (size_t) (e.hidden / 64) * 36, row_bytes = (size_t) (e.ff / 64) * 36;
    const uint8_t* down = blob + 2 * (size_t) e.ff * gu_row;
    const float s_down = reinterpret_cast<const float*>(down + (size_t) e.hidden * row_bytes)[2];
#pragma unroll
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int c = blockIdx.x * kRowsPerBlock + warp * kRowsPerWarp + j;
        if (c >= e.hidden) break;
        float sum = 0.0f;
        for (int g = lane; g < e.ff / 16; g += 32) {
            const uint8_t* blk = down + (size_t) c * row_bytes + (size_t) (g >> 2) * 36;
            const unsigned sc = (unsigned) __ldg(blk + (g & 3));
            const uint32_t* w = reinterpret_cast<const uint32_t*>(blk + 4 + 8 * (g & 3));
            const float gi = group_dot(__ldg(w), __ldg(w + 1), reinterpret_cast<const int*>(sq + 16 * g));
            sum += gi * (ue4m3_half(sc) * ss[g]);
        }
        sum = warp_sum(sum);
        if (lane == 0) y[(size_t) p * e.hidden + c] = sum * s_down;
    }
}

// ---------------------------------------------------------------- (Lapilli, V100) a window's pairs by expert
// gate_up and down read an expert's weights once per PAIR (token, expert): on a V100 the weights' bytes are nearly all of
// their time, and the rows of a window share experts.  Here the pairs are grouped into UNITS, an expert and up to kUnitCols
// of the window's pairs that use it (quantize_units_kernel's first block makes them while the others round the rows), and
// a block reads the expert's rows once for the unit's columns.  Per column the same integer dot products, the same float
// expressions in the same order as row_dot and down_kernel: each pair's values are bitwise the per-pair kernels',
// whatever its unit (moe_ffn_parity checks it).
constexpr int kUnitCols = 8;     // the pairs of a unit
constexpr int kUnitHead = 16;    // units[0] is their count; record u (expert, pairs, the pairs) is at kUnitHead + u kUnitRec
constexpr int kUnitRec = 2 + kUnitCols;
constexpr int kUnitPairs = 2048;     // the most pairs a grouping takes
constexpr int kUnitWindow = 160;     // up to these (a window), each pair is placed against every other; past them, by counts
constexpr int kUnitExperts = 1024;   // the most experts of a count
constexpr int kDownRowsPerWarp = 8;

__global__ void __launch_bounds__(128) quantize_units_kernel(const float* __restrict__ x, int groups, int8_t* __restrict__ q,
                                                             float* __restrict__ s, const int32_t* __restrict__ idx, int pairs,
                                                             int32_t* __restrict__ units) {
    __shared__ int32_t se[kUnitWindow];                  // pair i's expert,
    __shared__ int16_t place[kUnitWindow], col[kUnitWindow];   // its place among the pairs by (expert, pair), its rank in its expert
    pdl_wait();
    pdl_launch_dependents();
    if (blockIdx.x > 0) {
        const int g = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
        if (g < groups) quantize_group(x + (size_t) g * 16, q + (size_t) g * 16, s + g);
        return;
    }
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) se[i] = idx[i];
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const int e = se[i];
        int before = 0, same = 0;
#pragma unroll 8
        for (int j = 0; j < pairs; ++j) {
            const int f = se[j], eq = f == e && j < i;
            before += (f < e) | eq;
            same += eq;
        }
        place[i] = (int16_t) before;
        col[i] = (int16_t) same;
    }
    __syncthreads();
    int total = 0;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        // pair i's unit starts at the place of its first pair; its number is the count of units that start before
        const int c = col[i] % kUnitCols, lead = place[i] - c, e = se[i];
        int u = 0, n = 0;
#pragma unroll 8
        for (int j = 0; j < pairs; ++j) {
            const int at = place[j], first = col[j] % kUnitCols == 0;
            u += first & (at < lead);
            n += (at >= lead) & (at < lead + kUnitCols) & (se[j] == e);
        }
        int32_t* rec = units + kUnitHead + (size_t) u * kUnitRec;
        if (c == 0) {
            rec[0] = e;
            rec[1] = n;
        }
        rec[2 + c] = i;
    }
    if (threadIdx.x == 0) {
        for (int j = 0; j < pairs; ++j) total += col[j] % kUnitCols == 0;
        units[0] = total;
    }
}

// the same for a chunk's pairs: an expert's pairs counted (in the order the threads meet them: a pair's values do not depend
// on its unit), the units of the experts before it summed, then each pair written where it belongs
__global__ void __launch_bounds__(128) quantize_units_chunk_kernel(const float* __restrict__ x, int groups, int8_t* __restrict__ q,
                                                                   float* __restrict__ s, const int32_t* __restrict__ idx, int pairs,
                                                                   int n_expert, int32_t* __restrict__ units) {
    __shared__ int32_t cnt[kUnitExperts], first[kUnitExperts];
    pdl_wait();
    pdl_launch_dependents();
    if (blockIdx.x > 0) {
        const int g = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
        if (g < groups) quantize_group(x + (size_t) g * 16, q + (size_t) g * 16, s + g);
        return;
    }
    constexpr int kEach = kUnitPairs / 128;
    int rank[kEach];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x, k = 0; i < pairs; i += blockDim.x, ++k) rank[k] = atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) {
        int u = 0;
        for (int f = 0; f < e; ++f) u += (cnt[f] + kUnitCols - 1) / kUnitCols;
        first[e] = u;
    }
    __syncthreads();
    for (int i = threadIdx.x, k = 0; i < pairs; i += blockDim.x, ++k) {
        const int e = idx[i], c = rank[k] % kUnitCols;
        int32_t* rec = units + kUnitHead + (size_t) (first[e] + rank[k] / kUnitCols) * kUnitRec;
        if (c == 0) {
            rec[0] = e;
            rec[1] = min(kUnitCols, cnt[e] - rank[k]);
        }
        rec[2 + c] = i;
    }
    if (threadIdx.x == 0) units[0] = first[n_expert - 1] + (cnt[n_expert - 1] + kUnitCols - 1) / kUnitCols;
}

// row_dot for the n columns of a unit (NC >= n the compiled width: a column c <= NC / 2 always has its pair): the weights
// decoded once, then per column row_dot's integer sums, floats and warp_sum
template <int NC>
__device__ __forceinline__ void row_dots(const uint8_t* __restrict__ row, int blocks, const int8_t* xq, const float* xs, int hidden,
                                         int n, int lane, float (&sum)[NC]) {
#pragma unroll
    for (int c = 0; c < NC; ++c) sum[c] = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(row + (size_t) b * 36);
        uint32_t v[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) v[i] = __ldg(w + i);   // (Lapilli) the read-only path: plain loads were LDG.E.SYS here
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t wa = v[1 + 2 * s], wb = v[2 + 2 * s];
            const int2 va = e2m1x8_s8(wa), vb = e2m1x8_s8(wb);
            const float u = ue4m3_half((v[0] >> (8 * s)) & 0xFF);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c <= NC / 2 || c < n) {
                    const int4 a = *reinterpret_cast<const int4*>(xq + c * hidden + 16 * (s * blocks + b));
                    int acc = __dp4a(va.x, a.x, kSumBias);
                    acc = __dp4a(va.y, a.y, acc);
                    acc = __dp4a(vb.x, a.z, acc);
                    acc = __dp4a(vb.y, a.w, acc);
                    sum[c] += biased_sum(acc) * (u * xs[c * (hidden / 16) + s * blocks + b]);
                }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c <= NC / 2 || c < n) sum[c] = warp_sum(sum[c]);
}

// row_dots on a fetched row of 32 blocks (a lane a block)
template <int NC>
__device__ __forceinline__ void row_dots(const Raw36& raw, int blocks, const int8_t* xq, const float* xs, int hidden, int n, int b,
                                         float (&sum)[NC]) {
    uint32_t v[9];
    words36(raw, b, v);
#pragma unroll
    for (int c = 0; c < NC; ++c) sum[c] = 0.0f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint32_t wa = v[1 + 2 * s], wb = v[2 + 2 * s];
        const int2 va = e2m1x8_s8(wa), vb = e2m1x8_s8(wb);
        const float u = ue4m3_half((v[0] >> (8 * s)) & 0xFF);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c <= NC / 2 || c < n) {
                const int4 a = *reinterpret_cast<const int4*>(xq + c * hidden + 16 * (s * blocks + b));
                int acc = __dp4a(va.x, a.x, kSumBias);
                acc = __dp4a(va.y, a.y, acc);
                acc = __dp4a(vb.x, a.z, acc);
                acc = __dp4a(vb.y, a.w, acc);
                sum[c] += biased_sum(acc) * (u * xs[c * (hidden / 16) + s * blocks + b]);
            }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (c <= NC / 2 || c < n) sum[c] = warp_sum(sum[c]);
}
// gate_up_rows with the next row's loads sent before a row's products (rg, ru: the warp's first row, sent before the activations
// are staged), in a compact loop: all its rows sent and computed at once were 240 KiB of code, 50 % slower in a window
template <int NC>
__device__ __forceinline__ void gate_up_ahead(const Experts& e, const uint8_t* blob, const int32_t* rec, int n, int row_chunk, const int8_t* sq,
                                              const float* ss, Raw36 rg, Raw36 ru, float* __restrict__ h) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, blocks = e.hidden / 64;
    const size_t row_bytes = (size_t) blocks * 36, mat = (size_t) e.ff * row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + 3 * mat);
    const float s_gate = tail[0], s_up = tail[1];
    const int pair = lane < n ? rec[2 + lane] : 0;   // lane c stores column c
    const int r0 = row_chunk * kRowsPerBlock + warp * kRowsPerWarp;
#pragma unroll 1
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const uint8_t* next = blob + (size_t) (r0 + min(j + 1, kRowsPerWarp - 1)) * row_bytes;   // the last row again: no branch
        const Raw36 ng = fetch36(next, lane), nu = fetch36(next + mat, lane);
        float g[NC], u[NC];
        row_dots<NC>(rg, blocks, sq, ss, e.hidden, n, lane, g);
        row_dots<NC>(ru, blocks, sq, ss, e.hidden, n, lane, u);
        rg = ng;
        ru = nu;
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (lane == c && c < n) h[(size_t) pair * e.ff + r0 + j] = silu(g[c] * s_gate) * (u[c] * s_up);
    }
}

template <int NC>
__device__ __forceinline__ void gate_up_rows(const Experts& e, const uint8_t* blob, const int32_t* rec, int n, int row_chunk,
                                             const int8_t* sq, const float* ss, float* __restrict__ h) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t row_bytes = (size_t) (e.hidden / 64) * 36, mat = (size_t) e.ff * row_bytes;
    const float* tail = reinterpret_cast<const float*>(blob + 3 * mat);
    const float s_gate = tail[0], s_up = tail[1];
    const int pair = lane < n ? rec[2 + lane] : 0;   // lane c stores column c
#pragma unroll 1
    for (int j = 0; j < kRowsPerWarp; ++j) {
        const int r = row_chunk * kRowsPerBlock + warp * kRowsPerWarp + j;
        if (r >= e.ff) break;
        float g[NC], u[NC];
        row_dots<NC>(blob + (size_t) r * row_bytes, e.hidden / 64, sq, ss, e.hidden, n, lane, g);
        row_dots<NC>(blob + mat + (size_t) r * row_bytes, e.hidden / 64, sq, ss, e.hidden, n, lane, u);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (lane == c && c < n) h[(size_t) pair * e.ff + r] = silu(g[c] * s_gate) * (u[c] * s_up);
    }
}

// gate_up for the units: block (x: kRowsPerBlock output rows, y: unit)
__global__ void __launch_bounds__(32 * kWarps) gate_up_units_kernel(Experts e, const int8_t* __restrict__ xq, const float* __restrict__ xs,
                                                                    const int32_t* __restrict__ units, int n_used, float* __restrict__ h) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    if ((int) blockIdx.y >= units[0]) return;
    const int32_t* rec = units + kUnitHead + (size_t) blockIdx.y * kUnitRec;
    const int n = rec[1];
    const uint8_t* blob = e.base + (size_t) rec[0] * e.blob;
    const bool ahead = rows_ahead(e, blob);   // (Lapilli)
    Raw36 rg, ru;
    if (ahead) {
        const size_t row_bytes = (size_t) (e.hidden / 64) * 36;
        const uint8_t* row = blob + (size_t) ((int) blockIdx.x * kRowsPerBlock + (int) (threadIdx.x >> 5) * kRowsPerWarp) * row_bytes;
        rg = fetch36(row, threadIdx.x & 31);
        ru = fetch36(row + (size_t) e.ff * row_bytes, threadIdx.x & 31);
    }
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + (size_t) n * e.hidden);
    for (int c = 0; c < n; ++c) {
        const size_t t = (size_t) (rec[2 + c] / n_used);
        for (int i = threadIdx.x; i < e.hidden / 16; i += blockDim.x) {
            const int at = (i & 3) * (e.hidden / 64) + (i >> 2);
            reinterpret_cast<uint4*>(sq + c * e.hidden)[at] = __ldg(reinterpret_cast<const uint4*>(xq + t * e.hidden) + i);
            ss[c * (e.hidden / 16) + at] = __ldg(xs + t * (e.hidden / 16) + i);
        }
    }
    __syncthreads();
    if (ahead) {
        if (n == 1) gate_up_ahead<1>(e, blob, rec, n, blockIdx.x, sq, ss, rg, ru, h);
        else if (n == 2) gate_up_ahead<2>(e, blob, rec, n, blockIdx.x, sq, ss, rg, ru, h);
        else if (n <= 4) gate_up_ahead<4>(e, blob, rec, n, blockIdx.x, sq, ss, rg, ru, h);
        else gate_up_ahead<kUnitCols>(e, blob, rec, n, blockIdx.x, sq, ss, rg, ru, h);
        return;
    }
    if (n == 1) gate_up_rows<1>(e, blob, rec, n, blockIdx.x, sq, ss, h);
    else if (n == 2) gate_up_rows<2>(e, blob, rec, n, blockIdx.x, sq, ss, h);
    else if (n <= 4) gate_up_rows<4>(e, blob, rec, n, blockIdx.x, sq, ss, h);
    else gate_up_rows<kUnitCols>(e, blob, rec, n, blockIdx.x, sq, ss, h);
}

// (Lapilli, V100) a down row of 32 groups (a lane a group) as loaded; a warp has kDownAhead of its rows on their way
constexpr int kDownAhead = 3;
struct RawDown {
    unsigned char sc;
    uint32_t wa, wb;
};
__device__ __forceinline__ RawDown fetch_down(const uint8_t* row, int lane) {
    const uint8_t* blk = row + (size_t) (lane >> 2) * 36;
    RawDown r;
    r.sc = basalt::volta::ldg_weight(blk + (lane & 3));
    r.wa = basalt::volta::ldg_weight(reinterpret_cast<const uint32_t*>(blk + 4 + 8 * (lane & 3)));
    r.wb = basalt::volta::ldg_weight(reinterpret_cast<const uint32_t*>(blk + 8 + 8 * (lane & 3)));
    return r;
}
template <int NC>
__device__ __forceinline__ void down_ahead(const Experts& e, const uint8_t* down, const int32_t* rec, int n, int row_chunk, const int8_t* sq,
                                           const float* ss, RawDown (&q)[kDownAhead], float* __restrict__ y) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t row_bytes = (size_t) (e.ff / 64) * 36;
    const float s_down = reinterpret_cast<const float*>(down + (size_t) e.hidden * row_bytes)[2];
    const int pair = lane < n ? rec[2 + lane] : 0;
    const int o0 = row_chunk * kWarps * kDownRowsPerWarp + warp * kDownRowsPerWarp;
#pragma unroll 1
    for (int j = 0; j < kDownRowsPerWarp; ++j) {
        const RawDown d = q[0];
#pragma unroll
        for (int k = 0; k + 1 < kDownAhead; ++k) q[k] = q[k + 1];
        q[kDownAhead - 1] = fetch_down(down + (size_t) (o0 + min(j + kDownAhead, kDownRowsPerWarp - 1)) * row_bytes, lane);
        float sum[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sum[c] = 0.0f;
        const int2 va = e2m1x8_s8(d.wa), vb = e2m1x8_s8(d.wb);
        const float u = ue4m3_half(d.sc);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c <= NC / 2 || c < n) {
                const int4 a = *reinterpret_cast<const int4*>(sq + c * e.ff + 16 * lane);
                int acc = __dp4a(va.x, a.x, kSumBias);
                acc = __dp4a(va.y, a.y, acc);
                acc = __dp4a(vb.x, a.z, acc);
                acc = __dp4a(vb.y, a.w, acc);
                sum[c] += biased_sum(acc) * (u * ss[c * (e.ff / 16) + lane]);
            }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c <= NC / 2 || c < n) sum[c] = warp_sum(sum[c]);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (lane == c && c < n) y[(size_t) pair * e.hidden + o0 + j] = sum[c] * s_down;
    }
}

template <int NC>
__device__ __forceinline__ void down_rows(const Experts& e, const uint8_t* down, const int32_t* rec, int n, int row_chunk,
                                          const int8_t* sq, const float* ss, float* __restrict__ y) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const size_t row_bytes = (size_t) (e.ff / 64) * 36;
    const float s_down = reinterpret_cast<const float*>(down + (size_t) e.hidden * row_bytes)[2];
    const int pair = lane < n ? rec[2 + lane] : 0;
#pragma unroll 1
    for (int j = 0; j < kDownRowsPerWarp; ++j) {
        const int o = row_chunk * kWarps * kDownRowsPerWarp + warp * kDownRowsPerWarp + j;
        if (o >= e.hidden) break;
        float sum[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sum[c] = 0.0f;
        for (int g = lane; g < e.ff / 16; g += 32) {
            const uint8_t* blk = down + (size_t) o * row_bytes + (size_t) (g >> 2) * 36;
            const unsigned sc = (unsigned) __ldg(blk + (g & 3));
            const uint32_t* w = reinterpret_cast<const uint32_t*>(blk + 4 + 8 * (g & 3));
            const uint32_t wa = __ldg(w), wb = __ldg(w + 1);
            const int2 va = e2m1x8_s8(wa), vb = e2m1x8_s8(wb);
            const float u = ue4m3_half(sc);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (c <= NC / 2 || c < n) {
                    const int4 a = *reinterpret_cast<const int4*>(sq + c * e.ff + 16 * g);
                    int acc = __dp4a(va.x, a.x, kSumBias);
                    acc = __dp4a(va.y, a.y, acc);
                    acc = __dp4a(vb.x, a.z, acc);
                    acc = __dp4a(vb.y, a.w, acc);
                    sum[c] += biased_sum(acc) * (u * ss[c * (e.ff / 16) + g]);
                }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (c <= NC / 2 || c < n) sum[c] = warp_sum(sum[c]);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (lane == c && c < n) y[(size_t) pair * e.hidden + o] = sum[c] * s_down;
    }
}

// down for the units: the columns' h rounded to INT8 once per block (quantize_group), then kWarps kDownRowsPerWarp rows
__global__ void __launch_bounds__(32 * kWarps) down_units_kernel(Experts e, const float* __restrict__ h, const int32_t* __restrict__ units,
                                                                 float* __restrict__ y) {
    extern __shared__ __align__(16) unsigned char smem[];
    pdl_wait();
    pdl_launch_dependents();
    if ((int) blockIdx.y >= units[0]) return;
    const int32_t* rec = units + kUnitHead + (size_t) blockIdx.y * kUnitRec;
    const int n = rec[1], groups = e.ff / 16;
    const uint8_t* down = e.base + (size_t) rec[0] * e.blob + 2 * (size_t) e.ff * (size_t) (e.hidden / 64) * 36;
    const bool ahead = e.ff == 512 && e.hidden % (kWarps * kDownRowsPerWarp) == 0;   // (Lapilli)
    RawDown q[kDownAhead];
    if (ahead)
#pragma unroll
        for (int k = 0; k < kDownAhead; ++k)
            q[k] = fetch_down(down + (size_t) ((int) blockIdx.x * kWarps * kDownRowsPerWarp + (int) (threadIdx.x >> 5) * kDownRowsPerWarp + k) * ((size_t) (e.ff / 64) * 36),
                              threadIdx.x & 31);
    int8_t* sq = reinterpret_cast<int8_t*>(smem);
    float* ss = reinterpret_cast<float*>(smem + (size_t) n * e.ff);
    for (int z = threadIdx.x; z < n * groups; z += blockDim.x) {
        const int c = z / groups, g = z - c * groups;
        quantize_group(h + (size_t) rec[2 + c] * e.ff + 16 * g, sq + c * e.ff + 16 * g, ss + c * groups + g);
    }
    __syncthreads();
    if (ahead) {
        if (n == 1) down_ahead<1>(e, down, rec, n, blockIdx.x, sq, ss, q, y);
        else if (n == 2) down_ahead<2>(e, down, rec, n, blockIdx.x, sq, ss, q, y);
        else if (n <= 4) down_ahead<4>(e, down, rec, n, blockIdx.x, sq, ss, q, y);
        else down_ahead<kUnitCols>(e, down, rec, n, blockIdx.x, sq, ss, q, y);
        return;
    }
    if (n == 1) down_rows<1>(e, down, rec, n, blockIdx.x, sq, ss, y);
    else if (n == 2) down_rows<2>(e, down, rec, n, blockIdx.x, sq, ss, y);
    else if (n <= 4) down_rows<4>(e, down, rec, n, blockIdx.x, sq, ss, y);
    else down_rows<kUnitCols>(e, down, rec, n, blockIdx.x, sq, ss, y);
}

// softmax and the n_used largest of a token's logits (a block of 256 threads per token; REGS: 256 experts, the rounds in
// registers)
template <bool REGS>
__global__ void top_k_kernel(const float* __restrict__ logits, int ld, int n_expert, int n_used, int32_t* __restrict__ idx,
                             float* __restrict__ wgt) {
    __shared__ float p[kMaxExperts];
    __shared__ float red[32];
    __shared__ float top_v[kMaxUsed];
    __shared__ int top_i[kMaxUsed];
    pdl_wait();
    pdl_launch_dependents();
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = blockDim.x >> 5;
    const float* l = logits + (size_t) t * ld;
    float m = -INFINITY;
    for (int i = tid; i < n_expert; i += blockDim.x) m = fmaxf(m, l[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[warp] = m;
    __syncthreads();
    m = red[0];
    for (int w = 1; w < nwarps; ++w) m = fmaxf(m, red[w]);
    __syncthreads();
    float z = 0.0f;
    for (int i = tid; i < n_expert; i += blockDim.x) {
        const float v = __expf(l[i] - m);
        p[i] = v;
        z += v;
    }
    z = warp_sum(z);
    if (lane == 0) red[warp] = z;
    __syncthreads();
    z = 0.0f;
    for (int w = 0; w < nwarps; ++w) z += red[w];
    __syncthreads();
    for (int i = tid; i < n_expert; i += blockDim.x) p[i] /= z;
    __syncthreads();
    if (REGS && tid < 32) {   // (Lapilli) the same rounds with the lane's 8 of 256 probabilities in registers
        constexpr int PER = 8;
        float v[PER], sum = 0.0f, mv = 0.0f;
        int mi = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j) v[j] = p[lane + 32 * j];
        for (int k = 0; k < n_used; ++k) {
            float bv = -1.0f;
            int bi = 0x7FFFFFFF;
#pragma unroll
            for (int j = 0; j < PER; ++j)
                if (v[j] > bv) { bv = v[j]; bi = lane + 32 * j; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
#pragma unroll
            for (int j = 0; j < PER; ++j)
                if (bi == lane + 32 * j) v[j] = -2.0f;
            if (lane == k) { mv = bv; mi = bi; }
            sum += bv;
        }
        const float inv = 1.0f / fmaxf(sum, 6.103515625e-5f);
        if (lane < n_used) {
            idx[(size_t) t * n_used + lane] = mi;
            wgt[(size_t) t * n_used + lane] = mv * inv;
        }
        return;
    }
    if (!REGS && tid < 32) {   // n_used rounds of arg-max over the warp's slice of the probabilities, ties to the lower expert
        float sum = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            float bv = -1.0f;
            int bi = 0x7FFFFFFF;
            for (int i = lane; i < n_expert; i += 32)
                if (p[i] > bv) { bv = p[i]; bi = i; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            __syncwarp();
            if (lane == 0) { top_v[k] = bv; top_i[k] = bi; p[bi] = -2.0f; }
            sum += bv;
            __syncwarp();
        }
        if (lane == 0) {
            const float inv = 1.0f / fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < n_used; ++k) {
                idx[(size_t) t * n_used + k] = top_i[k];
                wgt[(size_t) t * n_used + k] = top_v[k] * inv;
            }
        }
    }
}

// the pairs grouped by expert (one block: a prompt chunk's pairs are few)
__global__ void __launch_bounds__(1024) group_kernel(const int32_t* __restrict__ idx, int pairs, int n_used, int n_expert,
                                                     int32_t* __restrict__ bounds, int32_t* __restrict__ tok,
                                                     int32_t* __restrict__ dst, int32_t* __restrict__ exp) {
    __shared__ int32_t cnt[kMaxExperts], cur[kMaxExperts];
    for (int e = threadIdx.x; e < n_expert; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) atomicAdd(&cnt[idx[i]], 1);
    __syncthreads();
    if (threadIdx.x == 0) {
        int run = 0;
        for (int e = 0; e < n_expert; ++e) {
            bounds[e] = run;
            cur[e] = run;
            run += cnt[e];
        }
        bounds[n_expert] = run;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        const int e = idx[i], at = atomicAdd(&cur[e], 1);
        tok[at] = i / n_used;
        dst[at] = i;
        exp[at] = e;
    }
}

// logits[t][r] = x_t . w_r for the router's rows: a warp a row, its weights in registers while it walks the tokens
template <int NC>
__global__ void __launch_bounds__(256) router_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int T, int rows,
                                                     float* __restrict__ logits, int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= rows) return;
    constexpr int K = NC * 256;
    float wr[NC * 8];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(w + (size_t) r * K)[i * 32 + lane];
        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wr[8 * i + 2 * j] = __uint_as_float(v[j] << 16);
            wr[8 * i + 2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    // block row y takes tokens y, y + gridDim.y, ...: a token's sum is the same whatever the split
    for (int t = blockIdx.y; t < T; t += gridDim.y) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < NC; ++i) {
            const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * K) + (size_t) (i * 32 + lane) * 2;
            const float4 a = xp[0], b = xp[1];
            acc += wr[8 * i] * a.x + wr[8 * i + 1] * a.y + wr[8 * i + 2] * a.z + wr[8 * i + 3] * a.w;
            acc += wr[8 * i + 4] * b.x + wr[8 * i + 5] * b.y + wr[8 * i + 6] * b.z + wr[8 * i + 7] * b.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) logits[(size_t) t * ld + r] = acc;
    }
}

// (Lapilli, V100) the same sums for a window's few rows: a block takes 8 router rows of ONE token, so the tokens run side by
// side instead of one after the other in every warp
template <int NC>
__global__ void __launch_bounds__(256) router_window_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w, int rows,
                                                            float* __restrict__ logits, int ld) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y;
    if (r >= rows) return;
    constexpr int K = NC * 256;
    float wr[NC * 8];
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const uint4 u = reinterpret_cast<const uint4*>(w + (size_t) r * K)[i * 32 + lane];
        const uint32_t v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            wr[8 * i + 2 * j] = __uint_as_float(v[j] << 16);
            wr[8 * i + 2 * j + 1] = __uint_as_float(v[j] & 0xFFFF0000u);
        }
    }
    pdl_wait();
    pdl_launch_dependents();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < NC; ++i) {
        const float4* xp = reinterpret_cast<const float4*>(x + (size_t) t * K) + (size_t) (i * 32 + lane) * 2;
        const float4 a = xp[0], b = xp[1];
        acc += wr[8 * i] * a.x + wr[8 * i + 1] * a.y + wr[8 * i + 2] * a.z + wr[8 * i + 3] * a.w;
        acc += wr[8 * i + 4] * b.x + wr[8 * i + 5] * b.y + wr[8 * i + 6] * b.z + wr[8 * i + 7] * b.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[(size_t) t * ld + r] = acc;
}

__device__ __forceinline__ float load_y(const float* y, size_t i) { return y[i]; }
__device__ __forceinline__ float load_y(const __half* y, size_t i) { return __half2float(y[i]); }

template <typename Y>
__global__ void combine_kernel(uint16_t* __restrict__ resid, const Y* __restrict__ y, const float* __restrict__ wgt,
                               const float* __restrict__ sgate, int ld, const float* __restrict__ shared, int n_used, int hidden) {
    const int t = blockIdx.x;
    const float sg = 1.0f / (1.0f + __expf(-sgate[(size_t) t * ld]));
    for (int c = threadIdx.x; c < hidden; c += blockDim.x) {
        float routed = 0.0f;
        for (int k = 0; k < n_used; ++k) routed += wgt[(size_t) t * n_used + k] * load_y(y, ((size_t) t * n_used + k) * hidden + c);
        const size_t at = (size_t) t * hidden + c;
        const float r = __uint_as_float((uint32_t) resid[at] << 16);
        resid[at] = __bfloat16_as_ushort(__float2bfloat16_rn((r + routed) + sg * shared[at]));
    }
}

// (Lapilli, V100) the same sums, a column a thread (a block: 256 columns of one token), the K = 8 used experts' rows loaded
// before their sum
__global__ void __launch_bounds__(256) combine_window_kernel(uint16_t* __restrict__ resid, const float* __restrict__ y,
                                                             const float* __restrict__ wgt, const float* __restrict__ sgate, int ld,
                                                             const float* __restrict__ shared, int hidden) {
    constexpr int K = 8;
    const int t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    if (c >= hidden) return;
    const float sg = 1.0f / (1.0f + __expf(-sgate[(size_t) t * ld]));
    float w[K], v[K];
#pragma unroll
    for (int k = 0; k < K; ++k) w[k] = wgt[(size_t) t * K + k];
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = y[((size_t) t * K + k) * hidden + c];
    float routed = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) routed += w[k] * v[k];
    const size_t at = (size_t) t * hidden + c;
    const float r = __uint_as_float((uint32_t) resid[at] << 16);
    resid[at] = __bfloat16_as_ushort(__float2bfloat16_rn((r + routed) + sg * shared[at]));
}

// (Lapilli, V100) BASALT_MOE_WINDOW (read once; default 1): the small steps of a window (up to kWindowRows tokens) on the
// kernels above, the same values bitwise (moe_ffn_parity); 0 = Basalt's.  set_window_kernels: 1 / 0, -1 the environment's.
constexpr int kWindowRows = 16;
int g_window_kernels = -1;
bool window_kernels(int T) {
    static const bool env = [] {
        const char* e = std::getenv("BASALT_MOE_WINDOW");
        return !(e && *e == '0');
    }();
    return T <= kWindowRows && (g_window_kernels < 0 ? env : g_window_kernels != 0);
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

size_t tail_offset(int hidden, int ff) {
    return 2 * (size_t) ff * (size_t) (hidden / 64) * 36 + (size_t) hidden * (size_t) (ff / 64) * 36;
}

size_t blob_bytes(int hidden, int ff) { return (tail_offset(hidden, ff) + 16 + 143) / 144 * 144; }

void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream) {
    if (T <= 0) return;
    if (hidden != 2048 && hidden != 3072) {
        basalt::log::error("basalt", "moe router: hidden %d (the kernel is built for 2048 and 3072)", hidden);
        std::abort();
    }
    // a window's tokens over block rows of about four each, so many rows do not walk one block's tokens in turn; NC is the
    // hidden size in 256-value blocks
    const dim3 grid((unsigned) ((rows + 7) / 8), (unsigned) (window_kernels(T) ? T : (T + 3) / 4));
    if (window_kernels(T)) {   // (Lapilli) a row of blocks a token: the same sums
        if (hidden == 2048) launch_pdl(router_window_kernel<8>, grid, dim3(256), 0, (cudaStream_t) stream, x, w, rows, logits, ld);
        else launch_pdl(router_window_kernel<12>, grid, dim3(256), 0, (cudaStream_t) stream, x, w, rows, logits, ld);
    } else if (hidden == 2048) launch_pdl(router_kernel<8>, grid, dim3(256), 0, (cudaStream_t) stream, x, w, T, rows, logits, ld);
    else launch_pdl(router_kernel<12>, grid, dim3(256), 0, (cudaStream_t) stream, x, w, T, rows, logits, ld);
    check("moe router");
}

void set_window_kernels(int on) { g_window_kernels = on; }

void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || n_used > kMaxUsed || n_used > n_expert) {
        basalt::log::error("basalt", "moe top_k: %d experts, %d used", n_expert, n_used);
        std::abort();
    }
    if (n_expert == 256 && window_kernels(1))
        launch_pdl(top_k_kernel<true>, dim3(T), dim3(256), 0, (cudaStream_t) stream, logits, ld, n_expert, n_used, idx, wgt);
    else
        launch_pdl(top_k_kernel<false>, dim3(T), dim3(256), 0, (cudaStream_t) stream, logits, ld, n_expert, n_used, idx, wgt);
    check("moe top_k");
}

void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream) {
    if (T <= 0) return;
    if (n_expert > kMaxExperts || (size_t) T * n_used > 32768) {
        basalt::log::error("basalt", "moe group: %d experts, %d pairs", n_expert, T * n_used);
        std::abort();
    }
    group_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(idx, T * n_used, n_used, n_expert, bounds, tok, dst, exp);
    check("moe group");
}

void quantize(const float* x, int rows, int cols, int8_t* q, float* s, void* stream) {
    if (rows <= 0) return;
    const int groups = rows * (cols / 16);
    launch_pdl(quantize_kernel, dim3((unsigned) ((groups + 127) / 128)), dim3(128), 0, (cudaStream_t) stream, x, groups, q, s);
    check("moe quantize");
}

void gate_up(const Experts& e, const int8_t* xq, const float* xs, const int32_t* idx, int T, int n_used, float* h, void* stream) {
    if (T <= 0) return;
    const size_t smem = (size_t) e.hidden + (size_t) e.hidden / 16 * sizeof(float);
    launch_pdl(gate_up_kernel, dim3((unsigned) ((e.ff + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) (T * n_used)), dim3(32 * kWarps),
               smem, (cudaStream_t) stream, e, xq, xs, idx, n_used, h);
    check("moe gate_up");
}

void down(const Experts& e, const float* h, const int32_t* idx, int T, int n_used, float* y, void* stream) {
    if (T <= 0) return;
    const size_t smem = (size_t) e.ff + (size_t) e.ff / 16 * sizeof(float);
    launch_pdl(down_kernel, dim3((unsigned) ((e.hidden + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) (T * n_used)), dim3(32 * kWarps),
               smem, (cudaStream_t) stream, e, h, idx, y);
    check("moe down");
}

size_t unit_words(int pairs) { return (size_t) kUnitHead + (size_t) pairs * kUnitRec; }
int unit_pairs(int n_expert) { return n_expert <= kUnitExperts ? kUnitPairs : kUnitWindow; }

void quantize_units(const float* x, int rows, int cols, int8_t* q, float* s, const int32_t* idx, int n_used, int n_expert, int32_t* units,
                    void* stream) {
    if (rows <= 0) return;
    const int pairs = rows * n_used, groups = rows * (cols / 16);
    if (pairs > kUnitPairs || (pairs > kUnitWindow && n_expert > kUnitExperts)) {
        basalt::log::error("basalt", "moe quantize_units: %d pairs of %d experts", pairs, n_expert);
        std::abort();
    }
    const dim3 grid((unsigned) (1 + (groups + 127) / 128));
    if (pairs <= kUnitWindow)
        launch_pdl(quantize_units_kernel, grid, dim3(128), 0, (cudaStream_t) stream, x, groups, q, s, idx, pairs, units);
    else
        launch_pdl(quantize_units_chunk_kernel, grid, dim3(128), 0, (cudaStream_t) stream, x, groups, q, s, idx, pairs, n_expert, units);
    check("moe quantize_units");
}

void gate_up_units(const Experts& e, const int8_t* xq, const float* xs, const int32_t* units, int T, int n_used, float* h, void* stream) {
    if (T <= 0) return;
    const size_t cols = (size_t) (T < kUnitCols ? T : kUnitCols);   // an expert is a token's once: T columns at most
    const size_t smem = cols * ((size_t) e.hidden + (size_t) e.hidden / 16 * sizeof(float));
    launch_pdl(gate_up_units_kernel, dim3((unsigned) ((e.ff + kRowsPerBlock - 1) / kRowsPerBlock), (unsigned) (T * n_used)), dim3(32 * kWarps),
               smem, (cudaStream_t) stream, e, xq, xs, units, n_used, h);
    check("moe gate_up_units");
}

void down_units(const Experts& e, const float* h, const int32_t* units, int T, int n_used, float* y, void* stream) {
    if (T <= 0) return;
    constexpr int rows = kWarps * kDownRowsPerWarp;
    const size_t cols = (size_t) (T < kUnitCols ? T : kUnitCols);
    const size_t smem = cols * ((size_t) e.ff + (size_t) e.ff / 16 * sizeof(float));
    launch_pdl(down_units_kernel, dim3((unsigned) ((e.hidden + rows - 1) / rows), (unsigned) (T * n_used)), dim3(32 * kWarps), smem,
               (cudaStream_t) stream, e, h, units, y);
    check("moe down_units");
}

void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream) {
    if (T <= 0) return;
    if (n_used == 8 && window_kernels(T))
        combine_window_kernel<<<dim3((unsigned) ((hidden + 255) / 256), (unsigned) T), 256, 0, (cudaStream_t) stream>>>(resid, y, wgt, sgate, ld, shared, hidden);
    else
        combine_kernel<float><<<T, 256, 0, (cudaStream_t) stream>>>(resid, y, wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream) {
    if (T <= 0) return;
    combine_kernel<__half><<<T, 256, 0, (cudaStream_t) stream>>>(resid, reinterpret_cast<const __half*>(y), wgt, sgate, ld, shared, n_used, hidden);
    check("moe combine");
}

}  // namespace basalt::kernels::moe
