// src/kernels/cuda/head_index.cu - see include/basalt/kernels/head_index.hpp.
#include "basalt/kernels/head_index.hpp"
#include "basalt/kernels/dense_decode.cuh"
#include "basalt/kernels/dense_mmvq.hpp"
#include "basalt/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

constexpr int kChunkBytes = kDenseChunk + kDenseChunk / 32 * 2;   // dense_mmvq.cu's: 512 int8, then their 16 fp16 scales
constexpr int kQ8Block = 34, kNvBlock = 36;                       // bytes of 32 Q8_0 values, of 64 NVFP4 values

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
__device__ __forceinline__ int load_b2(const uint8_t* p) {   // four bytes at a 2-byte boundary
    const unsigned short* u = (const unsigned short*) p;
    return (int) ((uint32_t) __ldg(u) | ((uint32_t) __ldg(u + 1) << 16));
}

// One block a group of kHeadSlots tiles, 32 warps.  (1) warp w the centres of slots 4 w .. 4 w + 3: dense_mmvq's NVFP4
// calls (k = lane + 32 i, the same floats added in the same order).  (2) the kHeadTop best slots, ties to the lower.
// (3) warp w the rows TOP w .. of those tiles' 32 TOP rows, and HOT of the head's first ones: dense_mmvq's Q8_0 calls.  (4) the block's best row and the sum
// of exp(score - best) go to part[block]; the last block merges them.
constexpr int kThreads = 1024;
template<int CH, int TOP, int HOT>
__global__ void __launch_bounds__(kThreads) pick_kernel(const uint8_t* __restrict__ head, const uint8_t* __restrict__ centres,
                                                        const int32_t* __restrict__ ids, const uint8_t* __restrict__ x,
                                                        int blocks, int hot, float* part, uint32_t* ticket, float* out, float* host) {
    constexpr int kRows = kHeadSlots / 32, V = CH * kChunkBytes / 16, R3 = TOP + HOT;
    constexpr int kCentreBytes = CH * kDenseChunk / 64 * kNvBlock, kRowBytes = CH * kDenseChunk / 32 * kQ8Block;
    static_assert(kHeadTile == 32 && V <= kThreads, "a tile's rows over the 32 warps, the activations over the threads");
    __shared__ alignas(16) uint8_t sm[CH * kChunkBytes];
    __shared__ float s_score[kHeadSlots];
    __shared__ int s_slot[TOP];
    __shared__ float s_v[32], s_e[32];
    __shared__ int s_i[32];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const size_t slot0 = (size_t) blockIdx.x * kHeadSlots;
    if (tid < V) ((int4*) sm)[tid] = __ldg((const int4*) x + tid);
    __syncthreads();

    float s[kRows];
    {
        const uint8_t* c0 = centres + (slot0 + (size_t) w * kRows) * kCentreBytes;
#pragma unroll
        for (int r = 0; r < kRows; ++r) s[r] = 0.0f;
#pragma unroll
        for (int i = 0; i < CH; ++i) {
            const int k = lane + 32 * i, sub = k & 3;
            const int4 q = *(const int4*) (sm + i * kChunkBytes + 16 * lane);
            const float d8 = __half2float(*(const __half*) (sm + i * kChunkBytes + kDenseChunk + 2 * (lane >> 1)));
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
            if (lane == r) s_score[w * kRows + r] = s[r];
        }
    }
    __syncthreads();
    {   // a slot's rank: the slots above it
        static_assert(kHeadSlots == 128, "four slots a lane");
        float o[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) o[q] = s_score[4 * lane + q];
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            const int slot = w * kRows + r;
            int rank = 0;
#pragma unroll
            for (int q = 0; q < 4; ++q) rank += __popc(__ballot_sync(0xffffffffu, better(o[q], 4 * lane + q, s[r], slot)));
            if (rank < TOP && lane == 0) s_slot[rank] = slot;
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
                id[j] = __ldg(ids + (slot0 + (size_t) s_slot[n >> 5]) * kHeadTile + (n & 31));
            } else {
                id[j] = (int) (blockIdx.x * 32 + w) * HOT + (j - TOP);
                if (id[j] >= hot) id[j] = -1;
            }
            rr[j] = head + (size_t) max(id[j], 0) * kRowBytes;
            t[j] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 2 * CH; ++i) {
            const int k = lane + 32 * i, h = i & 1;
            const uint8_t* c = sm + (i >> 1) * kChunkBytes;
            const int2 q = *(const int2*) (c + 256 * h + 8 * lane);
            const float d8 = __half2float(*(const __half*) (c + kDenseChunk + 16 * h + 2 * (lane >> 2)));
            int w0[R3], w1[R3];
            float d[R3];
#pragma unroll
            for (int j = 0; j < R3; ++j) {
                const uint8_t* b = rr[j] + (k >> 2) * kQ8Block;
                d[j] = __half2float(__ushort_as_half(__ldg((const unsigned short*) b)));
                w0[j] = load_b2(b + 2 + 8 * (k & 3));
                w1[j] = load_b2(b + 6 + 8 * (k & 3));
            }
#pragma unroll
            for (int j = 0; j < R3; ++j) {
                int sum = DP4A(w0[j], q.x, 0);
                sum = DP4A(w1[j], q.y, sum);
                t[j] += d[j] * d8 * (float) sum;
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
    if (lane == 0) { s_v[w] = bv; s_i[w] = bi; s_e[w] = be; }
    __syncthreads();
    if (w != 0) return;
    const float mv = s_v[lane], me = s_e[lane];
    bv = mv;
    bi = s_i[lane];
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
        const float ls = logf(be);
        const float4 o = make_float4(-ls, bv + ls, __int_as_float(bi), -ls);
        out[0] = o.x;
        out[1] = o.y;
        out[2] = o.z;
        out[3] = o.w;
        if (host) {
            host[0] = o.x;
            host[1] = o.y;
            host[2] = o.z;
            host[3] = o.w;
        }
        __threadfence();
        atomicExch(ticket, 0u);
    }
}

// ---------------------------------------------------------------- the build

// one warp a row: lane l the 32 values of the row's blocks l, l + 32, ..
__global__ void __launch_bounds__(128) inv_norm_kernel(const uint8_t* __restrict__ head, int rows, int cols, float* __restrict__ inv) {
    const int row = (int) (blockIdx.x * 4 + (threadIdx.x >> 5)), lane = threadIdx.x & 31, nb = cols / 32;
    if (row >= rows) return;
    const uint8_t* p = head + (size_t) row * (size_t) nb * kQ8Block;
    float ss = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const float d = __half2float(*(const __half*) (p + b * kQ8Block));
        const int8_t* q = (const int8_t*) (p + b * kQ8Block + 2);
        int n = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) n += (int) q[j] * (int) q[j];
        ss += d * d * (float) n;
    }
    ss = warp_sum(ss);
    if (lane == 0) inv[row] = ss > 0.0f ? 1.0f / sqrtf(ss) : 0.0f;
}

// one block a row of y
__global__ void __launch_bounds__(128) argmax_kernel(const float* __restrict__ y, int k, int32_t* __restrict__ best) {
    __shared__ float s_v[4];
    __shared__ int s_i[4];
    const int tid = threadIdx.x;
    const float* yr = y + (size_t) blockIdx.x * k;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = tid; c < k; c += 128) {
        const float v = yr[c];
        if (better(v, c, bv, bi)) { bv = v; bi = c; }
    }
    warp_best(bv, bi);
    if ((tid & 31) == 0) { s_v[tid >> 5] = bv; s_i[tid >> 5] = bi; }
    __syncthreads();
    if (tid == 0) {
#pragma unroll
        for (int n = 1; n < 4; ++n)
            if (better(s_v[n], s_i[n], bv, bi)) { bv = s_v[n]; bi = s_i[n]; }
        best[blockIdx.x] = bi;
    }
}

// one block a cluster (or tile): thread t its columns t, t + 512, .. (NU of them, a row's loads side by side: the largest
// cluster, thousands of rows, is the launch's time)
template<bool UNIT, int NU>
__global__ void __launch_bounds__(512) means_kernel(const uint8_t* __restrict__ head, const float* __restrict__ inv,
                                                    const int32_t* __restrict__ order, const int32_t* __restrict__ off,
                                                    uint8_t* __restrict__ dst) {
    __shared__ float red[16];
    constexpr int kCols = NU * 512;
    constexpr size_t kRowBytes = (size_t) (kCols / 32) * kQ8Block;
    const int c = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    float acc[NU];
#pragma unroll
    for (int u = 0; u < NU; ++u) acc[u] = 0.0f;
    const int m0 = off[c], m1 = off[c + 1];
    for (int m = m0; m < m1; ++m) {
        const int id = order[m];
        const uint8_t* b = head + (size_t) id * kRowBytes + (size_t) (tid >> 5) * kQ8Block;
        const float f = UNIT ? inv[id] : 1.0f;
        unsigned short d[NU];
        int8_t q[NU];
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            d[u] = __ldg((const unsigned short*) (b + (size_t) u * 16 * kQ8Block));
            q[u] = (int8_t) __ldg((const uint8_t*) (b + (size_t) u * 16 * kQ8Block + 2 + lane));
        }
#pragma unroll
        for (int u = 0; u < NU; ++u) acc[u] += f * __half2float(__ushort_as_half(d[u])) * (float) (int) q[u];
    }
    float scale = m1 > m0 ? 1.0f / (float) (m1 - m0) : 0.0f;
    if (UNIT) {
        float ss = 0.0f;
#pragma unroll
        for (int u = 0; u < NU; ++u) ss += acc[u] * acc[u];
        ss = warp_sum(ss);
        if (lane == 0) red[tid >> 5] = ss;
        __syncthreads();
        ss = 0.0f;
#pragma unroll
        for (int n = 0; n < 16; ++n) ss += red[n];
        scale = ss > 0.0f ? 1.0f / sqrtf(ss) : 0.0f;
    }
#pragma unroll
    for (int u = 0; u < NU; ++u) {
        const int col = tid + 512 * u;
        const float v = acc[u] * scale;
        if (UNIT) {
            ((__half*) dst)[(size_t) c * kCols + col] = __float2half_rn(v);
        } else {   // the warp holds one Q8_0 block's 32 values: quantize_row_q8_0_ref's rounding
            float a = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            const float d = a / 127.0f, inv_d = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* b = dst + (size_t) c * kRowBytes + (size_t) (col >> 5) * kQ8Block;
            ((int8_t*) b)[2 + lane] = (int8_t) max(-127.0f, min(127.0f, rintf(v * inv_d)));
            if (lane == 0) *(__half*) b = __float2half_rn(d);
        }
    }
}

template<bool UNIT>
void means(const void* head, int64_t cols, const float* inv, const int32_t* order, const int32_t* off, int k, void* dst, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* h = (const uint8_t*) head;
    uint8_t* d = (uint8_t*) dst;
    switch (cols) {
        case 2048: means_kernel<UNIT, 4><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        case 2560: means_kernel<UNIT, 5><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        case 4096: means_kernel<UNIT, 8><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        case 5120: means_kernel<UNIT, 10><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        default: basalt::log::error("basalt", "head index: %lld columns", (long long) cols); std::exit(1);
    }
    check("head index means");
}

}  // namespace

void head_index_pick(const HeadIndex& ix, const void* xq, float* out, float* host, void* stream) {
    if (ix.blocks <= 0 || ix.blocks > kHeadMaxBlocks || !head_index_cols(ix.cols)) {
        basalt::log::error("basalt", "head_index_pick: %d blocks of %d columns", ix.blocks, ix.cols);
        std::exit(1);
    }
    const uint8_t* h = (const uint8_t*) ix.head;
    const uint8_t* c = (const uint8_t*) ix.centres;
    const uint8_t* x = (const uint8_t*) xq;
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned n = (unsigned) ix.blocks;
    switch (ix.cols) {
        case 2048: pick_kernel<4, kHeadTop, kHeadHot / 32><<<n, kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.part, ix.ticket, out, host); break;
        case 2560: pick_kernel<5, kHeadTop, kHeadHot / 32><<<n, kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.part, ix.ticket, out, host); break;
        case 4096: pick_kernel<8, kHeadTop, kHeadHot / 32><<<n, kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.part, ix.ticket, out, host); break;
        default: pick_kernel<10, kHeadTop, kHeadHot / 32><<<n, kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.part, ix.ticket, out, host);
    }
    check("head_index_pick");
}

void head_inv_norms(const void* head, int64_t rows, int64_t cols, float* inv, void* stream) {
    inv_norm_kernel<<<(unsigned) ((rows + 3) / 4), 128, 0, (cudaStream_t) stream>>>((const uint8_t*) head, (int) rows, (int) cols, inv);
    check("head_inv_norms");
}

void head_argmax(const float* y, int n, int k, int32_t* best, void* stream) {
    argmax_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(y, k, best);
    check("head_argmax");
}

void head_unit_means(const void* head, int64_t cols, const float* inv, const int32_t* order, const int32_t* off, int k,
                     uint16_t* dst, void* stream) {
    means<true>(head, cols, inv, order, off, k, dst, stream);
}

void head_means_q8(const void* head, int64_t cols, const int32_t* order, const int32_t* off, int k, void* dst, void* stream) {
    means<false>(head, cols, nullptr, order, off, k, dst, stream);
}

}  // namespace basalt::kernels
