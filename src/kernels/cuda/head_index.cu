// src/kernels/cuda/head_index.cu - see include/basalt/kernels/head_index.hpp.
#include "basalt/kernels/head_index.hpp"
#include "basalt/kernels/head_pick.cuh"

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

using hpick::better;
using hpick::warp_best;
using hpick::warp_sum;

constexpr int kQ8Block = 34;   // bytes of 32 Q8_0 values

__device__ __forceinline__ int load_b2(const uint8_t* p) {   // four bytes at a 2-byte boundary
    const unsigned short* u = (const unsigned short*) p;
    return (int) ((uint32_t) __ldg(u) | ((uint32_t) __ldg(u + 1) << 16));
}

// the head's rows as ggml's Q8_0 blocks
struct BlockRows {
    const uint8_t* head;
    struct Part {
        float d;
        int w0, w1;
    };
    template<int CH> __device__ __forceinline__ const uint8_t* at(int id) const {
        return head + (size_t) id * (CH * kDenseChunk / 32 * kQ8Block);
    }
    static __device__ __forceinline__ Part load(const uint8_t* row, int b, int p) {
        const uint8_t* q = row + b * kQ8Block;
        Part a;
        a.d = __half2float(__ushort_as_half(__ldg((const unsigned short*) q)));
        a.w0 = load_b2(q + 2 + 8 * p);
        a.w1 = load_b2(q + 6 + 8 * p);
        return a;
    }
    static __device__ __forceinline__ int2 words(const Part& a, int) { return make_int2(a.w0, a.w1); }
};
// row_logprobs' four floats
struct LogProbs {
    float *out, *host;
    __device__ __forceinline__ void operator()(float bv, float be, int bi) const {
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
    }
};

template<int CH>
__global__ void __launch_bounds__(hpick::kThreads) pick_kernel(const uint8_t* __restrict__ head, const uint8_t* __restrict__ centres,
                                                               const int32_t* __restrict__ ids, const uint8_t* __restrict__ x,
                                                               int blocks, int hot, const int32_t* __restrict__ recent,
                                                               const uint32_t* __restrict__ recent_bits, float* part,
                                                               uint32_t* ticket, float* out, float* host) {
    constexpr int V = CH * hpick::kChunkBytes / 16;
    static_assert(V <= hpick::kThreads, "the activations over the threads");
    __shared__ hpick::Shared<CH> sh;
    if (threadIdx.x < V) ((int4*) sh.x)[threadIdx.x] = __ldg((const int4*) x + threadIdx.x);
    __syncthreads();
    hpick::pick_block<CH>(sh, centres, ids, BlockRows{head}, blocks, hot, recent, recent_bits, part, ticket, LogProbs{out, host});
}

// the latest tokens' changes: what leaves the bits, then what comes
__global__ void recent_kernel(int32_t* recent, uint32_t* bits, HeadRecentBatch u) {
    const int i = threadIdx.x;
    if (i < u.n && u.old[i] >= 0) atomicAnd(bits + (u.old[i] >> 5), ~(1u << (u.old[i] & 31)));
    __syncthreads();
    if (i < u.n && u.slot[i] >= 0) {
        recent[u.slot[i]] = u.now[i];
        if (u.now[i] >= 0) atomicOr(bits + (u.now[i] >> 5), 1u << (u.now[i] & 31));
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
        case 1024: means_kernel<UNIT, 2><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        case 2048: means_kernel<UNIT, 4><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        case 2560: means_kernel<UNIT, 5><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        case 4096: means_kernel<UNIT, 8><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        case 5120: means_kernel<UNIT, 10><<<(unsigned) k, 512, 0, s>>>(h, inv, order, off, d); break;
        default: basalt::log::error("basalt", "head index: %lld columns", (long long) cols); std::exit(1);
    }
    check("head index means");
}

}  // namespace

void head_recent_apply(int32_t* recent, uint32_t* bits, const HeadRecentBatch& u, void* stream) {
    if (u.n <= 0) return;
    recent_kernel<<<1, kHeadRecentBatch, 0, (cudaStream_t) stream>>>(recent, bits, u);
    check("head_recent_apply");
}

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
        case 1024: pick_kernel<2><<<n, hpick::kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.recent, ix.recent_bits, ix.part, ix.ticket, out, host); break;
        case 2048: pick_kernel<4><<<n, hpick::kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.recent, ix.recent_bits, ix.part, ix.ticket, out, host); break;
        case 2560: pick_kernel<5><<<n, hpick::kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.recent, ix.recent_bits, ix.part, ix.ticket, out, host); break;
        case 4096: pick_kernel<8><<<n, hpick::kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.recent, ix.recent_bits, ix.part, ix.ticket, out, host); break;
        default: pick_kernel<10><<<n, hpick::kThreads, 0, s>>>(h, c, ix.ids, x, ix.blocks, ix.hot, ix.recent, ix.recent_bits, ix.part, ix.ticket, out, host);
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
