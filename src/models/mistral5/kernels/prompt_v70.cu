// src/models/mistral5/kernels/prompt_v70.cu - (Lapilli, V100) a prompt chunk's steps between its products (prompt_v70.hpp).
#include "models/mistral5/kernels/prompt_v70.hpp"

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/throw.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::mistral5 {
namespace {

using basalt::kernels::f16_row, basalt::kernels::f32_from_f16;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

// KERNEL: from here to the matching line the code also runs under an emulator.
constexpr int kThreads = 256;

__global__ void rows_rest_kernel(const float* __restrict__ x, uint16_t* __restrict__ h, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x; i < n; i += (int64_t) gridDim.x * kThreads)
        h[i] = f16_row((x[i] - f32_from_f16(h[i])) * kRestTimes);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// A warp per (row, head): kGdpV values, 2 a lane, the sums as gdp_gate_norm's.
__global__ void gate_norm_f16_kernel(const float* __restrict__ x, const float* __restrict__ gate, int64_t ld, const float* __restrict__ w,
                                     float eps, int heads, uint16_t* __restrict__ out) {
    const int lane = threadIdx.x & 31, r = blockIdx.y, h = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const float *const xr = x + ((size_t) r * heads + h) * kGdpV + lane, *const gr = gate + (size_t) r * ld + (size_t) h * kGdpV + lane;
    float t[2], ss = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float g = gr[32 * i];
        t[i] = xr[32 * i] * (g / (1.0f + expf(-g)));
        ss += t[i] * t[i];
    }
    const float inv = 1.0f / sqrtf(warp_sum(ss) / (float) kGdpV + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) out[((size_t) r * heads + h) * kGdpV + lane + 32 * i] = f16_row(t[i] * inv * w[h * kGdpV + lane + 32 * i]);
}

constexpr int kSlots = 16, kColumns = 3;   // a latent row's slots, and its values a thread, at most

// A block per token.
__global__ void __launch_bounds__(kThreads) latent_sum_kernel(const float* __restrict__ e, const int32_t* __restrict__ map,
                                                              const float* __restrict__ w, int k, int width, float* __restrict__ out) {
    const size_t t = blockIdx.x;
    float wj[kSlots];
    int32_t at[kSlots];
#pragma unroll
    for (int j = 0; j < kSlots; ++j) {
        at[j] = j < k ? map[t * k + j] : -1;
        wj[j] = at[j] >= 0 ? w[t * k + j] : 0.f;
    }
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
        const int i = threadIdx.x + c * kThreads;
        if (i >= width) return;
        // the slots' loads in flight together, then the sum in slot order
        float ev[kSlots], v = 0.f;
#pragma unroll
        for (int j = 0; j < kSlots; ++j) ev[j] = at[j] >= 0 ? e[(size_t) at[j] * width + i] : 0.f;
#pragma unroll
        for (int j = 0; j < kSlots; ++j)
            if (at[j] >= 0) v += wj[j] * ev[j];
        out[t * width + i] = v;
    }
}

// A block per token.
__global__ void __launch_bounds__(kThreads) latent_norm_f16_kernel(const float* __restrict__ a, const float* __restrict__ b, int width,
                                                                   const float* __restrict__ norm, float eps, uint16_t* __restrict__ out) {
    __shared__ float part[kThreads / 32];
    const size_t t = blockIdx.x;
    float saved[kColumns], ss = 0.f;
#pragma unroll
    for (int c = 0; c < kColumns; ++c) {
        const int i = threadIdx.x + c * kThreads;
        float v = 0.f;
        if (i < width) {
            v = a[t * width + i];
            if (b) v += b[t * width + i];
        }
        saved[c] = v;
        ss += v * v;
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    __syncthreads();
    float all = 0.f;
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) all += part[i];
    const float inv = 1.0f / sqrtf(all / (float) width + eps);
#pragma unroll
    for (int c = 0; c < kColumns; ++c)
        if (const int i = threadIdx.x + c * kThreads; i < width) out[t * width + i] = f16_row(saved[c] * inv * norm[i]);
}
// KERNEL: end

unsigned grid(int64_t n) { return (unsigned) std::min<int64_t>((n + kThreads - 1) / kThreads, 65535); }

}  // namespace

void rows_rest(const float* x, uint16_t* h, int64_t n, void* stream) {
    if (n <= 0) return;
    rows_rest_kernel<<<grid(n), kThreads, 0, (cudaStream_t) stream>>>(x, h, n);
    check("rows_rest");
}

void gdp_gate_norm_f16(const float* x, const float* gate, int64_t ld, const float* w, float eps, int rows, const GdpShape& s, uint16_t* out,
                       void* stream) {
    if (rows <= 0) return;
    gate_norm_f16_kernel<<<dim3((unsigned) ((s.heads + kThreads / 32 - 1) / (kThreads / 32)), (unsigned) rows), kThreads, 0, (cudaStream_t) stream>>>(
        x, gate, ld, w, eps, s.heads, out);
    check("gdp_gate_norm_f16");
}

void latent_sum(const float* e, const int32_t* map, const float* w, int tokens, int k, int width, float* out, void* stream) {
    if (tokens <= 0) return;
    if (k > kSlots || width > kColumns * kThreads) basalt::throw_runtime("mistral5 latent_sum: at most 16 slots and 768 values a row");
    latent_sum_kernel<<<(unsigned) tokens, kThreads, 0, (cudaStream_t) stream>>>(e, map, w, k, width, out);
    check("latent_sum");
}

void latent_norm_f16(const float* a, const float* b, int tokens, int width, const float* norm, float eps, uint16_t* out, void* stream) {
    if (tokens <= 0) return;
    if (width > kColumns * kThreads) basalt::throw_runtime("mistral5 latent_norm_f16: at most 768 values a row");
    latent_norm_f16_kernel<<<(unsigned) tokens, kThreads, 0, (cudaStream_t) stream>>>(a, b, width, norm, eps, out);
    check("latent_norm_f16");
}

}  // namespace basalt::models::mistral5
