// src/kernels/cuda/dense_ops_common.cuh - what every part of dense_ops.cu shares: the attention head width, the launch
// error check, the block count of a launch, and the warp and block sums.
#pragma once

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int HD = 256;   // attention head width

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

// (Lapilli) compute capability below 8.0 (the V100): no cp.async (volta_compat emulates it); read once per device
bool volta_card() {
    static std::atomic<int> major_of[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int m = major_of[dev].load(std::memory_order_acquire);
    if (m == 0) {
        if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || m <= 0) {
            cudaGetLastError();
            return false;
        }
        major_of[dev].store(m, std::memory_order_release);
    }
    return m < 8;
}

std::atomic<int> g_f32_rows_dot_mode{0};   // f32_rows_dot_mode
std::atomic<int> g_bf16_rows_dot_mode{0};  // bf16_rows_dot_mode

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// sum over the block (blockDim.x a multiple of 32, at most 1024); every thread gets the total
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

}  // namespace
}  // namespace basalt::kernels
