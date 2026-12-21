#pragma once
// (Lapilli, V100) sm_80's warp reductions (__reduce_add_sync, __reduce_min_sync, __reduce_max_sync, __reduce_and_sync,
// __reduce_or_sync, __reduce_xor_sync) for a device pass below compute capability 8.0, where CUDA does not declare them:
// the same results as a tree of __shfl_xor_sync over the whole warp (integer sums, minima, maxima and bitwise operations
// are exact in any order). Upstream's kernels call them with a full mask only; any other mask stops the kernel (__trap)
// rather than reduce over lanes outside it. A device pass for 8.0 and newer, and the host pass, see CUDA's own.
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800

namespace basalt::volta_reduce {
template <class T, class Op>
__device__ __forceinline__ T tree(unsigned mask, T v, Op op) {
    if (mask != 0xffffffffu) __trap();
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
}  // namespace basalt::volta_reduce

__device__ __forceinline__ unsigned __reduce_add_sync(unsigned mask, unsigned v) {
    return basalt::volta_reduce::tree(mask, v, [](unsigned a, unsigned b) { return a + b; });
}
__device__ __forceinline__ int __reduce_add_sync(unsigned mask, int v) {
    return basalt::volta_reduce::tree(mask, v, [](int a, int b) { return (int) ((unsigned) a + (unsigned) b); });
}
__device__ __forceinline__ unsigned __reduce_min_sync(unsigned mask, unsigned v) {
    return basalt::volta_reduce::tree(mask, v, [](unsigned a, unsigned b) { return a < b ? a : b; });
}
__device__ __forceinline__ int __reduce_min_sync(unsigned mask, int v) {
    return basalt::volta_reduce::tree(mask, v, [](int a, int b) { return a < b ? a : b; });
}
__device__ __forceinline__ unsigned __reduce_max_sync(unsigned mask, unsigned v) {
    return basalt::volta_reduce::tree(mask, v, [](unsigned a, unsigned b) { return a > b ? a : b; });
}
__device__ __forceinline__ int __reduce_max_sync(unsigned mask, int v) {
    return basalt::volta_reduce::tree(mask, v, [](int a, int b) { return a > b ? a : b; });
}
__device__ __forceinline__ unsigned __reduce_and_sync(unsigned mask, unsigned v) {
    return basalt::volta_reduce::tree(mask, v, [](unsigned a, unsigned b) { return a & b; });
}
__device__ __forceinline__ unsigned __reduce_or_sync(unsigned mask, unsigned v) {
    return basalt::volta_reduce::tree(mask, v, [](unsigned a, unsigned b) { return a | b; });
}
__device__ __forceinline__ unsigned __reduce_xor_sync(unsigned mask, unsigned v) {
    return basalt::volta_reduce::tree(mask, v, [](unsigned a, unsigned b) { return a ^ b; });
}

#endif
