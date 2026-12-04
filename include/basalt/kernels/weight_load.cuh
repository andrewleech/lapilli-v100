#pragma once
// (Lapilli) A matrix's weights, read once a window.  On Volta with the cache-streaming hint: they are then the first lines to leave
// the L2 (6 MB on a V100), and the megabytes a product reads do not push out what the kernels around it read again, their code
// first of all.  A decode window is hundreds of small kernels between the products; one whose instructions come back from the
// memory takes 4 to 20 us more than with them in the L2 (0.3 us a KiB of code), and each did, at every layer.  The bits are the
// same.  Wide loads only: such a line does not stay in L1 for the next small piece of it (2-byte loads of the same 34-byte blocks
// lost 5 to 13 %).  ld_weight: a plain load elsewhere; ldg_weight: the read-only path's.
#include <cuda_fp16.h>
#include <cstdint>

namespace basalt::volta {

template <class T> __device__ __forceinline__ T ld_weight(const T* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return __ldcs(p);
#else
    return *p;
#endif
}
template <class T> __device__ __forceinline__ T ldg_weight(const T* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    return __ldcs(p);
#else
    return __ldg(p);
#endif
}

}  // namespace basalt::volta
