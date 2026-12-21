// src/models/inkling2/dspark_internal.hpp - constants and helpers the DSpark translation units share.
#pragma once

#include "models/inkling2/dspark.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace basalt::models::inkling2 {

constexpr int kE = kWidth;
constexpr int kQ = kHeads * kHeadDim;      // 3072
constexpr int kKV = kKvHeads * kHeadDim;   // 1024
constexpr uint64_t kKvScaleBytes = (uint64_t) kKvHeads * (kHeadDim / 64) * 2;   // a cell's int8 scales, K or V
constexpr int kFrRing = 32;                // positions whose Markov context the ring keeps
constexpr int kSlice = 8;                  // rows of one commit step (MMVQ's widest)
constexpr int kRingExtra = 64;             // a sliding-window layer's ring: its window, a block and a window's rows past it

inline int64_t ring_cells(const DsparkGeometry& d) { return (int64_t) d.window + kRingExtra; }
// (Lapilli) the drafter runs on a card without FP4 window gemms (a V100) through its Q8_0 path (DsparkWeights::q8_products),
// on by default since it was measured on a V100 (109 / 213 / 95 tok/s on the bench's conv / struct / prose
// against 77 / 75 / 78 without it, the same greedy text with and without it, inkling2_dspark_parity passing);
// BASALT_INK_DSPARK_V70=0 (read once) leaves it off there (dspark_finish_flags)
inline bool v70_drafter_on() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_INK_DSPARK_V70");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    return v;
}
// (Lapilli) the current card runs the window gemm's FP4 products (compute capability 10.0 and later)
inline bool fp4_window_card() {
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return major >= 10;
}
inline int64_t full_cells(int64_t context) { return context + kDsBlock; }

void ws_need(const DsparkGeometry& d, size_t& partial, size_t& tickets);

}  // namespace basalt::models::inkling2
