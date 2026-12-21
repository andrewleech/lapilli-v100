// src/models/inkling2/dflash2_internal.hpp - constants and helpers the DFlash 2 translation units share.
#pragma once

#include "models/inkling2/dflash2.hpp"
#include "basalt/models/inkling2/dflash2_kernels.hpp"   // (Lapilli, V100) kDf2Dyn, kDf2Q, kDf2KV for blk_dims

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::models::inkling2 {

constexpr int kE = kWidth;
constexpr int kSoloCommitMax = 16;
constexpr int kRingExtra = 64;
// (Lapilli, V100) the block's nine products (Dflash2Layer::blk), each matrix's rows and columns padded to what dense_mmvq and the
// NVFP4 planes take (128 rows, 512 columns; 512 rows for the SwiGLU's halves): a product padded in columns reads rows padded with
// zeros, one padded in rows writes zeros past its own
enum Blk { kBlkConvA, kBlkQ, kBlkK, kBlkV, kBlkO, kBlkConvF, kBlkGate, kBlkUp, kBlkDown, kBlks };
struct BlkDims {
    int64_t rows, cols, R, C;   // the matrix's, the padded ones
};
inline int64_t pad_to(int64_t n, int64_t m) { return (n + m - 1) / m * m; }
inline BlkDims blk_dims(int b, int64_t n_ff) {
    const int64_t rows[kBlks] = {kDf2Dyn, kDf2Q, kDf2KV, kDf2KV, kE, kDf2Dyn, n_ff, n_ff, kE};
    const int64_t cols[kBlks] = {kE, kE, kE, kE, kDf2Q, kE, kE, kE, n_ff};
    return {rows[b], cols[b], pad_to(rows[b], b == kBlkGate || b == kBlkUp ? 512 : 128), pad_to(cols[b], 512)};
}
constexpr int kDynPad = (kDf2Dyn + 127) / 128 * 128;   // conv_a's and conv_f's padded rows

// (Lapilli) the card runs the window gemm's FP4 products (compute capability 10.0 and later), as dspark.cpp's fp4_window_card
inline bool fp4_window_device(int device) {
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return major >= 10;
}

inline uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

inline int64_t ring_cells(const Dflash2Geometry& d) { return (int64_t) d.window + kRingExtra; }

void ws_need(const Dflash2Geometry& d, size_t& partial, size_t& tickets);

}  // namespace basalt::models::inkling2
