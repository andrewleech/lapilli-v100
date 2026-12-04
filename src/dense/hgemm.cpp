// src/dense/hgemm.cpp - (Lapilli, V100) a prompt chunk's NVFP4 and Q8_0 products on cuBLAS's FP16 tensor-core GEMM (hgemm.hpp).
#include "hgemm.hpp"

#include "basalt/kernels/decode_f16.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::dense {

namespace {
constexpr int kTypeNvfp4 = 40;              // ggml NVFP4: 64 values in a 36-byte block (4 UE4M3 scales, 32 bytes of E2M1)
constexpr int kTypeQ8_0 = 8;                // ggml Q8_0: 32 values in a 34-byte block (an FP16 scale, 32 int8)

}  // namespace

Hgemm::~Hgemm() {
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (x_) cudaFree(x_);
    if (w_) cudaFree(w_);
}

bool Hgemm::ready(size_t x_elems, size_t w_elems) {
    if (tried_) return ok_;
    tried_ = true;
    cublasHandle_t h = nullptr;
    if (cudaMalloc((void**) &x_, x_elems * 2) != cudaSuccess || cudaMalloc((void**) &w_, w_elems * 2) != cudaSuccess ||
        cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        cudaGetLastError();
        if (x_) cudaFree(x_);
        if (w_) cudaFree(w_);
        x_ = w_ = nullptr;
        basalt::log::warn("basalt dense", "prompt hgemm: no room for its FP16 images (%.0f MiB): the prompt products stay on MMQ",
                          (double) (x_elems + w_elems) * 2 / 1048576.0);
        return false;
    }
    blas_ = h;
    if (const char* e = std::getenv("BASALT_DENSE_HGEMM_ALGO"); e != nullptr && e[0] >= '0' && e[0] <= '9') {
        const int n = std::atoi(e);
        if (n == 99) algo_ = (int) CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        else if (n >= 0 && n <= 15) algo_ = (int) CUBLAS_GEMM_ALGO0_TENSOR_OP + n;
    }
    x_elems_ = x_elems;
    w_elems_ = w_elems;
    ok_ = true;
    basalt::log::info("basalt dense", "prompt hgemm: NVFP4 and Q8_0 prompt products on the FP16 tensor cores (%.0f MiB of FP16 images)",
                      (double) (x_elems + w_elems) * 2 / 1048576.0);
    return true;
}

void Hgemm::image(int64_t T, int64_t cols) {
    if ((size_t) (T * cols) > x_elems_) {
        basalt::log::error("basalt dense", "prompt hgemm: %lld x %lld activations for an image of %zu", (long long) T,
                           (long long) cols, x_elems_);
        std::exit(1);
    }
    x_rows_ = T;
    x_cols_ = cols;
}

void Hgemm::act(const float* x, int64_t T, int64_t cols, void* stream) {
    image(T, cols);
    kernels::f32_to_f16_sat(x, x_, T * cols, stream);
}

void Hgemm::norm_act(const uint16_t* x, const float* w, float eps, int64_t T, int64_t cols, float* keep, void* stream) {
    image(T, cols);
    kernels::rms_norm_rows_f16(x, w, x_, keep, T, cols, eps, stream);
}

void Hgemm::swiglu_act(const float* g, const float* u, const float* sg, const float* su, int64_t T, int64_t width, void* stream) {
    image(T, width);
    kernels::swiglu_scaled_f16(g, u, sg, su, x_, T * width, stream);
}

Hgemm::Slices Hgemm::slices(int64_t rows, int64_t T) {
    const uint64_t key = ((uint64_t) rows << 24) | (uint64_t) T;
    if (const auto it = slices_.find(key); it != slices_.end()) return it->second;
    if (sms_ == 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms_ <= 0)
            sms_ = 80;   // a V100's
    }
    constexpr int64_t kTile = 128, kTileT = 256;
    constexpr double kCall = 0.03;                    // a call more, in rounds
    constexpr double kSpread = 0.25;                  // a round over kWide tiles of weight rows or more: that much longer, ..
    constexpr double kNarrow = 20.0, kWide = 120.0;   // .. and no longer up to kNarrow
    const int64_t tiles = (rows + kTile - 1) / kTile, across = (T + kTileT - 1) / kTileT;
    const double again = 1.0 - 1.0 / (double) across;   // the share of the tiles that read weight rows another one read
    const auto rounds = [&](int64_t m) {
        const double wide = std::min(1.0, std::max(0.0, ((double) m - kNarrow) / (kWide - kNarrow)));
        return (double) ((m * across + sms_ - 1) / sms_) * (1.0 + kSpread * again * wide) + kCall;
    };
    int64_t best = tiles;
    double least = 0.0;
    for (int64_t m = 1; m <= tiles; ++m) {
        const int64_t rest = tiles % m;
        const double t = (double) (tiles / m) * rounds(m) + (rest > 0 ? rounds(rest) : 0.0);
        if (m == 1 || t < least) {
            best = m;
            least = t;
        }
    }
    if (slices_.size() >= 4096) slices_.clear();
    return slices_.emplace(key, Slices{best * kTile, least}).first->second;
}

bool Hgemm::faster(int type, const int64_t* rows, int n, int64_t cols, int64_t T) {
    // ms, on a V100 at its full clocks: a round of the SMs, a tile of each along `cols`; the decode to FP16 (bytes written per
    // ms); a call of the two kernels
    constexpr double kRound = 0.02, kRoundPerCol = 0.052 / 1024.0, kCall = 0.02, kDecodeFp4 = 560e6, kDecodeQ8 = 460e6;
    // MMQ: operations per ms, and what a product takes besides
    constexpr double kMmqFp4 = 38e9, kMmqQ8 = 30e9, kMmqCall = 0.03;
    constexpr double kMargin = 0.95;   // MMQ keeps a tie
    const bool fp4 = type == kTypeNvfp4;
    double here = 0.0, mmq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double values = (double) rows[i] * (double) cols;
        here += kCall + 2.0 * values / (fp4 ? kDecodeFp4 : kDecodeQ8) + slices(rows[i], T).rounds * (kRound + kRoundPerCol * (double) cols);
        mmq += kMmqCall + 2.0 * values * (double) T / (fp4 ? kMmqFp4 : kMmqQ8);
    }
    return here < kMargin * mmq;
}

float Hgemm::scale_of(const float* p) {
    const auto it = scales_.find(p);
    if (it != scales_.end()) return it->second;
    float v = 1.0f;
    if (cudaMemcpy(&v, p, sizeof v, cudaMemcpyDeviceToHost) != cudaSuccess) {
        basalt::log::error("basalt dense", "prompt hgemm: a scale could not be read: %s", cudaGetErrorString(cudaGetLastError()));
        std::exit(1);
    }
    scales_.emplace(p, v);
    return v;
}

void Hgemm::product(const void* w, int64_t rows, int64_t cols, float* y, int64_t ldy, int64_t T, void* stream, int type,
                    const float* scale) {
    if (!try_product(w, rows, cols, y, ldy, T, stream, type, scale)) std::exit(1);
}

bool Hgemm::try_product(const void* w, int64_t rows, int64_t cols, float* y, int64_t ldy, int64_t T, void* stream, int type,
                        const float* scale) {
    if (T != x_rows_ || cols != x_cols_ || cols % 64 != 0 || (type != kTypeNvfp4 && type != kTypeQ8_0)) {
        basalt::log::error("basalt dense", "prompt hgemm: a %lld x %lld product of type %d on %lld x %lld activations",
                           (long long) rows, (long long) cols, type, (long long) x_rows_, (long long) x_cols_);
        std::exit(1);
    }
    cublasHandle_t h = (cublasHandle_t) blas_;
    if (cublasSetStream(h, (cudaStream_t) stream) != CUBLAS_STATUS_SUCCESS) return false;
    // the weight rows decoded a slice at a time
    const int64_t fit = std::max<int64_t>(1, (int64_t) (w_elems_ / (size_t) cols));
    const int64_t most = slice_rows_ < 0 ? slices(rows, T).rows : slice_rows_ > 0 ? slice_rows_ : rows;
    const int64_t slice = std::min<int64_t>(std::min<int64_t>(rows, most), fit);
    const size_t row_bytes = kernels::iq_row_bytes(type, cols);
    const float alpha = scale ? scale_of(scale) : 1.0f, zero = 0.0f;
    for (int64_t r0 = 0; r0 < rows; r0 += slice) {
        const int64_t n = std::min<int64_t>(slice, rows - r0);
        kernels::decode_f16(type, (const uint8_t*) w + (size_t) r0 * row_bytes, n * cols, w_, stream);
        // column-major view: Y^T[n, T] (rows r0.. of each output row) = W_slice[n, K] . X^T[K, T]
        const cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) T, (int) cols, &alpha, w_, CUDA_R_16F,
                                               (int) cols, x_, CUDA_R_16F, (int) cols, &zero, y + r0, CUDA_R_32F, (int) ldy,
                                               CUBLAS_COMPUTE_32F, (cublasGemmAlgo_t) algo_);
        if (st != CUBLAS_STATUS_SUCCESS) {
            basalt::log::error("basalt dense", "prompt hgemm: cublasGemmEx (algorithm %d, %lld x %lld x %lld) failed: status %d",
                               algo_, (long long) n, (long long) T, (long long) cols, (int) st);
            return false;
        }
    }
    return true;
}

}  // namespace basalt::dense
