// src/dense/hgemm.hpp - (Lapilli, V100) a prompt chunk's NVFP4 and Q8_0 products on cuBLAS's FP16 tensor-core GEMM.
//
// The V100 has no FP4 tensor cores: MMQ emulates the int8 products on tiles of HMMA and rescales every 16 values (one
// UE4M3 scale per 16 E2M1 values), which held the 27B's prompt read at ~49 TFLOPS of the card's 125 (72 % of a 16K read,
// nvprof). Here the weights are decoded to FP16 (exact: an E2M1 value times its UE4M3 scale needs at most
// 6 bits of mantissa and stays within FP16's range), the activations rounded to FP16 rows instead of MMQ's q8_1
// blocks, and the product runs on cublasGemmEx with FP32 sums, the tensor scale left out as MMQ leaves it. The idea:
// ninfer-v100 (Apache-2.0), which stages FP16 activations and runs its prompt GEMMs on the tensor cores.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace basalt::dense {

class Hgemm {
public:
    Hgemm() = default;
    ~Hgemm();
    Hgemm(const Hgemm&) = delete;
    Hgemm& operator=(const Hgemm&) = delete;

    /// Allocates the FP16 images once: `x_elems` activation values (a chunk's rows at the widest input), `w_elems` weight
    /// values (the largest matrix), and the cuBLAS handle. False when the card has no room (said once): MMQ stays.
    bool ready(size_t x_elems, size_t w_elems);
    bool usable() const { return ok_; }
    bool tried() const { return tried_; }

    /// x: T rows of `cols` FP32 values (ld = cols) into the FP16 activation image (saturated at +-65504).
    void act(const float* x, int64_t T, int64_t cols, void* stream);
    /// The activation image from the BF16 residual rows x, normed by w (kernels::rms_norm_rows then act, in one kernel: the
    /// same bits), `keep` (FP32 rows, may be null) the normed rows too.
    void norm_act(const uint16_t* x, const float* w, float eps, int64_t T, int64_t cols, float* keep, void* stream);
    /// The activation image from a SwiGLU's products g and u [T][width] and their FP32 scales (swiglu_scaled then act, in one
    /// kernel: the same bits).
    void swiglu_act(const float* g, const float* u, const float* sg, const float* su, int64_t T, int64_t width, void* stream);

    /// y [T][rows] (ld = ldy) = W . x for W an NVFP4 matrix (ggml type 40, rows x cols, row-major blocks) or (Lapilli) a
    /// Q8_0 one (ggml type 8: each value an int8 times its 32-value block's FP16 scale, that product rounded to FP16 once
    /// decoded, where MMQ keeps it exact but rounds the activations to 8 bits) and the activation image `act` left: the
    /// product without the matrix's tensor scale, as MMQ leaves it, or times it (`scale`, a device float: cuBLAS's alpha, the
    /// same bits as a product scaled after).
    void product(const void* w, int64_t rows, int64_t cols, float* y, int64_t ldy, int64_t T, void* stream, int type = 40,
                 const float* scale = nullptr);
    /// product, false on a cuBLAS error instead of stopping the process (the parity test tries every algorithm)
    bool try_product(const void* w, int64_t rows, int64_t cols, float* y, int64_t ldy, int64_t T, void* stream, int type = 40,
                     const float* scale = nullptr);

    /// The cublasGemmAlgo_t of the products, the same at every shape: CUBLAS_GEMM_ALGO4_TENSOR_OP (104) unless
    /// BASALT_DENSE_HGEMM_ALGO=N picks CUBLAS_GEMM_ALGO<N>_TENSOR_OP (100 + N), or =99 cuBLAS's own pick at each shape
    /// (CUBLAS_GEMM_DEFAULT_TENSOR_OP). Measured on a V100 (dense_hgemm_rows_parity): cuBLAS's own pick takes
    /// another algorithm for a chunk of other rows and rounds a row otherwise (rule "C" broken: 0 to 7 chunks of 9 keep
    /// the full chunk's bits); 104 keeps them at every shape tried, 62 / 76 / 54 TFLOPS against 73 / 77 / 54 (gate/up,
    /// down, a small one).
    void set_algo(int algo) { algo_ = algo; }
    int algo() const { return algo_; }
    /// The weight rows of one cuBLAS call, of a matrix of `rows` at T activation rows, and the rounds its calls take.  cuBLAS
    /// gives an SM a tile of 128 weight rows by 256 activation rows and runs the weight rows first: past some thousands of
    /// them a weight row is out of the L2 cache each time it comes back (the 27B's gate/up, 17408 rows: 65 TFLOPS whole, 82 in
    /// slices of 2560).  So the slice that takes the least time by a count: each call's tiles in whole rounds of the card's
    /// SMs, a round longer the more weight rows it spreads over (the numbers: a V100's, 128 to 4096 activation rows).  A row's
    /// bits are the whole product's (dense_hgemm_rows_parity).
    struct Slices {
        int64_t rows;    // of one call
        double rounds;   // of the SMs, all the calls
    };
    Slices slices(int64_t rows, int64_t T);
    /// Whether the products of n matrices of `type`, rows[i] x cols, read from the same T rows take less time here than on MMQ,
    /// by a count of a V100's (dense_hgemm_rows_parity times both): here each matrix's decode and its rounds, as long as its
    /// columns; there its operations.  A chunk of 1024 rows or more always does at these models' shapes, one of 128 seldom.
    bool faster(int type, const int64_t* rows, int n, int64_t cols, int64_t T);
    /// For the parity test: slices of `rows` weight rows whatever T (0: as many as the image holds; -1: slice_rows's own).
    void set_slice_rows(int64_t rows) { slice_rows_ = rows; }
    /// The scales read back so far forgotten (the parity test changes one in place).
    void forget_scales() { scales_.clear(); }

private:
    void* blas_ = nullptr;
    uint16_t* x_ = nullptr;
    uint16_t* w_ = nullptr;
    size_t x_elems_ = 0, w_elems_ = 0;
    int64_t x_rows_ = 0, x_cols_ = 0;
    bool ok_ = false, tried_ = false;
    int algo_ = 104;   // CUBLAS_GEMM_ALGO4_TENSOR_OP
    int64_t slice_rows_ = -1;
    int sms_ = 0;   // the card's SMs, once asked
    std::unordered_map<uint64_t, Slices> slices_;   // by weight and activation rows
    std::unordered_map<const float*, float> scales_;   // the matrices' scales read back, once each
    float scale_of(const float* p);
    void image(int64_t T, int64_t cols);   // T rows of cols values in the activation image: the room, then its shape
};

}  // namespace basalt::dense
