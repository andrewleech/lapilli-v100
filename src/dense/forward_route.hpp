// src/dense/forward_route.hpp - where a decode window's products run (the window gemm, MMQ, iq_mmvq, dense_mmvq or the
// FP16 copies) and the activations readied for them.
#pragma once

#include "internal.hpp"

#include "basalt/kernels/dense_mmvq.hpp"   // (Lapilli, V100)
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cstdlib>

namespace basalt::dense {

namespace forward_detail {

namespace wg = kernels::wgemm;

// A decode window's products: F8 and NVFP4-plane matrices on window_gemm, whose rows' arithmetic never depends on the
// window's rows (up to Model::rows) and which applies the tensor scale; others (the drafters' Q8_0) on MMQ with the tile of
// kNarrow or Model::rows rows whatever the window's rows (activations quantized for the whole tile, the bounds {0, T} saying
// which rows are written), the scale applied after.  The window gemm's activations go to m.ws.xq, MMQ's to m.ws.x8.
static inline bool on_wg(int type) { return type == kTypeF8 || type == kTypeNvfp4Planes || type == kTypeQ8P; }
// the scale the step after a prompt chunk product applies: an NVFP4 matrix's on MMQ (its product leaves it out), none after
// F8 and NVFP4 planes (their products apply it)
static inline const float* post_scale(const Linear& l) { return l.type == kTypeF8 || l.type == kTypeNvfp4Planes ? nullptr : l.scale; }
static inline int mmq_tile(const Model& m, int T) { return T <= kNarrow ? kNarrow : m.rows; }
// (Lapilli, V100) A decode window's NVFP4 and Q8_0 products of up to kMmvqRows rows run on iq_mmvq where the card has no
// FP4 tensor cores: dp4a, one warp per weight row, each weight part decoded once for every row of the window. MMQ's NVFP4
// path there emulates int8 mma on tiles of 8 rows (one row: 18 tok/s, a third of what the weights' bytes allow). Its
// activations are q8_1 rows (n_in / 32 blocks each), not MMQ's blocks: wact and mmq_run both read this one test, and every
// decode-window product takes its activations from wact (wnorm, resid_act).  Prompt chunks (gemm, chunk_act) keep MMQ.
// BASALT_DENSE_MMVQ_ROWS (read once, 0 to kBatch; default kBatch): the widest window off MMQ, 0 = MMQ for every window (the
// same binary for an A/B). Measured on a V100 (27B), a verify window's median: iq_mmvq 29.9 / 32.0 / 40.6 /
// 47.9 / 57.5 / 65.9 / 74.6 / 82.4 ms for 1 to 8 rows (each row re-reads its activations), MMQ 57.2 to 60.6 ms for any of
// them (its 128-row tiles at one block an SM): 4 rows on iq_mmvq gave 56.5 / 152 / 50 j/s conv / struct / prose with the
// block drafter, 0 gave 63 / 153 / 38.  dense_mmvq (below) beats MMQ at nearly every width up to 16 (its table says where).
constexpr int kMmvqRows = kBatch;
static inline int mmvq_rows() {
    static const int v = [] {
        const char* e = std::getenv("BASALT_DENSE_MMVQ_ROWS");
        const int r = e && *e ? std::atoi(e) : kMmvqRows;
        return r < 0 ? 0 : r > kBatch ? kBatch : r;
    }();
    return v;
}
// (Lapilli, V100) BASALT_DENSE_MMVQ_SPLIT (read once; default 1): those products on dense_mmvq, the same q8_1 values in a
// layout whose 16 activation bytes a lane reads in one load at a constant offset per column (iq_mmvq's q8_1 blocks: four
// loads over five cache lines each, hence the 8 ms each further row of a window cost); the same bits as iq_mmvq
// (dense_mmvq_bench), at the widths where it beats MMQ (dense_mmvq_faster: its measured table), MMQ at the others.  0 =
// iq_mmvq up to BASALT_DENSE_MMVQ_ROWS (an A/B on the same binary: 0 with 4 rows is the engine before dense_mmvq).
static inline bool mmvq_split_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_DENSE_MMVQ_SPLIT");
        return !(e && *e == '0');
    }();
    return on;
}
// (Lapilli, V100) BASALT_DENSE_MMVQ_VARIANT (read once; unset or 0: dense_mmvq's measured table):
// one variant at every width, 21 = the tensor cores (fp16, not the same bits: the quality gate runs through it this way).
// BASALT_DENSE_MMA (read once; default 0: one arithmetic at every width): 1 sends the widths where they win (5 rows and
// more) to the tensor cores: the fastest (struct 246 against 179 j/s), but a row's result then depends on its window's
// width, and the greedy text on the drafter's choices (measured: it changed from one run to the next).
// BASALT_DENSE_HMMA (read once; default 1): the widths where they win to the tensor cores with dp4a's arithmetic (variant
// 23: the same bits at every width); 0 = dp4a at every width.
static inline void dense_variant_once() {
    static const bool done = [] {
        const char* e = std::getenv("BASALT_DENSE_MMVQ_VARIANT");
        if (e && *e) kernels::dense_mmvq_set_rows_per_warp(std::atoi(e));
        const char* m = std::getenv("BASALT_DENSE_MMA");
        if (m && *m == '1') kernels::dense_mmvq_set_tensor_cores(true);
        const char* x = std::getenv("BASALT_DENSE_HMMA");
        if (x && *x == '0') kernels::dense_mmvq_set_exact(false);
        return true;
    }();
    (void) done;
}
// where a decode window's product of matrix `l` runs: wact and the products ask with the same matrix and T (the layout of
// dense_mmvq is the window's, T rows a chunk).  F16: the activations are FP16 rows in m.ws.xq (a SwiGLU's in m.ws.hq) and
// f16_product applies the scale.
enum class Route { Mmq, Iq, Dense, F16 };
// the route on the int8 blocks, whatever the window's FP16 products do
static inline Route q8_route(int type, int64_t cols, int T) {
    dense_variant_once();
    if (!(type == kTypeNvfp4 || type == kTypeQ8_0) || T > mmvq_rows() || fp4_hardware()) return Route::Mmq;
    if (!mmvq_split_on() || cols % kernels::kDenseChunk != 0 || T > kernels::kDenseMaxRows) return Route::Iq;
    return kernels::dense_mmvq_faster(type, T) ? Route::Dense : Route::Mmq;
}
static inline bool on_f16(const Model& m, const Linear& l, int T) { return l.f16 != nullptr && !on_wg(l.type) && f16_window_rows(m, T); }
static inline Route route(const Model& m, const Linear& l, int T) { return on_f16(m, l, T) ? Route::F16 : q8_route(l.type, l.cols, T); }
static inline void f16_run(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {   // y [T][rows] = scale W x
    f16_product(m, l, static_cast<const uint16_t*>(xq), y, T, s);
}

// rows 0..T-1 of x readied for products of `l`
static inline const void* wact(Model& m, const float* x, const Linear& l, int T, cudaStream_t s) {
    const int type = l.type;
    const int64_t cols = l.cols;
    if (on_wg(type)) {
        wg::pack(x, cols, cols, T, m.ws.xq, s);
        return m.ws.xq;
    }
    const Route r = route(m, l, T);   // T q8_1 rows (iq_mmvq or dense_mmvq's layout), within the kBatch rows of q8_slot
    if (r == Route::F16) {
        kernels::f32_to_f16_sat(x, static_cast<uint16_t*>(m.ws.xq), (int64_t) T * cols, s);
        return m.ws.xq;
    }
    if (r == Route::Dense) {
        kernels::dense_quantize_q8(x, T, cols, m.ws.x8, s);
        return m.ws.x8;
    }
    if (r == Route::Iq) {
        kernels::quantize_q8_1_rows(x, T, cols, m.ws.x8, s);
        return m.ws.x8;
    }
    prefill::mmq::quantize(x, nullptr, m.ws.x8, type, cols, cols, mmq_tile(m, T), s);
    return m.ws.x8;
}
// the RMS norm of x's rows into xn, readied for products of `l` (one kernel on the window gemm)
static inline const void* wnorm(Model& m, const float* x, const float* w, float* xn, const Linear& l, int T, float eps, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::norm_pack(x, w, eps, l.cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, l.cols, eps, s);
    return wact(m, xn, l, T, s);
}
// the same for BF16 rows (the residual); on dense_mmvq's and the FP16 route the norm and the conversion are one kernel (the
// same xn and the same activations: dense_fused_parity)
static inline const void* wnorm(Model& m, const uint16_t* x, const float* w, float* xn, const Linear& l, int T, float eps, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::norm_pack(x, w, eps, l.cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    const Route r = route(m, l, T);
    if (r == Route::F16) {
        kernels::rms_norm_rows_f16(x, w, static_cast<uint16_t*>(m.ws.xq), xn, T, l.cols, eps, s);
        return m.ws.xq;
    }
    if (r == Route::Dense) {
        kernels::dense_norm_quantize(x, w, xn, eps, T, l.cols, m.ws.x8, s);
        return m.ws.x8;
    }
    kernels::rms_norm_rows(x, w, xn, T, l.cols, eps, s);
    return wact(m, xn, l, T, s);
}

}  // namespace forward_detail

}  // namespace basalt::dense
