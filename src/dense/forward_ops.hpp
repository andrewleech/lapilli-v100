// src/dense/forward_ops.hpp - what the dense stack's forward files share: the products on the window gemm and on MMQ, and a
// layer's attention, GDN and FFN steps of a decode window and of a prompt chunk.
#pragma once

#include "internal.hpp"

#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/kernels/dense_mmvq.hpp"   // (Lapilli, V100)
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/moe_hgemm.hpp"   // (Lapilli, V100)
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "basalt/spec/dflash2_block.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/elementwise.hpp"

#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <initializer_list>
#include <cstddef>
#include <vector>
#include <cstdint>
#include <string>

namespace basalt::dense {

// The forward's own helpers: their namespace keeps these names apart from the same names in the dense stack's other files.
namespace forward_detail {


static inline bool cuda_ok(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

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
// the vocabulary rows the block drafter's head scores: the first kDraftVocab when the head is in planes or F8, else all
static inline int64_t draft_vocab(const Model& m) {
    const Linear& hd = m.w.head;
    // (Lapilli, V100) a Q8_0 head on a card without FP8 tensor cores is the pack's F8 head turned at load (models/qwen35/
    // adapter.cpp), rows in the same order. Its product is the window's staged MMVQ there, which the whole vocabulary that
    // upstream scores since 67fca04f (kDraftVocab 262144: every row of the 27B's head) makes 75 % slower (1.56 -> 2.72 ms a window),
    // for as many drafts accepted (27B, 7630 tokens: 7048 of 7772 against 7053 of 7774): the first kDraftVocabV70 rows,
    // as in v0.11. The drafter only proposes: the verified tokens are the same.
    if (hd.type == kTypeQ8_0 && !fp4_hardware()) return hd.rows > kDraftVocabV70 ? kDraftVocabV70 : m.g.n_vocab;
    const bool lead = hd.type == kTypeNvfp4Planes || hd.type == kTypeF8;
    return lead && hd.rows > kDraftVocab ? kDraftVocab : m.g.n_vocab;
}

// rows 0..T-1 of x readied for products of `type`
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
// where a decode window's product of `type` with `cols` inputs runs: wact and mmq_run ask with the same three (the layout
// of dense_mmvq is the window's, T rows a chunk)
enum class Route { Mmq, Iq, Dense };
static inline Route route(int type, int64_t cols, int T) {
    dense_variant_once();
    if (!(type == kTypeNvfp4 || type == kTypeQ8_0) || T > mmvq_rows() || fp4_hardware()) return Route::Mmq;
    if (!mmvq_split_on() || cols % kernels::kDenseChunk != 0 || T > kernels::kDenseMaxRows) return Route::Iq;
    return kernels::dense_mmvq_faster(type, T) ? Route::Dense : Route::Mmq;
}

static inline const void* wact(Model& m, const float* x, int type, int64_t cols, int T, cudaStream_t s) {
    if (on_wg(type)) {
        wg::pack(x, cols, cols, T, m.ws.xq, s);
        return m.ws.xq;
    }
    const Route r = route(type, cols, T);   // T q8_1 rows (iq_mmvq or dense_mmvq's layout), within the kBatch rows of q8_slot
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
// the RMS norm of x's rows into xn, readied for products of `type` (one kernel on the window gemm)
static inline const void* wnorm(Model& m, const float* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the same for BF16 rows (the residual); on dense_mmvq's route the norm and the quantizer are one kernel (the same xn and
// the same activations: dense_fused_parity)
static inline const void* wnorm(Model& m, const uint16_t* x, const float* w, float* xn, int type, int64_t cols, int T, float eps,
                  cudaStream_t s) {
    if (on_wg(type)) {
        wg::norm_pack(x, w, eps, cols, T, m.ws.xq, xn, s);
        return m.ws.xq;
    }
    if (route(type, cols, T) == Route::Dense) {
        kernels::dense_norm_quantize(x, w, xn, eps, T, cols, m.ws.x8, s);
        return m.ws.x8;
    }
    kernels::rms_norm_rows(x, w, xn, T, cols, eps, s);
    return wact(m, xn, type, cols, T, s);
}
// the window's first rows: the embedding (BF16 in the pack) into the BF16 residual, exactly
static inline void embed_rows(Model& m, const int32_t* tok, int T, cudaStream_t s) {
    const int H = m.g.n_embd;
    kernels::iq_embed_rows(30, m.w.embd, (size_t) H * 2, tok, T, H, m.ws.tmp, s);
    kernels::to_bf16(m.ws.tmp, m.ws.x, (int64_t) T * H, s);
}
static inline void mmq_run(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
    const Route r = route(l.type, l.cols, T);   // y [T][rows], as MMQ leaves it (ld = rows); the tensor scale still the caller's
    if (r == Route::Dense) {
        kernels::dense_mmvq(l.type, l.w, xq, y, (int) l.cols, (int) l.rows, T, s);
        return;
    }
    if (r == Route::Iq) {
        kernels::iq_mmvq(l.type, l.w, xq, y, (int) l.cols, (int) l.rows, T, s);
        return;
    }
    prefill::mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = prefill::mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = m.ws.bounds;
    p.ids = m.ws.iota;
    p.total_rows = mmq_tile(m, T);
    p.max_rows = mmq_tile(m, T);
    p.opt_rows = mmq_tile(m, T);
    p.dst = y;
    p.ld_dst = l.rows;
    m.mmq->run(p, s);
}
static inline wg::Call wcall(const Linear& l, wg::Epilogue epi = wg::Epilogue::Store) {
    wg::Call c;
    c.fmt = l.type == kTypeF8 ? wg::Format::F8 : l.type == kTypeQ8P ? wg::Format::Q8 : wg::Format::Nvfp4;
    c.K = l.cols;
    c.epi = epi;
    return c;
}
static inline wg::Matrix wmat(const Linear& l, float* y) {
    wg::Matrix w{(const uint8_t*) l.w, l.rows, l.scale, y, l.rows};
    w.row_scales = l.row_scales;
    return w;
}

// y [T][rows] = scale W x (on dense_mmvq's route the scale is applied by the product's store: scale_values' multiply)
static inline void prod(Model& m, const Linear& l, const void* xq, float* y, int T, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::Call c = wcall(l);
        c.m[0] = wmat(l, y);
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    if (route(l.type, l.cols, T) == Route::Dense) {
        const kernels::DenseSeg sg{l.w, (int) l.rows, l.scale, y};
        kernels::dense_mmvq_segs(l.type, &sg, 1, xq, (int) l.cols, T, s);
        return;
    }
    mmq_run(m, l, xq, y, T, s);
    if (l.scale) kernels::scale_values(y, l.scale, (int64_t) T * l.rows, s);
}
// Several matrices of one input (x, readied in xq for `type`): one window gemm call when they all run there alike.
struct Out {
    const Linear* l;
    float* y;
};
static inline void prod_group(Model& m, const float* x, const void* xq, int type, std::initializer_list<Out> outs, int T, cudaStream_t s) {
    bool one = on_wg(type) && outs.size() <= (size_t) wg::kMaxMatrices;
    for (const Out& o : outs) one = one && o.l->type == type && o.l->cols == outs.begin()->l->cols;
    if (one) {
        wg::Call c = wcall(*outs.begin()->l);
        c.n = 0;
        for (const Out& o : outs) c.m[c.n++] = wmat(*o.l, o.y);
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    // (Lapilli, V100) the matrices of one input on dense_mmvq's route: one launch, each with its scale (the same bits as
    // one prod each; the small k and v rows share the launch with q)
    bool dense = outs.size() <= (size_t) kernels::kDenseMaxSegs;
    for (const Out& o : outs) dense = dense && o.l->type == type && o.l->cols == outs.begin()->l->cols;
    if (dense && route(type, outs.begin()->l->cols, T) == Route::Dense) {
        kernels::DenseSeg sg[kernels::kDenseMaxSegs];
        int n = 0;
        for (const Out& o : outs) sg[n++] = {o.l->w, (int) o.l->rows, o.l->scale, o.y};
        kernels::dense_mmvq_segs(type, sg, n, xq, (int) outs.begin()->l->cols, T, s);
        return;
    }
    for (const Out& o : outs) {
        if (o.l->type != type) xq = wact(m, x, type = o.l->type, o.l->cols, T, s);
        prod(m, *o.l, xq, o.y, T, s);
    }
}
// x [T][rows] += scale W y into the BF16 residual (the add in fp32, rounded once; in the window gemm's epilogue)
static inline void prod_add(Model& m, const Linear& l, const void* yq, uint16_t* x, int T, cudaStream_t s) {
    if (on_wg(l.type)) {
        wg::Call c = wcall(l, wg::Epilogue::AddBf16);
        c.m[0] = wmat(l, nullptr);
        c.m[0].y16 = x;
        wg::gemm(c, yq, T, m.ws.w8, s);
        return;
    }
    if (route(l.type, l.cols, T) == Route::Dense) {   // the add in the product's store: add_scaled's FMUL, FADD, rounding
        kernels::dense_mmvq_add_bf16(l.type, l.w, l.scale, yq, x, (int) l.cols, (int) l.rows, T, s);
        return;
    }
    mmq_run(m, l, yq, m.ws.tmp, T, s);
    kernels::add_scaled(x, m.ws.tmp, l.scale, (int64_t) T * l.rows, s);
}
// h [T][rows] = silu(s_g gate x) (s_u up x): one window gemm call with the SwiGLU epilogue, which can also leave h as the
// next product's bf16 rows (`h16`; h may then be null)
static inline void prod_swiglu(Model& m, const Linear& gate, const Linear& up, const float* x, const void* xq, float* h, int T,
                 cudaStream_t s, void* h16 = nullptr) {
    if (gate.type == kTypeNvfp4Planes && up.type == gate.type) {
        wg::Call c = wcall(gate, wg::Epilogue::SwiGLU);
        c.n = 2;
        c.m[0] = wmat(gate, h);
        c.m[1] = wmat(up, nullptr);
        c.act_out = h16;
        wg::gemm(c, xq, T, m.ws.w8, s);
        return;
    }
    WindowScratch& b = m.ws;
    float* out = h ? h : b.h;
    if (on_wg(gate.type) || on_wg(up.type)) {   // products (their scales applied), then SwiGLU
        prod_group(m, x, xq, gate.type, {{&gate, b.g}, {&up, b.u}}, T, s);
        kernels::swiglu_scaled(b.g, b.u, nullptr, nullptr, out, T, gate.rows, gate.rows, s);
    } else if (up.type == gate.type && up.cols == gate.cols && route(gate.type, gate.cols, T) == Route::Dense) {
        const kernels::DenseSeg sg[2] = {{gate.w, (int) gate.rows, nullptr, b.g}, {up.w, (int) up.rows, nullptr, b.u}};
        kernels::dense_mmvq_segs(gate.type, sg, 2, xq, (int) gate.cols, T, s);   // one launch, the sums as mmq_run leaves them
        kernels::swiglu_scaled(b.g, b.u, gate.scale, up.scale, out, T, gate.rows, gate.rows, s);
    } else {
        mmq_run(m, gate, xq, b.g, T, s);
        if (up.type != gate.type) xq = wact(m, x, up.type, up.cols, T, s);
        mmq_run(m, up, xq, b.u, T, s);
        kernels::swiglu_scaled(b.g, b.u, gate.scale, up.scale, out, T, gate.rows, gate.rows, s);
    }
    if (h16) wg::pack(out, gate.rows, gate.rows, T, h16, s);
}

// The prompt chunk's residual stream: BF16 rows in ChunkScratch::x's buffer; its activations between the F8 / NVFP4
// products and the GDN and attention kernels are BF16 too (a model on other matrix types keeps FP32 activations).
static inline uint16_t* residual(ChunkScratch& b) { return reinterpret_cast<uint16_t*>(b.x); }

// (Lapilli, V100) a prompt chunk's NVFP4 and Q8_0 products run on cuBLAS's FP16 tensor cores (hgemm.hpp) where that takes
// less time than MMQ.  On a V100 that is everywhere but on a few rows (Hgemm::faster: up to 16, up to 48 of some matrices; a short
// message of a conversation is such a chunk): the matrices that read the same rows are multiplied together from their own blocks,
// or, in a wide chunk, decoded whole first, then run 256 rows at a time (Hgemm::products).  Either gives a row the same bits
// whatever its chunk (dense_hgemm_rows_parity), which MMQ does not (0 to 4 chunks of 9 at six of the 27B's shapes: its stream-k
// split is sized by the chunk).  On another card without FP4 tensor cores the decode is the only way, and a count says from what
// width it pays.
// Activations in FP16 rows instead of q8_1 blocks: the 27B's 100-block gate KLD 0.02281 against 0.02297.
// BASALT_DENSE_HGEMM=0: MMQ only; =1: the FP16 route at every chunk size; BASALT_DENSE_HGEMM_ROWS=N: from N rows.
// BASALT_DENSE_DIRECT=0 leaves the products on the matrices' own blocks out (hgemm.cpp).
static inline int hgemm_min_rows() {   // -1: never; 0: Hgemm::faster; N: from N rows
    static const int n = [] {
        const char* e = std::getenv("BASALT_DENSE_HGEMM");
        if (e != nullptr && e[0] == '0') return -1;
        if (e != nullptr && e[0] == '1') return 1;
        const char* r = std::getenv("BASALT_DENSE_HGEMM_ROWS");
        const int v = r ? std::atoi(r) : 0;
        return v > 0 ? v : 0;
    }();
    return n;
}
// (Lapilli, V100) BASALT_DENSE_HGEMM_Q8 (read once; default 1): the Q8_0 prompt products on the FP16 route too; 0 keeps them on
// MMQ (an A/B on the same binary, the NVFP4 ones unchanged)
static inline bool hgemm_q8_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_DENSE_HGEMM_Q8");
        return !(e && *e == '0');
    }();
    return on;
}

// Whether the products of these matrices (one type, one width), all read from the same T rows, take the FP16 route.
static inline bool fp16_products(Model& m, const Linear* const* ls, int n, int T) {
    const Linear& f = *ls[0];
    const int from = hgemm_min_rows();
    // (Lapilli, V100) NVFP4 and Q8_0 (Qwen3.6-35B-A3B's dense matrices, DaisyRose-27B's attention and GDN turned from F8):
    // MMQ runs Q8_0 on dp4a with the activations rounded to 8 bits, the FP16 tensor cores with them rounded to 16
    const bool typed = f.type == kTypeNvfp4 || (f.type == kTypeQ8_0 && hgemm_q8_on());
    if (!typed || from < 0 || f.cols % 64 != 0 || fp4_hardware()) return false;
    if (!m.hg) m.hg = std::make_unique<Hgemm>();
    if (from > 0) {
        if (T < from) return false;
    } else {
        std::vector<int64_t> rows((size_t) n);
        for (int i = 0; i < n; ++i) rows[(size_t) i] = ls[i]->rows;
        if (!m.hg->faster(f.type, rows.data(), n, f.cols, T)) return false;
    }
    if (!m.hg->tried()) {
        const Geometry& g = m.g;
        const int64_t widest = std::max<int64_t>({(int64_t) g.n_embd * 2, (int64_t) g.n_ff, (int64_t) g.value_width(),
                                                  (int64_t) g.n_head * g.head_dim});
        int64_t w_elems = 0;
        for (const Layer& L : m.w.layers)
            for (const Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down})
                if (l->type == kTypeNvfp4 || l->type == kTypeQ8_0) w_elems = std::max<int64_t>(w_elems, l->rows * l->cols);
        m.hg->ready((size_t) kChunk * (size_t) widest, (size_t) std::max<int64_t>(w_elems, widest * 256));
    }
    return m.hg->usable();
}
static inline bool fp16_products(Model& m, std::initializer_list<const Linear*> ls, int T) {
    return fp16_products(m, ls.begin(), (int) ls.size(), T);
}

// y [T][rows] = W . x from chunk_act's activations: on MMQ, or for F8 and NVFP4 planes on the FP8 / FP4 tensor cores with
// the tensor scale applied
static inline void gemm(Model& m, const Linear& l, float* y, int T, cudaStream_t s) {
    const void* xq = m.cs.xq;
    if (l.type == kTypeF8) {
        prefill::fp8::gemm((const uint8_t*) l.w, l.rows, l.cols, l.scale, xq, T, y, l.rows, prefill::fp8::Epilogue::Store, s);
        return;
    }
    if (l.type == kTypeNvfp4Planes) {
        prefill::fp4_dense::product(l.w, l.scale, l.rows, l.cols, m.cs.a4, m.cs.gs, T, y, l.rows, false, s);
        return;
    }
    if (m.f16_act && (l.type == kTypeNvfp4 || l.type == kTypeQ8_0)) {   // the activations chunk_act left in the FP16 image
        const Hgemm::Product p{l.w, l.rows, y};
        m.hg->products(&p, 1, l.cols, T, s, l.type);
        return;
    }
    prefill::mmq::Product p;
    p.w = l.w;
    p.type = l.type;
    p.w_rows = l.rows;
    p.w_cols = l.cols;
    p.expert_bytes = prefill::mmq::matrix_bytes(l.type, l.rows, l.cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = m.cs.bounds;
    p.ids = m.cs.iota;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = l.rows;
    m.mmq_chunk->run(p, s);
}

// (Lapilli) a prompt chunk product whose scale no later step applies (qkv, z, q, k, v): an NVFP4 matrix's on MMQ, here
// (F8, NVFP4 planes and Q8_0 have none to apply: post_scale)
static inline void gemm_scaled(Model& m, const Linear& l, float* y, int T, cudaStream_t s) {
    const float* sc = post_scale(l);
    if (sc != nullptr && m.f16_act && (l.type == kTypeNvfp4 || l.type == kTypeQ8_0)) {   // the product's own scale
        const Hgemm::Product p{l.w, l.rows, y, sc};
        m.hg->products(&p, 1, l.cols, T, s, l.type);
        return;
    }
    gemm(m, l, y, T, s);
    if (sc) kernels::scale_values(y, sc, (int64_t) T * l.rows, s);
}
// the GDN gates of a prompt chunk: gdn_gating_proj's cluster of blocks where the card has them, else (Lapilli, V100) the two
// launches it fuses, bf16_rows_dot into cs.ab then gdn_gates: the same expressions, the product's sums in another order
static inline void gating(Model& m, const float* x, const Layer& L, int T, cudaStream_t s) {
    const int64_t HV = m.g.gdn_v_heads, H = m.g.n_embd;
    if (kernels::dec_gdn_clusters()) {
        kernels::gdn_gating_proj(x, L.w_ab, L.dt, L.ssm_a, m.cs.gate, m.cs.beta, T, HV, H, s);
        return;
    }
    kernels::bf16_rows_dot(x, L.w_ab, m.cs.ab, T, 2 * HV, H, s);
    // (Lapilli, V100) the layer's own value-head count: gdn_gates defaults to 48 (the 27B's). With 32 (Qwen3.6-35B-A3B) that
    // default read ab at the wrong stride and dt and ssm_a past their ends, and wrote gate and beta 48 wide over the buffers
    // after them: wrong gates, and after a long prompt a recurrent state that was no longer finite
    kernels::gdn_gates(m.cs.ab, L.dt, L.ssm_a, m.cs.gate, m.cs.beta, T, s, (int) HV);
}

// a prompt chunk's FP32 rows x readied for the products of `ls` (one type, one width): E4M3 (a scale per row), FP16 rows or
// MMQ's blocks in cs.xq (fp16_products); for NVFP4 planes W4A4, E2M1 with a UE4M3 scale per 16 values against a per-row FP32
// scale, in cs.a4 and cs.gs
static inline void chunk_act(Model& m, const float* x, const Linear* const* ls, int n, int T, cudaStream_t s) {
    ChunkScratch& b = m.cs;
    const int type = ls[0]->type;
    const int64_t cols = ls[0]->cols;
    m.f16_act = false;
    if (type == kTypeF8) {
        prefill::fp8::quantize(x, T, cols, cols, b.xq, s);
    } else if (type == kTypeNvfp4Planes) {
        prefill::fp4_dense::quantize(x, T, cols, cols, b.a4, b.gs, s);
    } else if (fp16_products(m, ls, n, T)) {
        m.hg->act(x, T, cols, s);
        m.f16_act = true;
    } else {
        prefill::mmq::quantize(x, nullptr, b.xq, type, cols, cols, T, s);
    }
}
static inline void chunk_act(Model& m, const float* x, std::initializer_list<const Linear*> ls, int T, cudaStream_t s) {
    chunk_act(m, x, ls.begin(), (int) ls.size(), T, s);
}

struct Read {
    const Linear* l;
    float* y;
    bool skip = false;   // (Lapilli) true: the matrix has its say in its run's route (chunk_act) but is not multiplied
};
// the products y[i] = W_i . x of k matrices of one type from chunk_act's activations, on the FP16 route in as few launches as
// may be; `scaled`: by the matrices' scales (gemm_scaled)
static inline void gemms(Model& m, const Read* r, int k, int T, cudaStream_t s, bool scaled) {
    constexpr int kMost = 4;
    const Linear& f = *r[0].l;
    if (m.f16_act && (f.type == kTypeNvfp4 || f.type == kTypeQ8_0) && k <= kMost) {
        Hgemm::Product p[kMost];
        int n = 0;
        for (int i = 0; i < k; ++i)
            if (!r[i].skip) p[n++] = {r[i].l->w, r[i].l->rows, r[i].y, scaled ? post_scale(*r[i].l) : nullptr};
        m.hg->products(p, n, f.cols, T, s, f.type);
        return;
    }
    for (int i = 0; i < k; ++i) {
        if (r[i].skip) continue;
        if (scaled) gemm_scaled(m, *r[i].l, r[i].y, T, s);
        else gemm(m, *r[i].l, r[i].y, T, s);
    }
}
// the products of matrices that read the same rows x, in order, the activations readied for each run of one type (`readied`:
// for the first run they are)
static inline void products(Model& m, const float* x, std::initializer_list<Read> rs, int T, cudaStream_t s, bool scaled, bool readied = false) {
    const Read* r = rs.begin();
    const int n = (int) rs.size();
    for (int i = 0, k = 0; i < n; i += k) {
        const Linear* run[4];
        for (k = 0; i + k < n && k < 4 && r[i + k].l->type == r[i].l->type; ++k) run[k] = r[i + k].l;
        if (i != 0 || !readied) chunk_act(m, x, run, k, T, s);
        gemms(m, r + i, k, T, s, scaled);
    }
}
static inline bool one_type(std::initializer_list<const Linear*> ls) {
    for (const Linear* l : ls)
        if (l->type != (*ls.begin())->type) return false;
    return true;
}
// (Lapilli, V100) the normed residual rows readied for the products of `ls` in one kernel where they take the FP16 route (the
// same bits as the norm then chunk_act), the rows kept in `keep` too (may be null); false: nothing done
static inline bool norm_readied(Model& m, const float* norm, float* keep, std::initializer_list<const Linear*> ls, int T, cudaStream_t s) {
    if (!one_type(ls) || !fp16_products(m, ls, T)) return false;
    m.hg->norm_act(residual(m.cs), norm, m.g.eps, T, m.g.n_embd, keep, s);
    m.f16_act = true;
    return true;
}

// rope positions [T][3] of cells pos.. for text rows
static inline void text_positions(std::vector<int32_t>& p3, int T, int64_t pos, int64_t delta) {
    p3.resize((size_t) T * 3);
    for (int t = 0; t < T; ++t) p3[(size_t) t * 3] = p3[(size_t) t * 3 + 1] = p3[(size_t) t * 3 + 2] = (int32_t) (pos + t + delta);
}

// ---- decode window layers: the residual rows are m.ws.x

// the gated attention output's product: gate, ready and add into the residual rows (on the window gemm the attention
// merge left the gated bf16 rows in m.ws.xq)
static inline void win_attn_out(Model& m, const Layer& L, int T, cudaStream_t s, bool k8v5 = false) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const void* yq;
    if (on_wg(L.o.type) && !k8v5) {   // K8V5's merge cannot gate (the rows are rotated): the gate runs below
        yq = b.xq;
    } else {
        kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s);
        yq = wact(m, b.ag, L.o.type, (int64_t) g.n_head * g.head_dim, T, s);
    }
    prod_add(m, L.o, yq, b.x, T, s);
}

// a GDN layer's recurrence arguments but its rows and state (the window's: the qkv rows, b.xn, b.z in, b.y out)
static inline kernels::DecRecArgs gdn_args(Model& m, const Layer& L) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    kernels::DecRecArgs a;
    a.conv_w = L.conv;
    a.x = b.xn;
    a.w_alpha = L.w_ab;
    a.w_beta = L.w_ab + (size_t) g.gdn_v_heads * H;
    a.dt = L.dt;
    a.ssm_a = L.ssm_a;
    a.z = b.z;
    a.gamma = L.gamma;
    a.yq = b.x8;   // its q8_1 rows go unread
    a.y = b.y;
    a.C = g.conv_channels();
    a.n_embd = H;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.eps = g.eps;
    a.early_trigger = true;   // the out projection stages its weights while the recurrence runs
    a.gate_act = g.gdn_gate;
    return a;
}

// the next window waits for every GDN commit since the last one (they read the window scratch's GDN rows it writes)
static inline void rec_wait(Model& m, cudaStream_t s) {
    for (size_t i = 0; i < m.commit_n; ++i) cudaStreamWaitEvent(s, m.commit_ev[i], 0);
    m.commit_n = 0;
}

// the drafter's fp16 cache: its cells' stride (a pooled session's range)
static inline kernels::KvInt8 mtp_cells(const SessionState& st) {
    kernels::KvInt8 q;
    q.cs = st.pooled.stride();
    return q;
}

static inline void win_attn(Model& m, const Layer& L, uint16_t* kc, uint16_t* vc, int T, int64_t pos, cudaStream_t s,
              kernels::KvInt8 q8 = {}, kernels::KvFar far_kv = {}, const uint32_t* tree_mask = nullptr) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, T, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, T, s);
    kernels::attn_qk_prepare(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, b.pos, T, g.n_head, g.n_kv, b.qo, kc, vc,
                             pos, s, 256, true, 0, b.pos0, q8, far_kv);
    // K8V5 stores V rotated: the merge cannot gate, so the output is rotated back here and the gate runs in the epilogue.
    // The MTP drafter's own cache is fp16 and takes no part in this.
    const bool k5 = q8.k8v5;
    const bool gated = on_wg(L.o.type) && !k5;
    kernels::gqa_decode_attn(b.qo, kc, vc, g.n_head, g.n_kv, pos, T, b.attn, m.o.max_context, gated ? nullptr : b.ao, s, b.pos0, q8,
                             gated ? b.qfull : nullptr, gated ? (uint16_t*) b.xq : nullptr, far_kv, tree_mask);
    if (k5) kernels::kv8_rotate_rows(b.ao, (int64_t) T * g.n_head, s);
    win_attn_out(m, L, T, s, k5);
}

// win_attn's cells alone: the K and V of the rows, without their attention (the MTP drafter's history, whose output nothing
// reads).  The same K and V, at the cells' stride (`q8`: mtp_cells, a pooled session's range).
static inline void win_cells(Model& m, const Layer& L, uint16_t* kc, uint16_t* vc, int T, int64_t pos, cudaStream_t s, kernels::KvInt8 q8 = {}) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const bool all_wg = on_wg(L.k.type) && L.v.type == L.k.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.k.type, g.n_embd, T, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.k.type, {{&L.k, b.k}, {&L.v, b.v}}, T, s);
    kernels::attn_qk_prepare(nullptr, b.k, b.v, nullptr, L.k_norm, g.eps, g.rope, b.pos, T, 0, g.n_kv, nullptr, kc, vc, pos, s, 256,
                             true, 0, b.pos0, q8);
}

// (Lapilli, V100) BASALT_GDN_GATES (read once; default 1): a wide window's GDN gates once per (row, head), beside the projections
// (dec_gdn_gates: the same bits); 0 = in the recurrence, four times each.  From 8 rows and on a wide model: measured in the engine
// (two drafted-window A/Bs of the shared bench's prompts), the 27B's 16-row JSON windows gained 2.9 %, its windows of 2 to
// 4 rows lost 1 to 2 % (the fork, the join and the kernel beside cost more than the 6 to 12 us they save), and the A3B
// (2,048 columns) lost 1 to 2 % at every width.
constexpr int kGateRows = 8, kGateEmbd = 4096;
static inline bool gates_apart_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_GDN_GATES");
        return !(e && *e == '0');
    }();
    return on;
}

static inline void win_gdn(Model& m, SessionState& st, const Layer& L, int gi, int T, cudaStream_t s, const int32_t* tree_parent = nullptr) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels();
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv.type, H, T, g.eps, s);
    float* qkv = b.rec_qkv + (size_t) gi * m.rows * C;   // a lone window's rows from row 0 (rec_row)
    kernels::DecRecArgs a = gdn_args(m, L);
    // (Lapilli, V100) without block clusters each of a head's four blocks would compute its gates: they run once, beside the
    // projections (they read b.xn only), as a batch window's do
    const bool gates_apart = T >= kGateRows && H >= kGateEmbd && !kernels::dec_gdn_clusters() && gates_apart_on();
    if (gates_apart) {
        cudaEventRecord(m.gate_fork, s);
        cudaStreamWaitEvent(m.gate_side, m.gate_fork, 0);
        {
            kernels::PdlScope p(true, true);
            kernels::dec_gdn_gates(a, T, b.gab, m.gate_side);
        }
        cudaEventRecord(m.gate_join, m.gate_side);
    }
    prod_group(m, b.xn, xq, L.qkv.type, {{&L.qkv, qkv}, {&L.z, b.z}}, T, s);
    if (gates_apart) cudaStreamWaitEvent(s, m.gate_join, 0);
    a.state = st.gdn + (size_t) gi * st.gdn_floats;
    a.qkv = qkv;
    a.h = b.rec_h + (size_t) gi * m.rows * C;
    a.gate = b.rec_gate + (size_t) gi * m.rows * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) gi * m.rows * g.gdn_v_heads;
    a.tree_parent = tree_parent;
    if (on_wg(L.out.type)) a.y16 = (uint16_t*) b.xq;   // the out product's rows
    if (T == 1 && st.gdn_alt) a.state_out = st.gdn_alt + (size_t) gi * st.gdn_floats;   // the state after the row
    // (Lapilli, V100) no block clusters: dec_gdn_rec's two launches write the raw output to a.o (the y rows, as the hybrid
    // model's record_gdn does), and the session keeps no second state buffer (session.cpp: the split kernel writes no state_out)
    if (!kernels::dec_gdn_clusters()) a.o = b.y;
    // ... and the closing norm leaves the out product's activations themselves, on dense_mmvq's route
    const bool dense_out = !kernels::dec_gdn_clusters() && g.value_width() % kernels::kDenseChunk == 0 &&
                           route(L.out.type, g.value_width(), T) == Route::Dense;
    if (dense_out) a.dense_q8 = (uint8_t*) b.x8;
    if (gates_apart) kernels::dec_gdn_rec_split_gates(a, T, b.gab, s);
    else kernels::dec_gdn_rec(a, T, s);
    prod_add(m, L.out, on_wg(L.out.type) ? b.xq : dense_out ? b.x8 : wact(m, b.y, L.out.type, g.value_width(), T, s), b.x, T, s);
}

// (Lapilli, V100) BASALT_MOE_UNITS (read once; default 1): a window's routed experts read once for the rows that share them
// (moe::quantize_units: the same values, bitwise); 0 = once per (row, expert) pair.  Two rows share too little to pay for it
// (moe_ffn_parity: 2 rows of distinct experts 57 us against 52; 3 rows 62 against 63; 8 rows 113 to 160 against 160 to 180).
constexpr int kMoeUnitRows = 3;
static inline bool moe_units_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MOE_UNITS");
        return !(e && *e == '0');
    }();
    return on;
}

// (Lapilli) moe_unit_rows (internal.hpp) is defined once, in forward.cpp

// (Lapilli, V100) moe_apply on a card without FP4 tensor cores: Lapilli v0.11's products (upstream's tensor-core ones, the
// FP4 block-scaled and the W4A16 tile kernels, have no body below sm_100 and sm_90).  A decode window's rows (on m.wmoe)
// always take the router's FP32 sums and the INT8 products, by units of an expert's pairs (from kMoeUnitRows rows) or per
// pair, the same bits whatever the window's count; a prompt chunk's (on m.moe) as in v0.11, by its count: up to
// moe_unit_rows() the same INT8 products, past them the pairs by expert through the FP16 tensor cores (moe_hgemm) or MMQ.
static inline void moe_apply_v100(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T, bool chunk,
                    cudaStream_t s, cudaEvent_t shared_ready) {
    namespace mmq = prefill::mmq;
    const Geometry& g = m.g;
    MoeScratch& ms = chunk ? m.moe : m.wmoe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const kernels::moe::Experts ex{L.experts, kernels::moe::blob_bytes(H, F), E, H, F};
    for (int t0 = 0; t0 < T; t0 += kMoeTile) {
        const int n = std::min(kMoeTile, T - t0);
        const float* x = xn + (size_t) t0 * H;
        const bool units = n >= kMoeUnitRows && n <= moe_unit_rows() && ms.units != nullptr && n * K <= kernels::moe::unit_pairs(E) && moe_units_on();
        const bool grouped = chunk && n >= kMoeGrouped && !units;   // a window's rows never: their bits at any count
        if (grouped) kernels::bf16_rows_dot(x, L.router, ms.logits, n, ld, H, s);   // a chunk: the tensor-core projection
        else kernels::moe::router(x, L.router, n, H, ld, ms.logits, ld, s);
        kernels::moe::top_k(ms.logits, ld, n, E, K, ms.idx, ms.wgt, s);
        if (grouped && ms.grouped_mmq && kernels::moe_hgemm::enabled() && n >= kernels::moe_hgemm::min_rows()) {
            // (Lapilli, V100) the pairs by expert through two products on the FP16 tensor cores (kernels/moe_hgemm.hpp: the
            // NVFP4 weights decoded exactly to FP16 in shared memory, the rows rounded to FP16 once, FP32 sums along the
            // whole row; a row's bits whatever its expert's row count).  The chunk's rows are rounded to FP16 once, the pairs of
            // a token read its row (a_rows); the down product leaves its rows as FP16, half the traffic of the sum's reads.  The
            // FP16 rows live in buffers the MMQ products use: the chunk's in y, the SwiGLU's in h, then the down product's in y.
            namespace hg = kernels::moe_hgemm;
            const int pairs = n * K;
            kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
            const int tiles = hg::max_tiles(pairs, E);
            hg::plan(ms.bounds, E, ms.tiles, tiles, s);
            uint16_t* a16 = reinterpret_cast<uint16_t*>(ms.y);
            hg::gather_f16(x, H, nullptr, n, H, a16, s);
            hg::Product p;
            p.a16 = a16;
            p.lda = H;
            p.a_rows = ms.tok;
            p.base = L.experts;
            p.expert_bytes = ex.blob;
            p.w_rows = 2 * F;
            p.w_cols = H;
            p.tiles = ms.tiles;
            p.max_tiles = tiles;
            p.y = ms.gu;
            p.ldy = 2 * F;
            hg::run(p, s);
            uint16_t* h16 = reinterpret_cast<uint16_t*>(ms.h);
            hg::swiglu_f16(ms.gu, pairs, F, ms.exp, L.experts, ex.blob, kernels::moe::tail_offset(H, F), h16, s);
            hg::Product d = p;
            d.a16 = h16;
            d.lda = F;
            d.a_rows = nullptr;
            d.w_off = 2 * (size_t) F * ((size_t) H / 64 * 36);
            d.w_rows = H;
            d.w_cols = F;
            d.ids = ms.dst;
            d.y = nullptr;
            d.y16 = reinterpret_cast<uint16_t*>(ms.y);
            d.ldy = H;
            d.tail_off = kernels::moe::tail_offset(H, F);
            d.tail_m = 2;   // s_down, on the output (the SwiGLU rows carry s_gate and s_up only)
            hg::run(d, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine_f16(resid + (size_t) t0 * H, d.y16, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        } else if (grouped && ms.grouped_mmq) {
            // (Lapilli, V100) a chunk without FP4 tensor cores: the pairs by expert through two MMQ products, as Basalt ran
            // them before bafb83b9 (its FP4 kernels stop at once on this card)
            const int pairs = n * K;
            kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
            mmq::quantize(x, ms.tok, ms.mx, kTypeNvfp4Blocks, H, H, pairs, s);
            mmq::Product p;
            p.w = L.experts;
            p.type = kTypeNvfp4Blocks;
            p.w_rows = 2 * F;
            p.w_cols = H;
            p.expert_bytes = ex.blob;
            p.n = E;
            p.xq = ms.mx;
            p.bounds = ms.bounds;
            p.ids = ms.ident;
            p.total_rows = pairs;
            p.max_rows = n;
            p.opt_rows = (pairs + E - 1) / E;
            p.dst = ms.gu;
            p.ld_dst = 2 * F;
            m.mmq_chunk->run(p, s);
            // each NVFP4 blob ends in its {s_gate, s_up, s_down, 0}: the SwiGLU applies them (s_down too, so the down
            // product's rows carry it)
            mmq::SwigluForm form;
            form.row_expert = ms.exp;
            form.tail_stride = ex.blob;
            mmq::swiglu(ms.gu, ms.h, pairs, F, false, s, (const float*) (L.experts + kernels::moe::tail_offset(H, F)), nullptr, 0, form);
            mmq::quantize(ms.h, nullptr, ms.mx, kTypeNvfp4Blocks, F, F, pairs, s);
            mmq::Product d = p;
            d.w = L.experts + 2 * (size_t) F * ((size_t) H / 64 * 36);
            d.w_rows = H;
            d.w_cols = F;
            d.ids = ms.dst;
            d.dst = ms.y;
            d.ld_dst = H;
            m.mmq_chunk->run(d, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        } else {
            if (units) {
                kernels::moe::quantize_units(x, n, H, ms.xq, ms.xs, ms.idx, K, E, ms.units, s);
                kernels::moe::gate_up_units(ex, ms.xq, ms.xs, ms.units, n, K, ms.h, s);
                kernels::moe::down_units(ex, ms.h, ms.units, n, K, ms.y, s);
            } else {
                kernels::moe::quantize(x, n, H, ms.xq, ms.xs, s);
                kernels::moe::gate_up(ex, ms.xq, ms.xs, ms.idx, n, K, ms.h, s);
                kernels::moe::down(ex, ms.h, ms.idx, n, K, ms.y, s);
            }
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        }
    }
}


// The routed-expert FFN's second half for T rows whose normed FP32 rows are xn and whose shared expert's output is `shared`
// [T][hidden]: the router picks the experts, which run in tiles of kMoeTile rows, and their sum and the gated shared expert
// join the BF16 residual.  `chunk`: the rows are a prompt chunk's (grouped FP4 products on m.moe), else a decode window's
// (W4A16 tensor-core products on m.wmoe, a pair's bits the same at any count), whatever their count.
// `shared_ready`: the event the shared expert's output is complete at (made on another stream).
static inline void moe_apply(Model& m, const Layer& L, uint16_t* resid, const float* xn, const float* shared, int T, bool chunk, cudaStream_t s,
               cudaEvent_t shared_ready = nullptr) {
    if (!fp4_hardware()) {   // (Lapilli, V100) v0.11's products
        moe_apply_v100(m, L, resid, xn, shared, T, chunk, s, shared_ready);
        return;
    }
    namespace mmq = prefill::mmq;
    const Geometry& g = m.g;
    MoeScratch& ms = chunk ? m.moe : m.wmoe;
    const int H = g.n_embd, E = g.moe_experts, K = g.moe_used, F = g.moe_ff, ld = E + 1;
    const kernels::moe::Experts ex{L.experts, kernels::moe::blob_bytes(H, F), E, H, F};
    for (int t0 = 0; t0 < T; t0 += kMoeTile) {
        const int n = std::min(kMoeTile, T - t0);
        const float* x = xn + (size_t) t0 * H;
        if (chunk) kernels::bf16_rows_dot(x, L.router, ms.logits, n, ld, H, s);   // a chunk: the tensor-core projection
        else kernels::moe::router(x, L.router, n, H, ld, ms.logits, ld, s);
        kernels::moe::top_k(ms.logits, ld, n, E, K, ms.idx, ms.wgt, s);
        if (chunk) {   // a chunk: the pairs by expert through two FP4 block-scaled products
            namespace fp4 = prefill::fp4;
            const int pairs = n * K;
            kernels::moe::group(ms.idx, n, K, E, ms.bounds, ms.tok, ms.dst, ms.exp, s);
            fp4::plan_blocks(ms.bounds, E, ms.tile_off, ms.blk_off, s);
            fp4::quantize_tokens(x, n, H, H, ms.a4x, ms.gsx, s, true);
            fp4::Product p;
            p.base = L.experts;
            p.stride = ex.blob;
            p.blk_off = ms.blk_off;
            p.blocks = fp4::max_blocks(pairs, E);
            p.n = E;
            p.w_rows = 2 * F;
            p.w_cols = H;
            p.a4 = ms.a4x;
            p.gs = ms.gsx;
            p.bounds = ms.bounds;
            p.ids = ms.tok;
            p.tokens = n;
            p.swiglu = true;   // each NVFP4 blob ends in its {s_gate, s_up, s_down, 0}: the SwiGLU applies them
            p.tail_off = kernels::moe::tail_offset(H, F);
            uint16_t* h16 = reinterpret_cast<uint16_t*>(ms.gu);
            p.dst_f16 = h16;
            p.ld_dst = F;
            p.two = true;
            fp4::run(p, s);
            fp4::quantize_f16(h16, ms.bounds, ms.tile_off, E, ms.a4h, ms.gsh, F, F, pairs, s);
            fp4::Product d = p;
            d.swiglu = false;
            d.ids = nullptr;
            d.w_off = 2 * (size_t) F * ((size_t) H / 64 * 36);
            d.w_rows = H;
            d.w_cols = F;
            d.a4 = ms.a4h;
            d.gs = ms.gsh;
            d.tile_off = ms.tile_off;
            d.dst_f16 = reinterpret_cast<uint16_t*>(ms.y);   // the pairs' rows as FP16, half the traffic of the combine's reads
            d.dst = nullptr;
            d.dst_ids = ms.dst;
            d.ld_dst = H;
            fp4::run(d, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine_f16(resid + (size_t) t0 * H, d.dst_f16, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        } else {
            kernels::moe_plan(ms.idx, n, K, E, L.expert_blobs, ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, s);
            const kernels::moe::TilePlan tp{ms.ptr, ms.start, ms.n_groups, ms.dst, ms.tok, n * K};
            kernels::moe::gate_up_tile(ex, tp, x, n, ms.xh, ms.h16, s);
            kernels::moe::down_tile(ex, tp, ms.h16, ms.y, s);
            if (shared_ready) cudaStreamWaitEvent(s, shared_ready, 0);
            kernels::moe::combine(resid + (size_t) t0 * H, ms.y, ms.wgt, ms.logits + E, ld, shared + (size_t) t0 * H, n, K, H, s);
        }
    }
}

static inline void win_ffn(Model& m, const Layer& L, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    if (g.moe_experts > 0) {   // the shared expert's product into tmp beside the router and the routed experts, then the gated sum
        const void* xq = wnorm(m, b.x, L.ffn_norm, b.xn, L.gate.type, H, T, g.eps, s);
        cudaEventRecord(m.ffn_fork, s);
        cudaStreamWaitEvent(m.ffn_side, m.ffn_fork, 0);
        {
            kernels::PdlScope p(kernels::pdl_state().on, true);   // its first kernel follows the wait
            if (L.up.type == L.gate.type && L.down.type == L.gate.type && route(L.gate.type, H, T) == Route::Dense &&
                route(L.down.type, g.n_ff, T) == Route::Dense) {   // (Lapilli, V100) SwiGLU and down's quantizer in one kernel
                const kernels::DenseSeg sg[2] = {{L.gate.w, (int) L.gate.rows, nullptr, b.g}, {L.up.w, (int) L.up.rows, nullptr, b.u}};
                kernels::dense_mmvq_segs(L.gate.type, sg, 2, xq, H, T, m.ffn_side);
                kernels::dense_swiglu_quantize(b.g, b.u, L.gate.scale, L.up.scale, T, L.gate.rows, b.x8, m.ffn_side);
                prod(m, L.down, b.x8, b.tmp, T, m.ffn_side);
            } else {
                prod_swiglu(m, L.gate, L.up, b.xn, xq, b.h, T, m.ffn_side);
                prod(m, L.down, wact(m, b.h, L.down.type, g.n_ff, T, m.ffn_side), b.tmp, T, m.ffn_side);
            }
        }
        cudaEventRecord(m.ffn_join, m.ffn_side);
        moe_apply(m, L, b.x, b.xn, b.tmp, T, false, s, m.ffn_join);
        return;
    }
    const bool all_wg = on_wg(L.gate.type) && L.up.type == L.gate.type;
    const void* xq = wnorm(m, b.x, L.ffn_norm, all_wg ? nullptr : b.xn, L.gate.type, H, T, g.eps, s);
    if (on_wg(L.down.type)) {   // h straight into the down product's bf16 rows
        prod_swiglu(m, L.gate, L.up, all_wg ? nullptr : b.xn, xq, nullptr, T, s, b.hq);
        prod_add(m, L.down, b.hq, b.x, T, s);
        return;
    }
    // (Lapilli, V100) on dense_mmvq's route: gate and up in one launch, SwiGLU and down's quantizer in one kernel (h is not
    // written: only down's activations read it), down's add in its store
    if (L.up.type == L.gate.type && L.down.type == L.gate.type && route(L.gate.type, H, T) == Route::Dense &&
        route(L.down.type, g.n_ff, T) == Route::Dense) {
        const kernels::DenseSeg sg[2] = {{L.gate.w, (int) L.gate.rows, nullptr, b.g}, {L.up.w, (int) L.up.rows, nullptr, b.u}};
        kernels::dense_mmvq_segs(L.gate.type, sg, 2, xq, H, T, s);
        kernels::dense_swiglu_quantize(b.g, b.u, L.gate.scale, L.up.scale, T, L.gate.rows, b.x8, s);
        prod_add(m, L.down, b.x8, b.x, T, s);
        return;
    }
    prod_swiglu(m, L.gate, L.up, all_wg ? nullptr : b.xn, xq, b.h, T, s);
    prod_add(m, L.down, wact(m, b.h, L.down.type, g.n_ff, T, s), b.x, T, s);
}

// ---- prompt chunk layers: the residual rows are m.cs.x

static inline bool all_of(int type, std::initializer_list<const Linear*> ls) {
    for (const Linear* l : ls)
        if (l->type != type) return false;
    return true;
}
static inline bool all_f8(std::initializer_list<const Linear*> ls) { return all_of(kTypeF8, ls); }
static inline bool all_nvfp4(std::initializer_list<const Linear*> ls) { return all_of(kTypeNvfp4Planes, ls); }
static inline prefill::fp8::Segment f8_seg(const Linear& l, void* dst) { return {(const uint8_t*) l.w, l.rows, l.scale, dst, l.rows}; }

static inline uint16_t* bf(float* p) { return reinterpret_cast<uint16_t*>(p); }

// x += W . a for an F8 output projection whose input rows its producer already rounded into b.xq
static inline void chunk_residual_f8(Model& m, const Linear& l, int T, cudaStream_t s) {
    prefill::fp8::gemm((const uint8_t*) l.w, l.rows, l.cols, l.scale, m.cs.xq, T, residual(m.cs), l.rows,
                       prefill::fp8::Epilogue::AddBf16, s);
}
// x += W . a for a chunk's output projection on other matrix types (FP32 a): F8 and NVFP4 planes add into the BF16
// residual in their epilogue (in fp32, rounded once), others through tmp
static inline void chunk_residual(Model& m, const Linear& l, const float* a, int64_t cols, int T, cudaStream_t s) {
    ChunkScratch& b = m.cs;
    chunk_act(m, a, {&l}, T, s);
    if (l.type == kTypeF8) {
        chunk_residual_f8(m, l, T, s);
        return;
    }
    if (l.type == kTypeNvfp4Planes) {
        prefill::fp4_dense::product_add_bf16(l.w, l.scale, l.rows, cols, b.a4, b.gs, T, residual(b), l.rows, s);
        return;
    }
    gemm(m, l, b.tmp, T, s);
    kernels::add_scaled(residual(b), b.tmp, post_scale(l), (int64_t) T * l.rows, s);
}
// x += W . a for an NVFP4 planes output projection of BF16 rows a whose producer gave each row's largest |value| (rowmax)
static inline void chunk_residual_fp4(Model& m, const Linear& l, const uint16_t* a, const float* rowmax, int64_t cols, int T, cudaStream_t s) {
    ChunkScratch& b = m.cs;
    prefill::fp4_dense::quantize_amax(a, rowmax, T, cols, cols, b.a4, b.gs, s);
    prefill::fp4_dense::product_add_bf16(l.w, l.scale, l.rows, cols, b.a4, b.gs, T, residual(b), l.rows, s);
}

// K/V streaming, a prompt chunk: an attention layer reads its far cells from the model's VRAM stage instead of host
// memory, one bus copy per layer and chunk rather than one per query tile.  The cells earlier chunks wrote go there on
// the stage stream while the layers before it run (stage_prefetch, once the previous attention layer is done with the
// stage); the chunk's own far cells follow its cache write (stage_far).

// rows [r0, r1) of a far region, host to stage, on s
static inline void stage_rows(Model& m, const kernels::KvFar& far_kv, int64_t r0, int64_t r1, cudaStream_t s) {
    if (r1 <= r0) return;
    const kernels::KvFar& st = m.stage;
    const size_t row = (size_t) m.g.n_kv * m.g.head_dim, o = (size_t) r0 * row, n = (size_t) (r1 - r0) * row;
    if (far_kv.q8.k) {
        cudaMemcpyAsync(st.q8.k + o, far_kv.q8.k + o, n, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.q8.v + o, far_kv.q8.v + o, n, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.q8.ks + o / 64, far_kv.q8.ks + o / 64, n / 64 * 2, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.q8.vs + o / 64, far_kv.q8.vs + o / 64, n / 64 * 2, cudaMemcpyHostToDevice, s);
    } else {
        cudaMemcpyAsync(st.k + o, far_kv.k + o, n * 2, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(st.v + o, far_kv.v + o, n * 2, cudaMemcpyHostToDevice, s);
    }
}

// the far cells below `pos` (earlier chunks') to the stage on the stage stream, after what s has queued
static inline void stage_prefetch(Model& m, const kernels::KvFar& far_kv, int64_t pos, cudaStream_t s) {
    if (pos <= far_kv.at) return;
    cudaEventRecord(m.stage_free, s);
    cudaStreamWaitEvent(m.stage_side, m.stage_free, 0);
    stage_rows(m, far_kv, 0, pos - far_kv.at, m.stage_side);
    cudaEventRecord(m.stage_ready, m.stage_side);
}

// the cells a chunk at pos.. of T rows reads: `far` itself when they are all on the card, else the stage, completed with
// the chunk's own far cells (after its cache write) once the prefetch is in
static inline kernels::KvFar stage_far(Model& m, const kernels::KvFar& far_kv, int64_t pos, int T, cudaStream_t s) {
    if (pos + T <= far_kv.at) return far_kv;
    if (pos > far_kv.at) cudaStreamWaitEvent(s, m.stage_ready, 0);
    stage_rows(m, far_kv, std::max<int64_t>(0, pos - far_kv.at), pos + T - far_kv.at, s);
    return m.stage;
}

// An NVFP4 cache's prompt chunk reads through the int8 kernel: the layer's cells so far rounded to int8 in the model's
// copy (an int8 cache or an fp16 one as it is).
static inline kernels::KvInt8 prompt_cells(Model& m, const kernels::KvInt8& q8, int64_t cells, cudaStream_t s) {
    if (!q8.fp4) return q8;
    kernels::kv4_to_int8(q8, m.kv8, cells, m.g.n_kv, s);
    return m.kv8;
}

// `cells_only`: nothing reads the layer's rows (a chunk's last layer), so only its K and V cells are made: the same k
// and v products and the same cache write, without the queries, the attention and the output projection.  `far`: a
// streamed cache's far cells (the chunk's rows are written there and read from the stage; stage_prefetch has run).
static inline void chunk_attn(Model& m, const Layer& L, uint16_t* kc, uint16_t* vc, int T, int64_t pos, cudaStream_t s,
                kernels::KvInt8 q8 = {}, bool cells_only = false, kernels::KvFar far_kv = {}) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd, AQ = g.n_head * g.head_dim;
    const bool f8 = all_f8({&L.q, &L.k, &L.v, &L.o}), nvfp4 = all_nvfp4({&L.q, &L.k, &L.v, &L.o});
    if (f8 || nvfp4) {
        // the norm in the quantizer, the q, k and v products BF16 out (F8: one product), the gate's rows straight to E4M3 for
        // an F8 o, else to BF16 rows with each row's amax, read once by o's FP4 quantizer
        const auto product = [&](const Linear& l, float* dst) {
            prefill::fp4_dense::product_bf16(l.w, l.scale, l.rows, H, b.a4, b.gs, T, bf(dst), l.rows, s);
        };
        if (f8) prefill::fp8::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.xq, nullptr, s);
        else prefill::fp4_dense::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.a4, b.gs, nullptr, s);
        if (cells_only) {
            if (f8) {
                const prefill::fp8::Segment seg[2] = {f8_seg(L.k, b.k), f8_seg(L.v, b.v)};
                prefill::fp8::gemm_segmented(seg, 2, H, b.xq, T, prefill::fp8::Epilogue::StoreBf16, s);
            } else {
                product(L.k, b.k);
                product(L.v, b.v);
            }
            kernels::attn_qk_prepare_bf16(nullptr, bf(b.k), bf(b.v), nullptr, L.k_norm, g.eps, g.rope, b.pos, T, 0, g.n_kv, nullptr,
                                          pos, s, q8, kc, vc, far_kv);
            return;
        }
        if (f8) {
            const prefill::fp8::Segment seg[3] = {f8_seg(L.q, b.qfull), f8_seg(L.k, b.k), f8_seg(L.v, b.v)};
            prefill::fp8::gemm_segmented(seg, 3, H, b.xq, T, prefill::fp8::Epilogue::StoreBf16, s);
        } else {
            product(L.q, b.qfull);
            product(L.k, b.k);
            product(L.v, b.v);
        }
        kernels::attn_qk_prepare_bf16(bf(b.qfull), bf(b.k), bf(b.v), L.q_norm, L.k_norm, g.eps, g.rope, b.pos, T, g.n_head, g.n_kv,
                                      bf(b.qo), pos, s, q8, kc, vc, far_kv);
        const kernels::KvFar read = stage_far(m, far_kv, pos, T, s);
        const size_t split = kernels::gqa_prompt_split_floats(m.chunk, g.n_head, kAttnSplits);
        uint8_t* e4 = (uint8_t*) b.xq;
        float* e4s = prefill::fp8::act_scales(b.xq, T, AQ);
        if (q8.k) {   // BF16 queries and output rows
            const kernels::KvInt8 r8 = prompt_cells(m, q8, pos + T, s);
            kernels::gqa_prompt_attn_bf16(bf(b.qo), g.n_head, g.n_kv, pos, T, bf(b.ao), s, r8, b.attn_split, split, read);
            if (q8.k8v5) kernels::kv8_rotate_rows(bf(b.ao), (int64_t) T * g.n_head, s);
            if (f8) kernels::attn_gate_e4m3(bf(b.ao), bf(b.qfull), T, g.n_head, e4, e4s, s);
            else kernels::attn_gate_bf16(bf(b.ao), bf(b.qfull), T, g.n_head, bf(b.ag), b.hmax, s);
        } else {      // an fp16 cache's prompt kernel reads FP32 queries (the gate's BF16 rows reuse their buffer)
            kernels::to_f32(bf(b.qo), b.ag, (int64_t) T * AQ, s);
            kernels::gqa_prompt_attn(b.ag, kc, vc, g.n_head, g.n_kv, pos, T, b.ao, s, q8, b.attn_split, split, read);
            if (q8.k8v5) kernels::kv8_rotate_rows(b.ao, (int64_t) T * g.n_head, s);
            if (f8) kernels::attn_gate_e4m3(b.ao, bf(b.qfull), T, g.n_head, e4, e4s, s);
            else kernels::attn_gate_bf16(b.ao, bf(b.qfull), T, g.n_head, bf(b.ag), b.hmax, s);
        }
        if (f8) chunk_residual_f8(m, L.o, T, s);
        else chunk_residual_fp4(m, L.o, bf(b.ag), b.hmax, AQ, T, s);
        return;
    }
    // (Lapilli) k and v take the full layer's route also when q is not made (cells_only): a run's route depends on the
    // matrices in it (Hgemm::faster), so q keeps its say without its product, and the cells are the same bits whether a
    // drafter reads the layer's rows or not
    const bool readied = norm_readied(m, L.attn_norm, nullptr, {&L.q, &L.k, &L.v}, T, s);
    if (!readied) kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
    if (cells_only) {
        products(m, b.xn, {{&L.q, nullptr, true}, {&L.k, b.k}, {&L.v, b.v}}, T, s, true, readied);
        kernels::attn_qk_prepare(nullptr, b.k, b.v, nullptr, L.k_norm, g.eps, g.rope, b.pos, T, 0, g.n_kv, nullptr, kc, vc, pos, s,
                                 256, true, 0, nullptr, q8, far_kv);
        return;
    }
    products(m, b.xn, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, T, s, true, readied);
    kernels::attn_qk_prepare(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, b.pos, T, g.n_head, g.n_kv, b.qo, kc, vc,
                             pos, s, 256, true, 0, nullptr, q8, far_kv);
    kernels::gqa_prompt_attn(b.qo, kc, vc, g.n_head, g.n_kv, pos, T, b.ao, s, prompt_cells(m, q8, pos + T, s), b.attn_split,
                             kernels::gqa_prompt_split_floats(m.chunk, g.n_head, kAttnSplits), stage_far(m, far_kv, pos, T, s));
    if (q8.k8v5) kernels::kv8_rotate_rows(b.ao, (int64_t) T * g.n_head, s);
    kernels::attn_gate(b.ao, b.qfull, b.ag, T, g.n_head, s);
    chunk_residual(m, L.o, b.ag, AQ, T, s);
}

static inline void chunk_gdn(Model& m, SessionState& st, const Layer& L, int gi, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd, VD = g.value_width(), HV = g.gdn_v_heads;
    float* state = st.gdn + (size_t) gi * st.gdn_floats;
    float* hist = state + (size_t) g.gdn_state * HV * g.gdn_state;
    const bool f8 = all_f8({&L.qkv, &L.z, &L.out}), nvfp4 = all_nvfp4({&L.qkv, &L.z, &L.out});
    if (f8 || nvfp4) {
        // the norm in the quantizer (the normed rows kept for a/b, BF16), the qkv and z products BF16 out (F8: one product),
        // the conv and the recurrence on BF16 rows, the closing norm straight to E4M3 for an F8 out, else to BF16 rows with
        // each row's amax, read once by out's FP4 quantizer
        if (f8) {
            prefill::fp8::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.xq, bf(b.xn), s);
            const prefill::fp8::Segment seg[2] = {f8_seg(L.qkv, b.qkv), f8_seg(L.z, b.z)};
            prefill::fp8::gemm_segmented(seg, 2, H, b.xq, T, prefill::fp8::Epilogue::StoreBf16, s);
        } else {
            prefill::fp4_dense::rms_norm_quantize(residual(b), L.attn_norm, g.eps, T, H, b.a4, b.gs, bf(b.xn), s);
            prefill::fp4_dense::product_bf16(L.qkv.w, L.qkv.scale, L.qkv.rows, H, b.a4, b.gs, T, bf(b.qkv), L.qkv.rows, s);
            prefill::fp4_dense::product_bf16(L.z.w, L.z.scale, L.z.rows, H, b.a4, b.gs, T, bf(b.z), L.z.rows, s);
        }
        kernels::gdn_gating_proj(bf(b.xn), L.w_ab, L.dt, L.ssm_a, b.gate, b.beta, T, HV, H, s);
        if (f8) {
            kernels::gdn_recurrence_bf16(state, hist, bf(b.qkv), L.conv, b.gate, b.beta, bf(b.z), L.gamma, g.eps, b.work, b.y, T, s, g.gdn_gate,
                                         (uint8_t*) b.xq, prefill::fp8::act_scales(b.xq, T, VD), nullptr, nullptr, HV);
            chunk_residual_f8(m, L.out, T, s);
            return;
        }
        kernels::gdn_recurrence_bf16(state, hist, bf(b.qkv), L.conv, b.gate, b.beta, bf(b.z), L.gamma, g.eps, b.work, b.y, T, s, g.gdn_gate,
                                     nullptr, nullptr, bf(b.yn), b.hmax, HV);
        chunk_residual_fp4(m, L.out, bf(b.yn), b.hmax, VD, T, s);
        return;
    }
    const bool readied = norm_readied(m, L.attn_norm, b.xn, {&L.qkv, &L.z}, T, s);   // the gates read the normed rows
    if (!readied) kernels::rms_norm_rows(residual(b), L.attn_norm, b.xn, T, H, g.eps, s);
    products(m, b.xn, {{&L.qkv, b.qkv}, {&L.z, b.z}}, T, s, true, readied);
    gating(m, b.xn, L, T, s);
    kernels::gdn_recurrence(state, hist, b.qkv, L.conv, b.gate, b.beta, b.z, L.gamma, g.eps, b.work, b.y, nullptr, T, s, g.gdn_gate, b.yn, nullptr, nullptr, HV);
    chunk_residual(m, L.out, b.yn, VD, T, s);
}


// (Lapilli, V100) the SwiGLU of the gate and up products (b.g, b.u) readied for down's in one kernel where it takes the FP16
// route (the same bits as the SwiGLU then chunk_act); false: nothing done
static inline bool swiglu_readied(Model& m, const Layer& L, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    if (g.n_ff % 4 != 0 || !fp16_products(m, {&L.down}, T)) return false;
    m.hg->swiglu_act(m.cs.g, m.cs.u, post_scale(L.gate), post_scale(L.up), T, g.n_ff, s);
    m.f16_act = true;
    return true;
}

static inline void chunk_ffn(Model& m, const Layer& L, int T, cudaStream_t s) {
    const Geometry& g = m.g;
    ChunkScratch& b = m.cs;
    const int H = g.n_embd;
    if (g.moe_experts > 0) {   // the shared expert's product into tmp, then the routed experts and the gated sum
        const bool readied = norm_readied(m, L.ffn_norm, b.xn, {&L.gate, &L.up}, T, s);
        if (!readied) kernels::rms_norm_rows(residual(b), L.ffn_norm, b.xn, T, H, g.eps, s);
        products(m, b.xn, {{&L.gate, b.g}, {&L.up, b.u}}, T, s, false, readied);
        if (!swiglu_readied(m, L, T, s)) {
            kernels::swiglu_scaled(b.g, b.u, L.gate.scale, L.up.scale, b.h, T, g.n_ff, g.n_ff, s);
            chunk_act(m, b.h, {&L.down}, T, s);
        }
        gemm(m, L.down, b.tmp, T, s);
        if (L.down.scale) kernels::scale_values(b.tmp, L.down.scale, (int64_t) T * H, s);
        moe_apply(m, L, residual(b), b.xn, b.tmp, T, true, s);
        return;
    }
    if (all_nvfp4({&L.gate, &L.up, &L.down})) {
        // NVFP4 planes: the norm in the quantizer, W4A4 on the TMA products, gate and up as one SwiGLU product, the residual
        // added by down's; H is BF16 (in b.h's buffer), read once by its quantizer
        uint16_t* h16 = reinterpret_cast<uint16_t*>(b.h);
        prefill::fp4_dense::rms_norm_quantize(residual(b), L.ffn_norm, g.eps, T, H, b.a4, b.gs, nullptr, s);
        prefill::fp4_dense::swiglu(L.gate.w, L.up.w, L.gate.scale, L.up.scale, L.gate.rows, H, b.a4, b.gs, T, h16, g.n_ff, s,
                                   b.hmax);
        prefill::fp4_dense::quantize_amax(h16, b.hmax, T, g.n_ff, g.n_ff, b.a4, b.gs, s);
        prefill::fp4_dense::product_add_bf16(L.down.w, L.down.scale, L.down.rows, g.n_ff, b.a4, b.gs, T, residual(b), H, s);
        return;
    }
    if (all_f8({&L.gate, &L.up, &L.down})) {
        // FP8: the norm in the quantizer, gate and up as one segmented product (scales applied), down added directly into residual
        prefill::fp8::rms_norm_quantize(residual(b), L.ffn_norm, g.eps, T, H, b.xq, nullptr, s);
        const prefill::fp8::Segment seg[2] = {f8_seg(L.gate, b.g), f8_seg(L.up, b.u)};
        prefill::fp8::gemm_segmented(seg, 2, H, b.xq, T, prefill::fp8::Epilogue::Store, s);
        kernels::swiglu_scaled(b.g, b.u, nullptr, nullptr, b.h, T, g.n_ff, g.n_ff, s);
        prefill::fp8::quantize(b.h, T, g.n_ff, g.n_ff, b.xq, s);
        chunk_residual_f8(m, L.down, T, s);
        return;
    }
    const bool readied = norm_readied(m, L.ffn_norm, nullptr, {&L.gate, &L.up}, T, s);
    if (!readied) kernels::rms_norm_rows(residual(b), L.ffn_norm, b.xn, T, H, g.eps, s);
    products(m, b.xn, {{&L.gate, b.g}, {&L.up, b.u}}, T, s, false, readied);
    if (swiglu_readied(m, L, T, s)) {
        gemm(m, L.down, b.tmp, T, s);
        kernels::add_scaled(residual(b), b.tmp, post_scale(L.down), (int64_t) T * H, s);
        return;
    }
    kernels::swiglu_scaled(b.g, b.u, post_scale(L.gate), post_scale(L.up), b.h, T, g.n_ff, g.n_ff, s);
    chunk_residual(m, L.down, b.h, g.n_ff, T, s);
}

// The block drafter's rope: plain positions over the whole head.
static inline kernels::RopeSpec block_rope(const BlockDrafter& bd) { return spec::dflash2::block_rope(bd.head_dim, bd.theta); }

// The block drafter's shape for the shared passes (spec/dflash2_block.hpp).
static inline spec::dflash2::Shape block_shape(const Model& m, const BlockDrafter& bd) {
    spec::dflash2::Shape sh;
    sh.H = m.g.n_embd;
    sh.n_head = bd.n_head;
    sh.n_kv = bd.n_kv;
    sh.head_dim = bd.head_dim;
    sh.conv_group = bd.conv_group;
    sh.ld_dyn = bd.conv_group > 0 ? bd.layers[0].conv_a.rows : 0;
    sh.window = bd.window;
    sh.eps = bd.eps;
    sh.rope = block_rope(bd);
    return sh;
}

// The block drafter's products on the window scratch (spec/dflash2_block.hpp's Ops): each matrix in its own format.
struct BlockOps {
    Model& m;
    const BlockDrafter& bd;
    cudaStream_t s;
    using Kind = spec::dflash2::Kind;
    const Linear& lin(Kind k, int l) const {
        const BlockDrafter::Layer& D = bd.layers[(size_t) l];
        switch (k) {
        case Kind::ConvA: return D.conv_a;
        case Kind::Q: return D.q;
        case Kind::O: return D.o;
        case Kind::ConvF: return D.conv_f;
        case Kind::Gate: return D.gate;
        case Kind::Down: return D.down;
        case Kind::K: return D.k;
        }
        return D.q;
    }
    spec::dflash2::LayerVecs layer(int l) const {
        const BlockDrafter::Layer& D = bd.layers[(size_t) l];
        return {D.attn_norm, D.ffn_norm, D.q_norm, D.k_norm, D.base_a, D.base_f};
    }
    int ff() const { return bd.layers[0].gate.rows; }
    const void* norm(Kind k, int l, const uint16_t* x, const float* w, int R) {
        return wnorm(m, x, w, m.ws.xn, lin(k, l).type, m.g.n_embd, R, bd.eps, s);
    }
    const void* act(Kind k, int l, const float* x, int cols, int R) { return wact(m, x, lin(k, l).type, cols, R, s); }
    void prod(Kind k, int l, const void* xq, float* y, int R) { forward_detail::prod(m, lin(k, l), xq, y, R, s); }
    void qkv(int l, const float* x, const void* xq, float* q, float* k, float* v, int R) {
        const BlockDrafter::Layer& D = bd.layers[(size_t) l];
        prod_group(m, x, xq, D.q.type, {{&D.q, q}, {&D.k, k}, {&D.v, v}}, R, s);
    }
    void swiglu(int l, const float* x, const void* xq, float* h, int R) {
        const BlockDrafter::Layer& D = bd.layers[(size_t) l];
        prod_swiglu(m, D.gate, D.up, x, xq, h, R, s);
    }
    // the context's keys: from xn (`kx`, null when the products take the packed rows alone)
    const float* kx = nullptr;
    void kv(int l, const void* xq, float* k, float* v, int n) {
        const BlockDrafter::Layer& D = bd.layers[(size_t) l];
        prod_group(m, kx, xq, D.k.type, {{&D.k, k}, {&D.v, v}}, n, s);
    }
};

// The drafter's input rows: cat[t] = [norm_e(embedding) | norm_h(hidden)] into x via fc (window or chunk scratch).
static inline void mtp_input(Model& m, const float* emb, const float* hid, float* cat, int n, cudaStream_t s) {
    const Geometry& g = m.g;
    const Mtp& d = m.w.mtp;
    const int H = g.n_embd;
    kernels::rms_norm_rows(emb, d.norm_e, cat, n, H, g.eps, s, 2 * H);
    kernels::rms_norm_rows(hid, d.norm_h, cat + H, n, H, g.eps, s, 2 * H);
}

// The block drafter's features of target layer j: its rows (`rows16`, the BF16 residual after it) through its block of the
// projection into `dacc` (j == 0 writes it, later ones add).
static inline void win_tap(Model& m, size_t j, const uint16_t* rows16, float* dacc, int T, cudaStream_t s) {
    const Linear& fc = m.bd_dec.fc[j];
    const void* xq = rows16;
    if (!on_wg(fc.type)) {
        kernels::to_f32(rows16, m.ws.tmp, (int64_t) T * fc.cols, s);
        xq = wact(m, m.ws.tmp, fc.type, fc.cols, T, s);
    }
    prod(m, fc, xq, j == 0 ? dacc : m.ws.tmp, T, s);
    if (j > 0) kernels::add_scaled(dacc, m.ws.tmp, nullptr, (int64_t) T * m.g.n_embd, s);
}

// A window's layers [m.lb, m.le) of `rows` rows in m.ws.x, the drafter's features of its target layers into `dacc`; on a layer
// split, each card takes the residual from the card before it and hands its own to the next (SplitHand).  A middle card
// waits for the card after it and splices that card's rows into the hand the card before it is waiting on.  `layer` runs
// one layer.
template <class LayerFn>
static inline void window_layers(Model& m, int rows, float* dacc, LayerFn layer, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const SplitHand* h = m.hand;
    const int64_t half = (int64_t) rows * g.n_embd / 2;   // the rows' BF16 values, as floats for the mapped copies
    const size_t slot = (size_t) m.rows * g.n_embd;
    const BlockDrafter& bd = m.bd_dec;
    const bool block = has_block(m.o.drafter);
    if (m.lb > 0) {
        kernels::wait_flag_ge(h->flag, 1, s);
        kernels::copy_from_mapped((float*) b.x, (const float*) h->fwd, half, s);
    }
    size_t next_target = 0, next_tap = 0;
    for (int il = m.lb; il < m.le; ++il) {
        layer(il);
        if (block && next_target < bd.target_layers.size() && bd.target_layers[next_target] == il) win_tap(m, next_target++, b.x, dacc, rows, s);
        if (m.lb > 0 && next_tap < h->taps.size() && h->taps[next_tap] == il)
            kernels::copy_from_mapped((float*) (h->ret + (1 + next_tap++) * slot), (const float*) b.x, half, s);
    }
    if (m.lb > 0 && m.split) {   // a middle card: the next card's rows, then its taps into the remaining slots of this hand
        const SplitHand* down = m.split_model->hand;
        kernels::copy_from_mapped((float*) down->fwd, (const float*) b.x, half, s);
        kernels::signal_flag(down->flag, 1, s);
        kernels::wait_flag_ge(down->flag + 1, 1, s);
        kernels::copy_from_mapped((float*) b.x, (const float*) down->ret, half, s);
        for (size_t q = 0; q < down->taps.size(); ++q)
            kernels::copy_from_mapped((float*) (h->ret + (1 + next_tap + q) * slot), (const float*) (down->ret + (1 + q) * slot), half, s);
    }
    if (m.lb > 0) {   // the card after the main one: its last rows back
        kernels::copy_from_mapped((float*) h->ret, (const float*) b.x, half, s);
        kernels::signal_flag(h->flag + 1, 1, s);
    } else if (h) {   // the main card: on to the second card, then its rows back and the features of its target layers
        kernels::copy_from_mapped((float*) h->fwd, (const float*) b.x, half, s);
        kernels::signal_flag(h->flag, 1, s);
        kernels::wait_flag_ge(h->flag + 1, 1, s);
        kernels::copy_from_mapped((float*) b.x, (const float*) h->ret, half, s);
        for (size_t q = 0; block && q < h->taps.size(); ++q) {
            kernels::copy_from_mapped((float*) b.hq, (const float*) (h->ret + (1 + q) * slot), half, s);
            win_tap(m, h->first_tap + q, (const uint16_t*) b.hq, dacc, rows, s);
        }
    }
}

// The split's flags lowered for the next window: both cards are past the last one's (the main card's stream has met the
// second card's flag, and the second card met the main card's before raising it).
static inline void lower_flags(SplitHand& h) {
    volatile uint32_t* f = h.flag;
    f[0] = 0;
    f[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// ---- a batch window: the rows of several sessions packed (m.ws.x), the sequence-bound steps reading segment geometry
// and per-layer KV pointers from device memory (b.btab, b.attn_kv) so captured graphs depend on shape alone.

static inline const kernels::AttnBatchMeta* batch_ameta(const Model& m) {
    return reinterpret_cast<const kernels::AttnBatchMeta*>(reinterpret_cast<const char*>(m.ws.btab) + offsetof(BatchTable, ameta));
}

static inline int batch_total_tiles(const Geometry& g, const BatchSeg* segs, int S, int ntl) {
    if (g.n_kv <= 0) return 0;
    const int G = g.n_head / g.n_kv, R = 16 * ntl;
    int tiles = 0;
    for (int k = 0; k < S; ++k) tiles += (segs[k].T * G + R - 1) / R;
    return tiles;
}

static inline int batch_attn_ntl(const Model& m, const BatchSeg* segs, int S, bool mtp) {
    if (m.g.n_kv <= 0) return 1;
    const int t1 = batch_total_tiles(m.g, segs, S, 1);
    const int t2 = batch_total_tiles(m.g, segs, S, 2);
    const bool i8 = !mtp && m.o.kv_quantized();
    const bool f4 = i8 && m.o.kv_fp4;
    return kernels::gqa_decode_segs_dev_ntl(t1, t2, m.o.max_context, i8, f4);
}

/// (Lapilli) what picks a batch window's kernels and is not read from its device table, so part of its graph's key
struct BatchShape {
    int ntl = 1;                                ///< the 16-row tiles a block of the attention takes (1 on a V100, whose kernels pair them)
    int tiles = 0;                              ///< the attention's tiles of 16 ntl rows over every segment
    kernels::AttnBatchShape attn{};
    bool trees = false;                         ///< a segment is a tree (the recurrence reads its parents)
};
static inline BatchShape batch_shape(const Model& m, const BatchSeg* segs, int S) {
    BatchShape b;
    for (int k = 0; k < S; ++k) b.trees = b.trees || segs[k].tree != nullptr;
    if (m.n_attn == 0) return b;
    b.ntl = batch_attn_ntl(m, segs, S, false);
    const int G = m.g.n_head / m.g.n_kv, R = 16 * b.ntl;
    kernels::AttnBatchMeta meta{};
    std::vector<kernels::AttnSegKv> kv((size_t) S);
    meta.n = S;
    for (int k = 0; k < S; ++k) {
        const SessionState& st = *segs[k].st;
        meta.tile0[k + 1] = meta.tile0[k] + (segs[k].T * G + R - 1) / R;
        meta.tree_mask[k] = segs[k].tree ? segs[k].tree->mask : nullptr;
        kv[(size_t) k] = {st.kc[0], st.vc[0], st.kq[0], st.far_kv[0]};   // a session's layers share their layout
    }
    b.tiles = meta.tile0[S];
    b.attn = kernels::attn_batch_shape(meta, kv.data(), 1, 1);
    return b;
}

static inline void batch_attn(Model& m, const Layer& L, int ai, int rows, const BatchShape& shape, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd;
    const bool all_wg = on_wg(L.q.type) && L.k.type == L.q.type && L.v.type == L.q.type;
    const void* xq = wnorm(m, b.x, L.attn_norm, all_wg ? nullptr : b.xn, L.q.type, H, rows, g.eps, s);
    prod_group(m, all_wg ? nullptr : b.xn, xq, L.q.type, {{&L.q, b.qfull}, {&L.k, b.k}, {&L.v, b.v}}, rows, s);
    // every segment's queries and cache cells in one launch, then every segment's attention in one launch
    const kernels::AttnBatchMeta* meta = batch_ameta(m);
    const bool mtp = ai < 0;
    const kernels::AttnSegKv* kv = mtp ? b.attn_kv : (b.attn_kv + ai);
    const int kv_stride = mtp ? 1 : m.n_attn;
    kernels::attn_qk_prepare_segs_dev(b.qfull, b.k, b.v, L.q_norm, L.k_norm, g.eps, g.rope, b.pos, rows, g.n_head, g.n_kv,
                                      b.qo, meta, kv, kv_stride, s);
    const bool k5 = !mtp && m.o.kv_k8v5;   // the MTP drafter's own cache is fp16
    const bool i8 = !mtp && m.o.kv_quantized();
    const bool f4 = i8 && m.o.kv_fp4;
    const bool gated = on_wg(L.o.type) && !k5;
    kernels::gqa_decode_attn_segs_dev(b.qo, g.n_head, g.n_kv, rows, shape.tiles, meta, kv, kv_stride, i8, f4, shape.attn, b.attn,
                                      m.o.max_context, gated ? nullptr : b.ao, s, gated ? b.qfull : nullptr,
                                      gated ? (uint16_t*) b.xq : nullptr, shape.ntl);
    if (k5) kernels::kv8_rotate_rows(b.ao, (int64_t) rows * g.n_head, s);
    win_attn_out(m, L, rows, s, k5);
}

}  // namespace forward_detail
using namespace forward_detail;

}  // namespace basalt::dense
