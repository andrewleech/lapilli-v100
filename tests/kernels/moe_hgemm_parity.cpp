// tests/kernels/moe_hgemm_parity.cpp - (Lapilli, V100) the FP16 expert products of a prompt chunk (kernels/moe_hgemm.hpp)
// against a reference, and the rule "C": a row's bits do not depend on its expert's row count or its place in a tile.
//
// Experts at Qwen3.6-35B-A3B's shapes (hidden 2048, ff 512, NVFP4 blobs with any E2M1 code, UE4M3 scales from a safe set
// and FP32 tails), a chunk routed by moe::group (the real producer, 8 distinct experts a token).  Checked:
//   1. gate/up: rows of the chunk against sum_k fp16(x) w in double (w decoded here from the blob's bytes, its own code),
//      within 1e-4 of the sum of the terms' magnitudes (FP32 accumulation over 2048 values on the tensor cores);
//   2. the SwiGLU's FP16 rows against the same expression in float from the GPU's gate/up (within 2 FP16 steps: __expf);
//   3. down: rows against s_down sum_k h w in double, from the GPU's FP16 rows;
//   4. "C": one activation row, alone and among 1 to 299 rows of its expert, at the start, the middle and the end, gives
//      the same bits in both products; two runs of the chunk (moe::group's order of an expert's rows changes from run to run)
//      give the same bits pair by pair;
//   5. timing of a full chunk (4096 tokens, 256 experts): the FP16 products against the grouped MMQ products the engine
//      runs today (moe_apply), the same experts and rows.
// Exit 77 without a GPU, 1 on the first failure.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/moe_hgemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace hg = basalt::kernels::moe_hgemm;
namespace moe = basalt::kernels::moe;
namespace mmq = basalt::prefill::mmq;
using basalt::kernels::f16_from_f32;
using basalt::kernels::f32_from_f16;

constexpr int kH = 2048, kF = 512, kE = 256, kK = 8, kT = 4096;
constexpr int kNvfp4 = 40;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T> T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    return p;
}
template <class T> void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

// the reference decoding, from the format's description (not the kernels' code): half the UE4M3 scale (the codes doubled)
float ue4m3_half(uint8_t c) {
    const unsigned v = c & 0x7F, e = v >> 3, m = v & 7;
    if (v == 0x7F) return 0.0f;
    return e == 0 ? (float) m / 1024.0f : std::ldexp(1.0f + (float) m / 8.0f, (int) e - 8);
}
const int kCode[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// value k of row r of the NVFP4 matrix at m (rows of cols / 64 blocks of 36 bytes)
float w_at(const uint8_t* m, int cols, int r, int k) {
    const uint8_t* blk = m + (size_t) r * (cols / 64) * 36 + (size_t) (k / 64) * 36;
    const int v = k % 64, g = v / 16, j = v % 16;
    const uint8_t byte = blk[4 + 8 * g + (j % 8)];
    const int code = j < 8 ? (byte & 15) : (byte >> 4);
    return (float) kCode[code] * ue4m3_half(blk[g]);
}

uint16_t h16(float v) {
    if (v == v) v = std::min(std::max(v, -65504.0f), 65504.0f);
    return f16_from_f32(v);
}

struct Experts {
    size_t blob = 0, tail = 0, w_down = 0;
    std::vector<uint8_t> host;
    uint8_t* d = nullptr;
};

Experts make_experts(std::mt19937& rng) {
    Experts x;
    x.blob = moe::blob_bytes(kH, kF);
    x.tail = moe::tail_offset(kH, kF);
    x.w_down = 2 * (size_t) kF * (kH / 64) * 36;
    const size_t pad = mmq::read_past_bytes(kNvfp4, kH) + mmq::read_past_bytes(kNvfp4, kF) + 4096;
    x.host.assign(x.blob * kE + pad, 0);
    std::uniform_int_distribution<int> byte(0, 255), em(0, 7), ee(4, 9);
    std::uniform_real_distribution<float> ts(0.5e-3f, 2e-3f);
    for (int e = 0; e < kE; ++e) {
        uint8_t* b = x.host.data() + (size_t) e * x.blob;
        const size_t blocks = x.tail / 36;
        for (size_t q = 0; q < blocks; ++q) {
            uint8_t* blk = b + q * 36;
            for (int g = 0; g < 4; ++g) blk[g] = (uint8_t) ((ee(rng) << 3) | em(rng));   // scales 2^-4 .. 2^1 (halved)
            for (int i = 4; i < 36; ++i) blk[i] = (uint8_t) byte(rng);
        }
        float tail[4] = {ts(rng), ts(rng), ts(rng), 0.0f};
        std::memcpy(b + x.tail, tail, sizeof tail);
    }
    x.d = dev<uint8_t>(x.host.size());
    up(x.d, x.host);
    return x;
}

int fail(const char* what) {
    std::printf("FAILED: %s\n", what);
    return 1;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 rng(20261202);
    Experts ex = make_experts(rng);
    const int P = kT * kK;
    // the chunk: normal rows, 8 distinct experts a token
    std::vector<float> x((size_t) kT * kH);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> idx((size_t) kT * kK);
    {
        std::vector<int> all(kE);
        for (int e = 0; e < kE; ++e) all[e] = e;
        for (int t = 0; t < kT; ++t) {
            std::shuffle(all.begin(), all.end(), rng);
            for (int k = 0; k < kK; ++k) idx[(size_t) t * kK + k] = all[k];
        }
    }
    float* d_x = dev<float>(x.size());
    up(d_x, x);
    int32_t* d_idx = dev<int32_t>(idx.size());
    up(d_idx, idx);
    int32_t *d_bounds = dev<int32_t>(kE + 1), *d_tok = dev<int32_t>(P), *d_dst = dev<int32_t>(P), *d_exp = dev<int32_t>(P);
    int32_t* d_tiles = dev<int32_t>(kE + 1);
    uint16_t* d_a16 = dev<uint16_t>((size_t) P * kH);
    float* d_gu = dev<float>((size_t) P * 2 * kF);
    uint16_t* d_h16 = dev<uint16_t>((size_t) P * kF);
    float* d_y = dev<float>((size_t) P * kH);
    cudaStream_t s = nullptr;

    auto fp16_chunk = [&]() {
        moe::group(d_idx, kT, kK, kE, d_bounds, d_tok, d_dst, d_exp, s);
        hg::plan(d_bounds, kE, d_tiles, s);
        hg::gather_f16(d_x, kH, d_tok, P, kH, d_a16, s);
        hg::Product p;
        p.a16 = d_a16;
        p.lda = kH;
        p.base = ex.d;
        p.expert_bytes = ex.blob;
        p.w_rows = 2 * kF;
        p.w_cols = kH;
        p.n_expert = kE;
        p.bounds = d_bounds;
        p.tile_off = d_tiles;
        p.max_tiles = hg::max_tiles(P, kE);
        p.y = d_gu;
        p.ldy = 2 * kF;
        hg::run(p, s);
        hg::swiglu_f16(d_gu, P, kF, d_exp, ex.d, ex.blob, ex.tail, d_h16, s);
        hg::Product d = p;
        d.a16 = d_h16;
        d.lda = kF;
        d.w_off = ex.w_down;
        d.w_rows = kH;
        d.w_cols = kF;
        d.ids = d_dst;
        d.y = d_y;
        d.ldy = kH;
        d.tail_off = ex.tail;
        d.tail_m = 2;
        hg::run(d, s);
    };
    // two runs of the chunk: moe::group puts an expert's rows in no fixed order, so the second run holds a pair at another
    // grouped row; the pairs' rows must still be the same bits (matched through each run's dst; down is in pair order)
    fp16_chunk();
    ck(cudaDeviceSynchronize(), "the FP16 chunk");
    const auto gu1 = down(d_gu, (size_t) P * 2 * kF);
    const auto y1 = down(d_y, (size_t) P * kH);
    const auto dst1 = down(d_dst, P);
    fp16_chunk();
    ck(cudaDeviceSynchronize(), "the FP16 chunk, again");

    // 1-3: rows of the chunk against the reference
    const auto bounds = down(d_bounds, kE + 1);
    const auto tok = down(d_tok, P), dst = down(d_dst, P), exp_ = down(d_exp, P);
    const auto gu = down(d_gu, (size_t) P * 2 * kF);
    const auto hh = down(d_h16, (size_t) P * kF);
    const auto y = down(d_y, (size_t) P * kH);
    if (bounds[kE] != P) return fail("moe::group's bounds");
    double worst_gu = 0, worst_y = 0;
    int worst_h = 0;
    std::uniform_int_distribution<int> pick(0, P - 1);
    for (int q = 0; q < 48; ++q) {
        const int i = q == 0 ? 0 : q == 1 ? P - 1 : pick(rng);
        const int e = exp_[i];
        if (i < bounds[e] || i >= bounds[e + 1]) return fail("a row outside its expert's bounds");
        const uint8_t* blob = ex.host.data() + (size_t) e * ex.blob;
        std::vector<float> a(kH);
        for (int k = 0; k < kH; ++k) a[k] = f32_from_f16(h16(x[(size_t) tok[i] * kH + k]));
        for (int c = 0; c < 2 * kF; ++c) {
            double sum = 0, mag = 0;
            for (int k = 0; k < kH; ++k) {
                const double t = (double) a[k] * w_at(blob, kH, c, k);
                sum += t;
                mag += std::fabs(t);
            }
            const double err = std::fabs(gu[(size_t) i * 2 * kF + c] - sum) / (mag + 1e-30);
            worst_gu = std::max(worst_gu, err);
            if (err > 1e-4) {
                std::printf("gate/up row %d col %d: %.9g vs %.9g (|sum| %.3g)\n", i, c, gu[(size_t) i * 2 * kF + c], sum, mag);
                return fail("gate/up against the reference");
            }
        }
        float tail[4];
        std::memcpy(tail, blob + ex.tail, sizeof tail);
        for (int f = 0; f < kF; ++f) {
            const float g = gu[(size_t) i * 2 * kF + f] * tail[0], u = gu[(size_t) i * 2 * kF + kF + f] * tail[1];
            const uint16_t ref = h16(g / (1.0f + std::exp(-g)) * u);
            const int dif = std::abs((int) (int16_t) ref - (int) (int16_t) hh[(size_t) i * kF + f]);
            worst_h = std::max(worst_h, dif);
            if (dif > 2) {
                std::printf("swiglu row %d col %d: %04x vs %04x\n", i, f, hh[(size_t) i * kF + f], ref);
                return fail("the SwiGLU against the reference");
            }
        }
        for (int c = 0; c < kH; ++c) {
            double sum = 0, mag = 0;
            for (int k = 0; k < kF; ++k) {
                const double t = (double) f32_from_f16(hh[(size_t) i * kF + k]) * w_at(blob + ex.w_down, kF, c, k);
                sum += t;
                mag += std::fabs(t);
            }
            sum *= tail[2];
            mag *= tail[2];
            const float got = y[(size_t) dst[i] * kH + c];
            const double err = std::fabs(got - sum) / (mag + 1e-30);
            worst_y = std::max(worst_y, err);
            if (err > 1e-4) {
                std::printf("down row %d (pair %d) col %d: %.9g vs %.9g (|sum| %.3g)\n", i, dst[i], c, got, sum, mag);
                return fail("down against the reference");
            }
        }
    }
    std::printf("reference: 48 rows; gate/up worst %.2e of the |terms| sum, SwiGLU worst %d FP16 steps, down worst %.2e\n",
                worst_gu, worst_h, worst_y);
    {
        std::vector<int> row1(P), row2(P);
        for (int i = 0; i < P; ++i) {
            row1[dst1[i]] = i;
            row2[dst[i]] = i;
        }
        int moved = 0;
        for (int q = 0; q < P; ++q) {
            moved += row1[q] != row2[q];
            if (std::memcmp(&gu1[(size_t) row1[q] * 2 * kF], &gu[(size_t) row2[q] * 2 * kF], (size_t) 2 * kF * 4) != 0) {
                std::printf("pair %d: gate/up differs between two runs\n", q);
                return fail("two runs of the chunk");
            }
        }
        if (std::memcmp(y1.data(), y.data(), y.size() * 4) != 0) return fail("two runs of the chunk (down)");
        std::printf("two runs of the chunk: the same bits pair by pair (%d of %d pairs at another grouped row)\n", moved, P);
    }

    // 4: "C": one activation row among m rows of one expert, at three places
    {
        const int e = 17;
        std::vector<uint16_t> row(kH);
        for (int k = 0; k < kH; ++k) row[k] = h16(x[(size_t) 5 * kH + k]);
        std::vector<float> ref_gu, ref_y;
        const int counts[] = {1, 2, 37, 63, 64, 65, 129, 299};
        int checked = 0;
        for (int m : counts) {
            const int places[] = {0, m / 2, m - 1};
            for (int pl : places) {
                std::vector<uint16_t> a((size_t) m * kH);
                for (auto& v : a) v = h16(nd(rng));
                std::copy(row.begin(), row.end(), a.begin() + (size_t) pl * kH);
                uint16_t* d_a = dev<uint16_t>(a.size());
                up(d_a, a);
                std::vector<int32_t> b = {0, m};
                int32_t* d_b = dev<int32_t>(2);
                up(d_b, b);
                int32_t* d_t = dev<int32_t>(2);
                hg::plan(d_b, 1, d_t, s);
                float* d_g = dev<float>((size_t) m * 2 * kF);
                hg::Product p;
                p.a16 = d_a;
                p.lda = kH;
                p.base = ex.d + (size_t) e * ex.blob;
                p.expert_bytes = ex.blob;
                p.w_rows = 2 * kF;
                p.w_cols = kH;
                p.n_expert = 1;
                p.bounds = d_b;
                p.tile_off = d_t;
                p.max_tiles = hg::max_tiles(m, 1);
                p.y = d_g;
                p.ldy = 2 * kF;
                hg::run(p, s);
                // the down product reads the same row's first 512 values as its FP16 input
                float* d_o = dev<float>((size_t) m * kH);
                hg::Product d = p;
                d.lda = kH;   // row pl's first kF values of the same buffer
                d.w_off = ex.w_down;
                d.w_rows = kH;
                d.w_cols = kF;
                d.y = d_o;
                d.ldy = kH;
                d.tail_off = ex.tail;
                d.tail_m = 2;
                hg::run(d, s);
                ck(cudaDeviceSynchronize(), "rule C");
                const auto g_all = down(d_g, (size_t) m * 2 * kF);
                const auto o_all = down(d_o, (size_t) m * kH);
                std::vector<float> g(g_all.begin() + (size_t) pl * 2 * kF, g_all.begin() + (size_t) (pl + 1) * 2 * kF);
                std::vector<float> o(o_all.begin() + (size_t) pl * kH, o_all.begin() + (size_t) (pl + 1) * kH);
                if (ref_gu.empty()) {
                    ref_gu = g;
                    ref_y = o;
                } else if (std::memcmp(g.data(), ref_gu.data(), g.size() * 4) != 0 || std::memcmp(o.data(), ref_y.data(), o.size() * 4) != 0) {
                    std::printf("rule C: the row among %d rows at %d differs from the row alone\n", m, pl);
                    return fail("rule C");
                }
                ++checked;
                for (void* q : {(void*) d_a, (void*) d_b, (void*) d_t, (void*) d_g, (void*) d_o}) cudaFree(q);
            }
        }
        std::printf("rule C: the same bits in %d placements (1 to 299 rows of its expert, start, middle, end), both products\n", checked);
    }

    // 5: timing, a full chunk: the FP16 products against the grouped MMQ products (moe_apply's), the same rows and experts
    {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "event");
        ck(cudaEventCreate(&b), "event");
        const double flop = 2.0 * P * (2.0 * kF * kH + (double) kH * kF);
        const int reps = 5;
        fp16_chunk();
        ck(cudaEventRecord(a, s), "record");
        for (int r = 0; r < reps; ++r) fp16_chunk();
        ck(cudaEventRecord(b, s), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms_f16 = 0;
        ck(cudaEventElapsedTime(&ms_f16, a, b), "elapsed");
        ms_f16 /= reps;
        std::printf("FP16 chunk (group, plan, gather, gate/up, SwiGLU, down): %.2f ms, %.1f TFLOPS\n", ms_f16, flop / ms_f16 * 1e-9);
        if (mmq::built() && mmq::supported(kNvfp4) && mmq::fits(kNvfp4, 2 * kF) && mmq::fits(kNvfp4, kH)) {
            mmq::load(kNvfp4, 2 * kF);
            mmq::load(kNvfp4, kH);
            mmq::Context ctx;
            void* mx = dev<uint8_t>(std::max(mmq::q8_bytes(P, kH), mmq::q8_bytes(P, kF)));
            int32_t* ident = dev<int32_t>(P);
            mmq::iota(ident, P, s);
            float* h32 = dev<float>((size_t) P * kF);
            auto mmq_chunk = [&]() {
                moe::group(d_idx, kT, kK, kE, d_bounds, d_tok, d_dst, d_exp, s);
                mmq::quantize(d_x, d_tok, mx, kNvfp4, kH, kH, P, s);
                mmq::Product p;
                p.w = ex.d;
                p.type = kNvfp4;
                p.w_rows = 2 * kF;
                p.w_cols = kH;
                p.expert_bytes = ex.blob;
                p.n = kE;
                p.xq = mx;
                p.bounds = d_bounds;
                p.ids = ident;
                p.total_rows = P;
                p.max_rows = kT;
                p.opt_rows = (P + kE - 1) / kE;
                p.dst = d_gu;
                p.ld_dst = 2 * kF;
                ctx.run(p, s);
                mmq::SwigluForm form;
                form.row_expert = d_exp;
                form.tail_stride = ex.blob;
                mmq::swiglu(d_gu, h32, P, kF, false, s, (const float*) (ex.d + ex.tail), nullptr, 0, form);
                mmq::quantize(h32, nullptr, mx, kNvfp4, kF, kF, P, s);
                mmq::Product d = p;
                d.w = ex.d + ex.w_down;
                d.w_rows = kH;
                d.w_cols = kF;
                d.ids = d_dst;
                d.dst = d_y;
                d.ld_dst = kH;
                ctx.run(d, s);
            };
            mmq_chunk();
            ck(cudaEventRecord(a, s), "record");
            for (int r = 0; r < reps; ++r) mmq_chunk();
            ck(cudaEventRecord(b, s), "record");
            ck(cudaEventSynchronize(b), "sync");
            float ms_mmq = 0;
            ck(cudaEventElapsedTime(&ms_mmq, a, b), "elapsed");
            ms_mmq /= reps;
            std::printf("MMQ chunk (group, quantize, gate/up, SwiGLU, quantize, down): %.2f ms, %.1f TFLOPS\n", ms_mmq,
                        flop / ms_mmq * 1e-9);
            std::printf("FP16 / MMQ: x%.2f\n", ms_mmq / ms_f16);
        } else {
            std::printf("MMQ: not in this build or no tile on this card: no comparison\n");
        }
    }
    std::printf("RESULT: the FP16 expert products match the reference and keep a row's bits (rule C)\n");
    return 0;
}
