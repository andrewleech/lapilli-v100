// tests/kernels/moe_hgemm_parity.cpp - (Lapilli, V100) the FP16 expert products of a prompt chunk (kernels/moe_hgemm.hpp)
// against a reference, and the rule "C": a row's bits do not depend on its expert's row count or its place in a tile.
//
// Two cases, each with NVFP4 blobs of any E2M1 code, UE4M3 scales from a safe set and FP32 tails, a chunk of 4096 tokens:
//   - Qwen3.6-35B-A3B (hidden 2048, ff 512, 256 experts, 8 a token): routed by moe::group (dense/forward.cpp's producer),
//     the pairs' rows gathered in FP16, the plain SwiGLU;
//   - Inkling 2 Mini (hidden 2304, ff 1152, 128 experts, 8 a token): sorted by kernels::moe_sort (inkling2/prompt.cpp's
//     producer) with about an eighth of the pairs left to another card (their ids -1, out of the sort), the chunk's token
//     rows in FP16 read through Product::a_rows, the softcapped SwiGLU (caps 4 and 25) stopped at the sort's last bound;
//   - Gemma 4 26B A4B (hidden 2816, ff 704, 128 experts, 8 a token, a chunk of 2048): as Inkling's, with GELU's tanh form and each
//     expert's bytes through Product::blobs (gemma4/prompt.cpp's tables).
// Checked for each:
//   1. gate/up: rows of the chunk against sum_k fp16(x) w in double (w decoded here from the blob's bytes, its own code),
//      within 1e-4 of the sum of the terms' magnitudes (FP32 accumulation over the hidden width on the tensor cores);
//   2. the SwiGLU's FP16 rows against the same expression in float from the GPU's gate/up (within 2 FP16 steps);
//   3. down: rows against s_down sum_k h w in double, from the GPU's FP16 rows;
//   4. the pairs left out: their SwiGLU rows and their down rows are not written;
//   5. "C": one activation row, alone and among 1 to 299 rows of its expert, at the start, the middle and the end, gives
//      the same bits in both products; two runs of the chunk give the same bits pair by pair (moe::group puts an expert's
//      rows in no fixed order);
//   6. timing of a full chunk: the FP16 products against the grouped MMQ products the engine ran before, the same experts
//      and rows.
// Exit 77 without a GPU, 1 on the first failure.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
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
namespace bk = basalt::kernels;
namespace moe = basalt::kernels::moe;
namespace mmq = basalt::prefill::mmq;
using basalt::kernels::f16_from_f32;
using basalt::kernels::f32_from_f16;

constexpr int kNvfp4 = 40;

struct Case {
    const char* name;
    int H, F, E, K, T;
    float cap_g, cap_u;   // the SwiGLU's softcaps (0: the plain SwiGLU)
    bool inkling;         // moe_sort with pairs left out and the token rows through a_rows; else moe::group, gathered rows
    bool gelu = false;    // GELU's tanh form, the experts through Product::blobs
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<void*> g_allocs;   // a case's device buffers, freed when it ends

template <class T> T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    g_allocs.push_back(p);
    return p;
}
void free_all() {
    for (void* p : g_allocs) cudaFree(p);
    g_allocs.clear();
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

// the SwiGLU of the tail-scaled g and u: moe_mmq.hpp's expression (softcapped when a cap is > 0), without s_down
float swiglu_ref(const Case& c, float g, float u) {
    if (c.gelu) return 0.5f * g * (1.0f + std::tanh(0.7978845608028654f * (g + 0.044715f * g * g * g))) * u;
    if (c.cap_g <= 0.0f && c.cap_u <= 0.0f) return g / (1.0f + std::exp(-g)) * u;
    const float gc = c.cap_g > 0.0f ? c.cap_g * std::tanh(g / c.cap_g) : g;
    const float uc = c.cap_u > 0.0f ? c.cap_u * std::tanh(u / c.cap_u) : u;
    return gc * (1.0f / (1.0f + std::exp(-g))) * uc;
}

struct Experts {
    size_t blob = 0, stride = 0, tail = 0, w_down = 0;
    std::vector<uint8_t> host;
    uint8_t* d = nullptr;
};

Experts make_experts(const Case& c, std::mt19937& rng) {
    Experts x;
    if (c.inkling) {   // the engine pack's native blob (inkling2: [gate | up | down | tail], each expert at its stride)
        const bk::NativeExpertLayout L = bk::native_expert_layout(kNvfp4, kNvfp4, c.H, c.F);
        x.blob = L.bytes;
        x.stride = bk::native_expert_stride(kNvfp4, L.bytes);
        x.tail = L.bytes - 16;
        x.w_down = L.down_off;
    } else {
        x.blob = moe::blob_bytes(c.H, c.F);
        x.stride = x.blob;
        x.tail = moe::tail_offset(c.H, c.F);
        x.w_down = 2 * (size_t) c.F * (c.H / 64) * 36;
    }
    if (x.w_down != 2 * (size_t) c.F * (c.H / 64) * 36 || x.tail != x.w_down + (size_t) c.H * (c.F / 64) * 36) {
        std::printf("FAILED: the blob layout is not [gate | up | down | tail] in rows of 36-byte blocks\n");
        std::exit(1);
    }
    const size_t pad = mmq::read_past_bytes(kNvfp4, c.H) + mmq::read_past_bytes(kNvfp4, c.F) + 4096;
    x.host.assign(x.stride * c.E + pad, 0);
    std::uniform_int_distribution<int> byte(0, 255), em(0, 7), ee(4, 9);
    std::uniform_real_distribution<float> ts(0.5e-3f, 2e-3f);
    for (int e = 0; e < c.E; ++e) {
        uint8_t* b = x.host.data() + (size_t) e * x.stride;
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

int run_case(const Case& c, std::mt19937& rng) {
    std::printf("== %s: hidden %d, ff %d, %d experts, %d a token, %d tokens%s\n", c.name, c.H, c.F, c.E, c.K, c.T,
                c.gelu ? ", moe_sort with pairs left out, token rows, GELU, the experts by their table"
                : c.inkling ? ", moe_sort with pairs left out, token rows, softcapped SwiGLU" : ", moe::group, gathered rows");
    Experts ex = make_experts(c, rng);
    const int P = c.T * c.K;
    // the chunk: normal rows, K distinct experts a token
    std::vector<float> x((size_t) c.T * c.H);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : x) v = nd(rng);
    std::vector<int32_t> idx((size_t) c.T * c.K);
    {
        std::vector<int> all(c.E);
        for (int e = 0; e < c.E; ++e) all[e] = e;
        for (int t = 0; t < c.T; ++t) {
            std::shuffle(all.begin(), all.end(), rng);
            for (int k = 0; k < c.K; ++k) idx[(size_t) t * c.K + k] = all[k];
        }
    }
    int live = P;
    if (c.inkling) {   // the pairs another card computes: ids -1, left out of the sort
        std::uniform_int_distribution<int> eighth(0, 7);
        for (int32_t& v : idx)
            if (eighth(rng) == 0) {
                v = -1;
                --live;
            }
    }
    float* d_x = dev<float>(x.size());
    up(d_x, x);
    int32_t* d_idx = dev<int32_t>(idx.size());
    up(d_idx, idx);
    int32_t *d_bounds = dev<int32_t>(c.E + 1), *d_tok = dev<int32_t>(P), *d_dst = dev<int32_t>(P), *d_exp = dev<int32_t>(P);
    // the entries past the sort's last bound keep what they held (the engine's buffers: an earlier sort's): zeros here
    ck(cudaMemset(d_tok, 0, (size_t) P * 4), "memset");
    ck(cudaMemset(d_exp, 0, (size_t) P * 4), "memset");
    hg::Tile* d_tiles = dev<hg::Tile>((size_t) hg::max_tiles(P, c.E));
    void* d_scr = c.inkling ? (void*) dev<uint8_t>(bk::moe_sort_scratch(P, c.E)) : nullptr;
    const size_t a_rows = c.inkling ? (size_t) c.T : (size_t) P;
    uint16_t* d_a16 = dev<uint16_t>(a_rows * c.H);
    float* d_gu = dev<float>((size_t) P * 2 * c.F);
    uint16_t* d_h16 = dev<uint16_t>((size_t) P * c.F);
    float* d_y = dev<float>((size_t) P * c.H);
    uint16_t* d_y16 = dev<uint16_t>((size_t) P * c.H);
    cudaStream_t s = nullptr;
    hg::SwigluCaps caps;
    caps.gate_softcap = c.cap_g;
    caps.up_softcap = c.cap_u;
    caps.gelu = c.gelu;
    unsigned long long* d_blobs = nullptr;
    if (c.gelu) {
        std::vector<unsigned long long> tab(c.E);
        for (int e = 0; e < c.E; ++e) tab[e] = (unsigned long long) (ex.d + (size_t) e * ex.stride);
        d_blobs = dev<unsigned long long>(c.E);
        up(d_blobs, tab);
    }

    auto sort = [&]() {
        if (c.inkling) bk::moe_sort(d_idx, c.T, c.K, c.E, d_scr, d_bounds, d_tok, d_dst, d_exp, s);
        else moe::group(d_idx, c.T, c.K, c.E, d_bounds, d_tok, d_dst, d_exp, s);
    };
    auto fp16_chunk = [&]() {
        sort();
        hg::plan(d_bounds, c.E, d_tiles, hg::max_tiles(P, c.E), s);
        if (c.inkling) hg::gather_f16(d_x, c.H, nullptr, c.T, c.H, d_a16, s);
        else hg::gather_f16(d_x, c.H, d_tok, P, c.H, d_a16, s);
        hg::Product p;
        p.a16 = d_a16;
        p.lda = c.H;
        p.a_rows = c.inkling ? d_tok : nullptr;
        if (d_blobs) {
            p.blobs = d_blobs;
        } else {
            p.base = ex.d;
            p.expert_bytes = ex.stride;
        }
        p.w_rows = 2 * c.F;
        p.w_cols = c.H;
        p.tiles = d_tiles;
        p.max_tiles = hg::max_tiles(P, c.E);
        p.y = d_gu;
        p.ldy = 2 * c.F;
        hg::run(p, s);
        hg::swiglu_f16(d_gu, P, c.F, d_exp, d_blobs ? nullptr : ex.d, d_blobs ? 0 : ex.stride, ex.tail, d_h16, s, caps,
                       c.inkling ? d_bounds + c.E : nullptr, d_blobs);
        hg::Product d = p;
        d.a16 = d_h16;
        d.lda = c.F;
        d.a_rows = nullptr;
        d.w_off = ex.w_down;
        d.w_rows = c.H;
        d.w_cols = c.F;
        d.ids = d_dst;
        d.y = d_y;
        d.ldy = c.H;
        d.tail_off = ex.tail;
        d.tail_m = 2;
        hg::run(d, s);
        // the same rows as FP16: the FP32 ones rounded (the pattern where no pair is)
        d.y = nullptr;
        d.y16 = d_y16;
        hg::run(d, s);
    };
    // the rows nothing should write keep this pattern (4)
    ck(cudaMemset(d_h16, 0x7B, (size_t) P * c.F * 2), "memset");
    ck(cudaMemset(d_y, 0x7B, (size_t) P * c.H * 4), "memset");
    ck(cudaMemset(d_y16, 0x7B, (size_t) P * c.H * 2), "memset");
    // two runs of the chunk: moe::group puts an expert's rows in no fixed order, so the second run may hold a pair at another
    // grouped row; the pairs' rows must still be the same bits (matched through each run's dst; down is in pair order)
    fp16_chunk();
    ck(cudaDeviceSynchronize(), "the FP16 chunk");
    const auto gu1 = down(d_gu, (size_t) P * 2 * c.F);
    const auto y1 = down(d_y, (size_t) P * c.H);
    {
        const auto half = down(d_y16, (size_t) P * c.H);
        size_t other = 0;
        for (size_t i = 0; i < half.size(); ++i) {
            uint32_t bits;
            std::memcpy(&bits, &y1[i], 4);
            const uint16_t want = bits == 0x7B7B7B7Bu ? (uint16_t) 0x7B7Bu : basalt::kernels::f16_from_f32(std::max(-65504.0f, std::min(65504.0f, y1[i])));
            other += half[i] != want;
        }
        std::printf("the down product's rows as FP16: %s\n", other == 0 ? "the FP32 ones rounded" : "OTHER BITS");
        if (other != 0) return fail("the down product's FP16 rows");
    }
    const auto dst1 = down(d_dst, P);
    fp16_chunk();
    ck(cudaDeviceSynchronize(), "the FP16 chunk, again");

    // 1-3: rows of the chunk against the reference
    const auto bounds = down(d_bounds, c.E + 1);
    const auto tok = down(d_tok, P), dst = down(d_dst, P), exp_ = down(d_exp, P);
    const auto gu = down(d_gu, (size_t) P * 2 * c.F);
    const auto hh = down(d_h16, (size_t) P * c.F);
    const auto y = down(d_y, (size_t) P * c.H);
    if (bounds[c.E] != live) return fail("the sort's last bound is not the pairs it keeps");
    double worst_gu = 0, worst_y = 0;
    int worst_h = 0;
    std::uniform_int_distribution<int> pick(0, live - 1);
    for (int q = 0; q < 48; ++q) {
        const int i = q == 0 ? 0 : q == 1 ? live - 1 : pick(rng);
        const int e = exp_[i];
        if (e < 0 || e >= c.E || i < bounds[e] || i >= bounds[e + 1]) return fail("a row outside its expert's bounds");
        const uint8_t* blob = ex.host.data() + (size_t) e * ex.stride;
        std::vector<float> a(c.H);
        for (int k = 0; k < c.H; ++k) a[k] = f32_from_f16(h16(x[(size_t) tok[i] * c.H + k]));
        for (int col = 0; col < 2 * c.F; ++col) {
            double sum = 0, mag = 0;
            for (int k = 0; k < c.H; ++k) {
                const double t = (double) a[k] * w_at(blob, c.H, col, k);
                sum += t;
                mag += std::fabs(t);
            }
            const double err = std::fabs(gu[(size_t) i * 2 * c.F + col] - sum) / (mag + 1e-30);
            worst_gu = std::max(worst_gu, err);
            if (err > 1e-4) {
                std::printf("gate/up row %d col %d: %.9g vs %.9g (|sum| %.3g)\n", i, col, gu[(size_t) i * 2 * c.F + col], sum, mag);
                return fail("gate/up against the reference");
            }
        }
        float tail[4];
        std::memcpy(tail, blob + ex.tail, sizeof tail);
        for (int f = 0; f < c.F; ++f) {
            const float g = gu[(size_t) i * 2 * c.F + f] * tail[0], u = gu[(size_t) i * 2 * c.F + c.F + f] * tail[1];
            const uint16_t ref = h16(swiglu_ref(c, g, u));
            const int dif = std::abs((int) (int16_t) ref - (int) (int16_t) hh[(size_t) i * c.F + f]);
            worst_h = std::max(worst_h, dif);
            if (dif > 2) {
                std::printf("swiglu row %d col %d: %04x vs %04x\n", i, f, hh[(size_t) i * c.F + f], ref);
                return fail("the SwiGLU against the reference");
            }
        }
        for (int col = 0; col < c.H; ++col) {
            double sum = 0, mag = 0;
            for (int k = 0; k < c.F; ++k) {
                const double t = (double) f32_from_f16(hh[(size_t) i * c.F + k]) * w_at(blob + ex.w_down, c.F, col, k);
                sum += t;
                mag += std::fabs(t);
            }
            sum *= tail[2];
            mag *= tail[2];
            const float got = y[(size_t) dst[i] * c.H + col];
            const double err = std::fabs(got - sum) / (mag + 1e-30);
            worst_y = std::max(worst_y, err);
            if (err > 1e-4) {
                std::printf("down row %d (pair %d) col %d: %.9g vs %.9g (|sum| %.3g)\n", i, dst[i], col, got, sum, mag);
                return fail("down against the reference");
            }
        }
    }
    std::printf("reference: 48 rows; gate/up worst %.2e of the |terms| sum, SwiGLU worst %d FP16 steps, down worst %.2e\n",
                worst_gu, worst_h, worst_y);

    // 4: the pairs left out
    if (live < P) {
        size_t untouched_h = 0;
        int untouched_y = 0;
        for (size_t v = (size_t) live * c.F; v < (size_t) P * c.F; ++v) {
            if (hh[v] != 0x7B7B) return fail("a SwiGLU row past the sort's last bound was written");
            ++untouched_h;
        }
        uint32_t pattern;
        std::memset(&pattern, 0x7B, 4);
        for (int q = 0; q < P; ++q) {
            if (idx[q] >= 0) continue;
            for (int col = 0; col < c.H; ++col) {
                uint32_t bits;
                std::memcpy(&bits, &y[(size_t) q * c.H + col], 4);
                if (bits != pattern) return fail("a down row of a pair left out was written");
            }
            ++untouched_y;
        }
        std::printf("the %d pairs left out: %zu SwiGLU values past the last bound and %d down rows not written\n", P - live,
                    untouched_h, untouched_y);
    }
    // 5: two runs, pair by pair
    {
        std::vector<int> row1(P, -1), row2(P, -1);
        for (int i = 0; i < live; ++i) {
            row1[dst1[i]] = i;
            row2[dst[i]] = i;
        }
        int moved = 0;
        for (int q = 0; q < P; ++q) {
            if (row1[q] < 0 || row2[q] < 0) {
                if (row1[q] != row2[q] || idx[q] >= 0) return fail("a pair in one run's sort and not the other's");
                continue;
            }
            moved += row1[q] != row2[q];
            if (std::memcmp(&gu1[(size_t) row1[q] * 2 * c.F], &gu[(size_t) row2[q] * 2 * c.F], (size_t) 2 * c.F * 4) != 0) {
                std::printf("pair %d: gate/up differs between two runs\n", q);
                return fail("two runs of the chunk");
            }
        }
        if (std::memcmp(y1.data(), y.data(), y.size() * 4) != 0) return fail("two runs of the chunk (down)");
        std::printf("two runs of the chunk: the same bits pair by pair (%d of %d pairs at another grouped row)\n", moved, live);
    }

    // 5: "C": one activation row among m rows of one expert, at three places (Inkling's: read through a_rows, reversed)
    {
        const int e = 17;
        std::vector<uint16_t> row(c.H);
        for (int k = 0; k < c.H; ++k) row[k] = h16(x[(size_t) 5 * c.H + k]);
        std::vector<float> ref_gu, ref_y;
        const int counts[] = {1, 2, 37, 63, 64, 65, 129, 299};
        int checked = 0;
        for (int m : counts) {
            const int places[] = {0, m / 2, m - 1};
            for (int pl : places) {
                std::vector<uint16_t> a((size_t) m * c.H);
                for (auto& v : a) v = h16(nd(rng));
                const int src = c.inkling ? m - 1 - pl : pl;   // the activation row the place reads
                std::copy(row.begin(), row.end(), a.begin() + (size_t) src * c.H);
                uint16_t* d_a = dev<uint16_t>(a.size());
                up(d_a, a);
                std::vector<int32_t> b = {0, m};
                int32_t* d_b = dev<int32_t>(2);
                up(d_b, b);
                hg::Tile* d_t = dev<hg::Tile>((size_t) hg::max_tiles(m, 1));
                int32_t* d_r = nullptr;
                if (c.inkling) {
                    std::vector<int32_t> r(m);
                    for (int i = 0; i < m; ++i) r[i] = m - 1 - i;
                    d_r = dev<int32_t>(m);
                    up(d_r, r);
                }
                hg::plan(d_b, 1, d_t, hg::max_tiles(m, 1), s);
                float* d_g = dev<float>((size_t) m * 2 * c.F);
                hg::Product p;
                p.a16 = d_a;
                p.lda = c.H;
                p.a_rows = d_r;
                p.base = ex.d + (size_t) e * ex.stride;
                p.expert_bytes = ex.stride;
                p.w_rows = 2 * c.F;
                p.w_cols = c.H;
                p.tiles = d_t;
                p.max_tiles = hg::max_tiles(m, 1);
                p.y = d_g;
                p.ldy = 2 * c.F;
                hg::run(p, s);
                // the down product reads the same row's first F values as its FP16 input
                float* d_o = dev<float>((size_t) m * c.H);
                hg::Product d = p;
                d.lda = c.H;   // row src's first F values of the same buffer
                d.w_off = ex.w_down;
                d.w_rows = c.H;
                d.w_cols = c.F;
                d.y = d_o;
                d.ldy = c.H;
                d.tail_off = ex.tail;
                d.tail_m = 2;
                hg::run(d, s);
                ck(cudaDeviceSynchronize(), "rule C");
                const auto g_all = down(d_g, (size_t) m * 2 * c.F);
                const auto o_all = down(d_o, (size_t) m * c.H);
                std::vector<float> g(g_all.begin() + (size_t) pl * 2 * c.F, g_all.begin() + (size_t) (pl + 1) * 2 * c.F);
                std::vector<float> o(o_all.begin() + (size_t) pl * c.H, o_all.begin() + (size_t) (pl + 1) * c.H);
                if (ref_gu.empty()) {
                    ref_gu = g;
                    ref_y = o;
                } else if (std::memcmp(g.data(), ref_gu.data(), g.size() * 4) != 0 || std::memcmp(o.data(), ref_y.data(), o.size() * 4) != 0) {
                    std::printf("rule C: the row among %d rows at %d differs from the row alone\n", m, pl);
                    return fail("rule C");
                }
                ++checked;
            }
        }
        std::printf("rule C: the same bits in %d placements (1 to 299 rows of its expert, start, middle, end), both products\n", checked);
    }

    // 6: timing, a full chunk: the FP16 products against the grouped MMQ products, the same rows and experts
    {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "event");
        ck(cudaEventCreate(&b), "event");
        const double flop = 2.0 * live * (2.0 * c.F * c.H + (double) c.H * c.F);
        const int reps = 5;
        fp16_chunk();
        ck(cudaEventRecord(a, s), "record");
        for (int r = 0; r < reps; ++r) fp16_chunk();
        ck(cudaEventRecord(b, s), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms_f16 = 0;
        ck(cudaEventElapsedTime(&ms_f16, a, b), "elapsed");
        ms_f16 /= reps;
        std::printf("FP16 chunk (sort, plan, FP16 rows, gate/up, SwiGLU, down): %.2f ms, %.1f TFLOPS\n", ms_f16, flop / ms_f16 * 1e-9);
        if (!c.gelu && mmq::built() && mmq::supported(kNvfp4) && mmq::fits(kNvfp4, 2 * c.F) && mmq::fits(kNvfp4, c.H)) {
            mmq::load(kNvfp4, 2 * c.F);
            mmq::load(kNvfp4, c.H);
            mmq::Context ctx;
            void* mx = dev<uint8_t>(std::max(mmq::q8_bytes(P, c.H), mmq::q8_bytes(P, c.F)));
            int32_t* ident = dev<int32_t>(P);
            mmq::iota(ident, P, s);
            float* h32 = dev<float>((size_t) P * c.F);
            auto mmq_chunk = [&]() {
                sort();
                mmq::quantize(d_x, d_tok, mx, kNvfp4, c.H, c.H, P, s);
                mmq::Product p;
                p.w = ex.d;
                p.type = kNvfp4;
                p.w_rows = 2 * c.F;
                p.w_cols = c.H;
                p.expert_bytes = ex.stride;
                p.n = c.E;
                p.xq = mx;
                p.bounds = d_bounds;
                p.ids = ident;
                p.total_rows = P;
                p.max_rows = c.T;
                p.opt_rows = (P + c.E - 1) / c.E;
                p.dst = d_gu;
                p.ld_dst = 2 * c.F;
                ctx.run(p, s);
                mmq::SwigluForm form;
                form.gate_softcap = c.cap_g;
                form.up_softcap = c.cap_u;
                form.row_expert = d_exp;
                form.tail_stride = ex.stride;
                mmq::swiglu(d_gu, h32, P, c.F, false, s, (const float*) (ex.d + ex.tail), nullptr, 0, form);
                mmq::quantize(h32, nullptr, mx, kNvfp4, c.F, c.F, P, s);
                mmq::Product d = p;
                d.w = ex.d + ex.w_down;
                d.w_rows = c.H;
                d.w_cols = c.F;
                d.ids = d_dst;
                d.dst = d_y;
                d.ld_dst = c.H;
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
            std::printf("MMQ chunk (sort, quantize, gate/up, SwiGLU, quantize, down): %.2f ms, %.1f TFLOPS\n", ms_mmq,
                        flop / ms_mmq * 1e-9);
            std::printf("FP16 / MMQ: x%.2f\n", ms_mmq / ms_f16);
        } else {
            std::printf("MMQ: %s: no comparison\n", c.gelu ? "no GELU form" : "not in this build or no tile on this card");
        }
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    ck(cudaDeviceSynchronize(), "the case's end");
    free_all();
    return 0;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 rng(20261202);
    const Case cases[] = {
        {"Qwen3.6-35B-A3B", 2048, 512, 256, 8, 4096, 0.0f, 0.0f, false},
        {"Inkling 2 Mini", 2304, 1152, 128, 8, 4096, 4.0f, 25.0f, true},
        {"Gemma 4 26B A4B", 2816, 704, 128, 8, 2048, 0.0f, 0.0f, true, true},
    };
    for (const Case& c : cases)
        if (run_case(c, rng) != 0) return 1;
    std::printf("RESULT: the FP16 expert products match the reference and keep a row's bits (rule C)\n");
    return 0;
}
