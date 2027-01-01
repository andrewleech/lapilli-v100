// tests/kernels/cpu/iq_avx1_test.cpp - the AVX1 i-quant expert rows: the rows against a plain double-precision
// reference, token-count independence, and the AVX1 Q8_K quantizer byte for byte against ggml's.
//
//     build/iq_avx1_test [--bench]
//
// Gate/up rows (`iq128_gu_rows`) and plain dot rows (`iq128_rows`) of IQ3_XXS (18), IQ3_S (21), IQ2_S (22) and
// IQ4_XS (23), and the down rows (`iq128_down_rows`) of IQ4_NL (20) and Q2_0 (42), at the model's row geometry,
// 1 to 8 tokens, on random weights, on weights pinned to their extreme codes and on weights pinned to zero, with
// random and with saturating activations.  Checks: (1) every row against a plain double-precision reference (the
// weights and the activation dequantized, the products summed in double), whose error is reported; (2) a token's
// rows do not depend on how many tokens share the call, bit for bit; (3) row ranges of any length and start give the
// bits of the full range.  The Q8_K quantizer (`q8k_quant_avx1`) must equal ggml's `quantize_row_q8_K_ref` byte for
// byte, over rows of random, scaled, sparse and degenerate values, and both activation quantizers through
// `native_quant_act` (Q8_K) and `native_quant_h` (Q8_0) must equal their references.
//
// The kernels are compiled for SSE4.2 + AVX, so this runs on any CPU with AVX: on an AVX2 machine it checks the
// older-CPU path exactly as an AVX-only machine runs it.
// `--bench [--mb N] [--nt 1,2,4]` streams N MB of expert blobs (more than any L3, as in decode) and gives, per
// format and token count, the AVX1 table's per-token vec_dot beside the multi-token kernel: ms per expert and GB/s.
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/iq_avx1.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

extern "C" const struct ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx1(enum ggml_type type);
extern "C" void quantize_row_q8_K_ref(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);
extern "C" void quantize_row_q8_0_ref(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);

namespace {

constexpr int H = cpu::H, FF = cpu::FF, MAXT = cpu::MAXT;

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Random bytes with a valid small fp16 scale at the start of every block; mode 1 pins every code to its extreme,
// mode 2 to zero.
void fill(std::vector<uint8_t>& v, int type, uint64_t seed, int mode) {
    std::mt19937_64 rng(seed);
    for (size_t i = 0; i + 8 <= v.size(); i += 8) {
        const uint64_t x = mode == 1 ? ~0ull : mode == 2 ? 0ull : rng();
        std::memcpy(v.data() + i, &x, 8);
    }
    const size_t bs = ggml_type_size((ggml_type) type);
    for (size_t b = 0; b + bs <= v.size(); b += bs) {
        const uint16_t d = (uint16_t) (0x2800 + (rng() & 0xff));
        std::memcpy(&v[b], &d, 2);
    }
}

struct Stats {
    double max_abs = 0, max_rel = 0, sum_diff = 0, sum_ref = 0;
    void add(double got, double want) {
        const double d = std::fabs(got - want);
        max_abs = std::max(max_abs, d);
        max_rel = std::max(max_rel, d / std::max(1e-3, std::fabs(want)));
        sum_diff += d;
        sum_ref += std::fabs(want);
    }
    // the aggregate error: a row whose reference value is near zero (cancelling terms) has no meaningful
    // per-value relative error, so the bar is sum|diff| / sum|ref|, as in iq_avx1_parity
    double rel() const { return sum_diff / (sum_ref + 1e-30); }
};

// block_q8_K: float d, int8 qs[256], int16 bsums[16]  (ggml has no to_float for Q8_K)
void dequant_q8_K(const uint8_t* p, float* y, int n) {
    for (int b = 0; b < n / 256; ++b, p += 292) {
        float d;
        std::memcpy(&d, p, 4);
        for (int i = 0; i < 256; ++i) *y++ = d * (float) (int8_t) p[4 + i];
    }
}

void dequant_row(const uint8_t* row, int type, float* w, int n) {
    const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) type);
    tr->to_float(row, w, n);
}

struct Case {
    int gu, dn;
    const char* name;
};
const Case kCases[] = {
    {18, 20, "iq3_xxs/iq4_nl"}, {21, 20, "iq3_s/iq4_nl"}, {22, 20, "iq2_s/iq4_nl"}, {23, 20, "iq4_xs/iq4_nl"},
    {18, 42, "iq3_xxs/q2_0"},   {21, 42, "iq3_s/q2_0"},   {22, 42, "iq2_s/q2_0"},   {23, 42, "iq4_xs/q2_0"},
};

// -------------------------------------------------------------------------------------------- rows vs the reference

// The rows of every case against the double reference, and each token's rows against its own single-token call.
int check_rows() {
    int bad = 0;
    for (const Case& c : kCases) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(c.gu, c.dn, H, FF, f, err)) { std::printf("native_fmt(%d, %d): %s\n", c.gu, c.dn, err.c_str()); return 1; }
        if (f.gu_act != GGML_TYPE_Q8_K || f.d_act != GGML_TYPE_Q8_0) {
            std::printf("  %s: activations %d/%d, expected Q8_K/Q8_0\n", c.name, f.gu_act, f.d_act);
            return 1;
        }
        Stats gu_st, d_st, dr_st;
        long long tok_diff = 0, range_diff = 0;
        std::mt19937 rng(11 + (unsigned) c.gu * 100 + (unsigned) c.dn);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (int mode = 0; mode < 3; ++mode) {   // random codes, extreme codes, zero codes
            std::vector<uint8_t> blob(f.bytes);
            fill(blob, c.gu, 100 + (uint64_t) c.gu * 7 + (uint64_t) c.dn * 131 + (uint64_t) mode, mode);
            {
                // the down rows get their own fill (a different type)
                std::vector<uint8_t> dn_blob(f.d_row * (size_t) H);
                fill(dn_blob, c.dn, 900 + (uint64_t) mode, mode);
                std::memcpy(blob.data() + f.down_off, dn_blob.data(), dn_blob.size());
            }
            std::vector<std::vector<uint8_t>> act(MAXT, std::vector<uint8_t>(cpu::kNativeActBytes));
            std::vector<std::vector<uint8_t>> hq(MAXT, std::vector<uint8_t>(cpu::kNativeHBytes));
            std::vector<std::vector<float>> actf(MAXT, std::vector<float>(H)), hf(MAXT, std::vector<float>(FF));
            std::vector<float> x(H), h(FF);
            for (int t = 0; t < MAXT; ++t) {
                for (auto& v : x) v = (mode == 2) ? ((rng() & 1) ? 1.f : -1.f) : nd(rng);
                for (auto& v : h) v = (mode == 2) ? ((rng() & 1) ? 1.f : -1.f) : nd(rng);
                cpu::native_quant_act(f, x.data(), act[(size_t) t].data());
                cpu::native_quant_h(f, h.data(), hq[(size_t) t].data());
                dequant_q8_K(act[(size_t) t].data(), actf[(size_t) t].data(), H);
                dequant_row(hq[(size_t) t].data(), GGML_TYPE_Q8_0, hf[(size_t) t].data(), FF);
            }
            // the reference rows (dequantize the weights once, then sum in double)
            std::vector<std::vector<float>> ff_ref(MAXT, std::vector<float>(FF)), dn_ref(MAXT, std::vector<float>(H));
            std::vector<std::vector<float>> dot_ref(MAXT, std::vector<float>(FF));
            for (int t = 0; t < MAXT; ++t) {
                for (int r = 0; r < FF; ++r) {
                    std::vector<float> gw(H), uw(H);
                    dequant_row(blob.data() + (size_t) r * f.gu_row, c.gu, gw.data(), H);
                    dequant_row(blob.data() + f.up_off + (size_t) r * f.up_row, c.gu, uw.data(), H);
                    double g = 0, u = 0;
                    for (int i = 0; i < H; ++i) {
                        const double a = (double) actf[(size_t) t][(size_t) i];
                        g += (double) gw[(size_t) i] * a;
                        u += (double) uw[(size_t) i] * a;
                    }
                    dot_ref[(size_t) t][(size_t) r] = (float) g;
                    ff_ref[(size_t) t][(size_t) r] = (float) ((g / (1.0 + std::exp(-g))) * u);
                }
                for (int r = 0; r < H; ++r) {
                    std::vector<float> dw(FF);
                    dequant_row(blob.data() + f.down_off + (size_t) r * f.d_row, c.dn, dw.data(), FF);
                    double s = 0;
                    for (int i = 0; i < FF; ++i) s += (double) dw[(size_t) i] * (double) hf[(size_t) t][(size_t) i];
                    dn_ref[(size_t) t][(size_t) r] = (float) s;
                }
            }
            // 1 to MAXT tokens: every token's rows against the reference and against its own single-token call
            std::vector<std::vector<float>> ff1(MAXT, std::vector<float>(FF)), dn1(MAXT, std::vector<float>(H)),
                dr1(MAXT, std::vector<float>(FF));
            for (int t = 0; t < MAXT; ++t) {
                const void* a1[1] = { act[(size_t) t].data() };
                const void* h1[1] = { hq[(size_t) t].data() };
                float* g1[1] = { ff1[(size_t) t].data() };
                float* o1[1] = { dn1[(size_t) t].data() };
                float* p1[1] = { dr1[(size_t) t].data() };
                cpu::iq128_gu_rows(c.gu, blob.data(), f.gu_row, f.up_off, H, a1, 1, g1, 0, FF);
                cpu::iq128_rows(c.gu, blob.data(), f.gu_row, H, a1, 1, p1, 0, FF);
                cpu::iq128_down_rows(c.dn, blob.data() + f.down_off, f.d_row, FF, h1, 1, o1, 0, H);
            }
            for (int nt = 1; nt <= MAXT; ++nt) {
                const void* ap[MAXT];
                const void* hp[MAXT];
                std::vector<std::vector<float>> ff(nt, std::vector<float>(FF)), dn(nt, std::vector<float>(H)),
                    dr(nt, std::vector<float>(FF));
                float *fp[MAXT], *op[MAXT], *dp[MAXT];
                for (int t = 0; t < nt; ++t) {
                    ap[t] = act[(size_t) t].data();
                    hp[t] = hq[(size_t) t].data();
                    fp[t] = ff[(size_t) t].data();
                    op[t] = dn[(size_t) t].data();
                    dp[t] = dr[(size_t) t].data();
                }
                cpu::iq128_gu_rows(c.gu, blob.data(), f.gu_row, f.up_off, H, ap, nt, fp, 0, FF);
                cpu::iq128_rows(c.gu, blob.data(), f.gu_row, H, ap, nt, dp, 0, FF);
                cpu::iq128_down_rows(c.dn, blob.data() + f.down_off, f.d_row, FF, hp, nt, op, 0, H);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < FF; ++r) {
                        gu_st.add(ff[(size_t) t][(size_t) r], ff_ref[(size_t) t][(size_t) r]);
                        dr_st.add(dr[(size_t) t][(size_t) r], dot_ref[(size_t) t][(size_t) r]);
                    }
                    for (int r = 0; r < H; ++r) d_st.add(dn[(size_t) t][(size_t) r], dn_ref[(size_t) t][(size_t) r]);
                    // a token's rows round the same alone as in a group
                    tok_diff += (long long) (std::memcmp(ff[(size_t) t].data(), ff1[(size_t) t].data(), FF * 4) != 0);
                    tok_diff += (long long) (std::memcmp(dn[(size_t) t].data(), dn1[(size_t) t].data(), H * 4) != 0);
                    tok_diff += (long long) (std::memcmp(dr[(size_t) t].data(), dr1[(size_t) t].data(), FF * 4) != 0);
                }
                // row ranges of any length and start give the bits of the full range
                if (nt == MAXT) {
                    std::vector<std::vector<float>> part(nt, std::vector<float>(FF, 0.f));
                    float* pp[MAXT];
                    for (int t = 0; t < nt; ++t) pp[t] = part[(size_t) t].data();
                    for (int r = 0; r < FF;) {
                        const int r1 = std::min(FF, r + 1 + (r * 7 + nt) % 13);
                        cpu::iq128_gu_rows(c.gu, blob.data(), f.gu_row, f.up_off, H, ap, nt, pp, r, r1);
                        r = r1;
                    }
                    for (int t = 0; t < nt; ++t)
                        range_diff += (long long) (std::memcmp(part[(size_t) t].data(), ff[(size_t) t].data(), FF * 4) != 0);
                }
            }
        }
        std::printf("  %-16s gu: agg rel %.3g max abs %.3g | dot rows: agg rel %.3g max abs %.3g | down: agg rel %.3g "
                    "max abs %.3g | token-count dependence %lld, row-range %lld\n",
                    c.name, gu_st.rel(), gu_st.max_abs, dr_st.rel(), dr_st.max_abs, d_st.rel(), d_st.max_abs, tok_diff,
                    range_diff);
        // the plain sums must match the double reference closely; the gate/up rows carry silu, which amplifies the
        // accumulation's rounding, so they get a looser bar
        if (gu_st.rel() > 1e-5) { std::printf("    REFERENCE ERROR too large for %s (gate/up rows)\n", c.name); ++bad; }
        if (dr_st.rel() > 1e-5) { std::printf("    REFERENCE ERROR too large for %s (dot rows)\n", c.name); ++bad; }
        if (d_st.rel() > 1e-5) { std::printf("    REFERENCE ERROR too large for %s (down rows)\n", c.name); ++bad; }
        bad += tok_diff != 0;
        bad += range_diff != 0;
    }
    return bad;
}

// --------------------------------------------------------------------------------------------- the Q8_K quantizer

std::vector<std::vector<float>> q8k_cases(int n) {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-100.f, 100.f);
    std::vector<std::vector<float>> c;
    auto add = [&](auto fill) {
        std::vector<float> x((size_t) n);
        for (int j = 0; j < n; ++j) x[(size_t) j] = fill(j);
        c.push_back(std::move(x));
    };
    add([&](int) { return nd(rng); });
    add([&](int) { return nd(rng) * 1e-3f; });
    add([&](int) { return nd(rng) * 1e4f; });
    add([&](int) { return ud(rng); });
    add([&](int) { return 0.f; });                                        // every block zero
    add([&](int j) { return (j / 256) % 2 ? nd(rng) : 0.f; });            // zero blocks between random ones
    add([&](int j) { return j % 256 == 77 ? nd(rng) : 0.f; });            // one value per block
    add([&](int j) {                                                      // the largest magnitude twice, the
        const int k = j % 256;                                            // FIRST one's sign wins
        return k == 3 ? -5.f : k == 100 ? 5.f : nd(rng);
    });
    add([&](int j) {
        const int k = j % 256;
        return k == 3 ? 5.f : k == 100 ? -5.f : nd(rng);
    });
    add([&](int j) { return j % 256 == 9 ? 3e38f : nd(rng); });           // extremes beside ordinary values
    add([&](int j) { return j % 256 == 9 ? -3e38f : nd(rng) * 1e30f; });
    add([&](int) { return nd(rng) * 1e-40f; });                           // denormals
    add([&](int j) { return (float) ((j % 255) - 127) / 127.f; });        // the grid itself, and its ties
    add([&](int j) { return ((float) ((j * 37) % 509) - 254.f) / 508.f; });
    add([&](int j) { return j % 256 == 5 ? std::numeric_limits<float>::quiet_NaN() : nd(rng); });
    add([&](int j) { return j % 256 == 5 ? std::numeric_limits<float>::infinity() : nd(rng); });
    return c;
}

// Both outputs prefilled alike: a zero block leaves bsums unwritten in the reference, and so must the copy.
bool same_q8k(const char* tag, int n, int ci, const std::vector<float>& x) {
    const size_t bytes = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> ya(bytes, 0xAB), yb(bytes, 0xAB);
    quantize_row_q8_K_ref(x.data(), ya.data(), n);
    cpu::q8k_quant_avx1(x.data(), yb.data(), n);
    if (std::memcmp(ya.data(), yb.data(), bytes) == 0) return true;
    size_t at = 0;
    while (at < bytes && ya[at] == yb[at]) ++at;
    std::printf("  %s n=%d case %d: MISMATCH at byte %zu of %zu\n", tag, n, ci, at, bytes);
    return false;
}

const cpu::NativeFmt* g_fmt = nullptr;
void via_act(const float* x, void* y, int64_t) { cpu::native_quant_act(*g_fmt, x, y); }
void via_h(const float* x, void* y, int64_t) { cpu::native_quant_h(*g_fmt, x, y); }

bool same_bytes(const char* tag, int n, const std::vector<float>& x, void (*fn)(const float*, void*, int64_t),
                int type, void (*ref)(const float*, void*, int64_t)) {
    const size_t bytes = ggml_row_size((ggml_type) type, n);
    std::vector<uint8_t> ya(bytes, 0xAB), yb(bytes, 0xAB);
    ref(x.data(), ya.data(), n);
    fn(x.data(), yb.data(), n);
    if (std::memcmp(ya.data(), yb.data(), bytes) == 0) return true;
    std::printf("  %s n=%d: MISMATCH against the reference\n", tag, n);
    return false;
}

int check_q8k() {
    int bad = 0;
    for (const int n : {256, 512, 2560, 6144}) {
        const auto cs = q8k_cases(n);
        for (int ci = 0; ci < (int) cs.size(); ++ci) bad += !same_q8k("q8k_quant_avx1 vs reference", n, ci, cs[(size_t) ci]);
    }
    // the engine's entry points: an IQ3_S expert quantizes both of its activations (gate/up to Q8_K, down to Q8_0).
    // (Lapilli v0.8) Only where they dispatch to the AVX1 quantizers (AVX, no AVX2): on an AVX2 or AVX-512 CPU they run
    // upstream's quantizers, whose own parity is iq_avx2_test / iq_avx512_test, and which differ from the scalar references
    // on an all-denormal block and on an infinity (the same with GCC and MSVC).
    if (cpu::cpu_avx2_ok()) {
        std::printf("  native_quant_act / native_quant_h: not checked here (this CPU has AVX2: they run upstream's quantizers)\n");
        return bad;
    }
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(21, 20, H, FF, f, err)) { std::printf("native_fmt: %s\n", err.c_str()); return 1; }
    g_fmt = &f;
    for (const auto& x : q8k_cases(H)) bad += !same_bytes("native_quant_act", H, x, via_act, GGML_TYPE_Q8_K, quantize_row_q8_K_ref);
    for (const auto& x : q8k_cases(FF)) bad += !same_bytes("native_quant_h", FF, x, via_h, GGML_TYPE_Q8_0, quantize_row_q8_0_ref);
    return bad;
}

// ----------------------------------------------------------------------------------------------------- the bench

// ms per expert and GB/s: the weights stream from DRAM as in decode, the AVX1 table's per-token vec_dot (what a
// layer takes without the multi-token rung) beside the multi-token kernel.
void run_bench(int mb, const std::vector<int>& nts) {
    for (const Case& c : kCases) {
        cpu::NativeFmt f;
        std::string err;
        if (!cpu::native_fmt(c.gu, c.dn, H, FF, f, err)) continue;
        std::vector<uint8_t> one(f.bytes);
        fill(one, c.gu, 0xBEEF0000u + (uint64_t) c.gu, 0);
        {
            std::vector<uint8_t> dn(f.d_row * (size_t) H);
            fill(dn, c.dn, 0xBEEF1111u, 0);
            std::memcpy(one.data() + f.down_off, dn.data(), dn.size());
        }
        const int nexp = std::max(1, (int) ((size_t) mb * 1024 * 1024 / f.bytes));
        std::vector<uint8_t> arena((size_t) nexp * f.bytes);
        for (int e = 0; e < nexp; ++e) std::memcpy(arena.data() + (size_t) e * f.bytes, one.data(), f.bytes);
        for (int e = 1; e < nexp; ++e) {   // vary the blocks so the run is not one blob repeated
            uint64_t s = 0xBEEF0000u + (uint64_t) e * 7919;
            for (size_t i = 0; i + 8 <= f.bytes; i += 128) {
                const uint64_t v = s += 0x9E3779B97F4A7C15ull;
                std::memcpy(arena.data() + (size_t) e * f.bytes + i, &v, 8);
            }
        }
        std::mt19937 rng(5);
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(H), h(FF);
        for (auto& v : x) v = nd(rng);
        for (auto& v : h) v = nd(rng);
        std::vector<uint8_t> act(cpu::kNativeActBytes), hq(cpu::kNativeHBytes);
        cpu::native_quant_act(f, x.data(), act.data());
        cpu::native_quant_h(f, h.data(), hq.data());
        const ggml_type_traits_cpu* tgu = ggml_get_type_traits_cpu_avx1((ggml_type) c.gu);
        const ggml_type_traits_cpu* tdn = ggml_get_type_traits_cpu_avx1((ggml_type) c.dn);
        for (int nt : nts) {
            if (nt > MAXT) continue;
            const void* ap[MAXT];
            const void* hp[MAXT];
            float* fp[MAXT];
            float* op[MAXT];
            std::vector<std::vector<float>> ff(nt, std::vector<float>(FF)), out(nt, std::vector<float>(H));
            for (int t = 0; t < nt; ++t) { ap[t] = act.data(); hp[t] = hq.data(); fp[t] = ff[(size_t) t].data(); op[t] = out[(size_t) t].data(); }
            // the AVX1 table's per-token vec_dot for every row of every expert (the ggml fallback path)
            const double t0 = now_ms();
            for (int e = 0; e < nexp; ++e) {
                const uint8_t* b = arena.data() + (size_t) e * f.bytes;
                for (int r = 0; r < FF; ++r) {
                    float g = 0.f, u = 0.f;
                    for (int t = 0; t < nt; ++t) {
                        tgu->vec_dot(H, &g, 0, b + (size_t) r * f.gu_row, 0, ap[t], 0, 1);
                        tgu->vec_dot(H, &u, 0, b + f.up_off + (size_t) r * f.up_row, 0, ap[t], 0, 1);
                        ff[(size_t) t][(size_t) r] = (g / (1.f + std::exp(-g))) * u;
                    }
                }
                for (int r = 0; r < H; ++r)
                    for (int t = 0; t < nt; ++t) tdn->vec_dot(FF, &out[(size_t) t][(size_t) r], 0, b + f.down_off + (size_t) r * f.d_row, 0, hp[t], 0, 1);
            }
            const double ms_tok = now_ms() - t0;
            const double t1 = now_ms();
            for (int e = 0; e < nexp; ++e) {
                const uint8_t* b = arena.data() + (size_t) e * f.bytes;
                cpu::iq128_gu_rows(c.gu, b, f.gu_row, f.up_off, H, ap, nt, fp, 0, FF);
                cpu::iq128_down_rows(c.dn, b + f.down_off, f.d_row, FF, hp, nt, op, 0, H);
            }
            const double ms_iq = now_ms() - t1;
            // the weights a path must stream: the multi-token kernel reads the blob once, a per-token dot reads it
            // once per token
            const double mb = (double) nexp * (double) f.bytes / 1e6;
            std::printf("  %-16s nt=%d  per-token %8.3f ms/expert (%6.2f GB/s, %dx the weights)   iq128 %8.3f "
                        "ms/expert (%6.2f GB/s, 1x)   %.2fx\n",
                        c.name, nt, ms_tok / nexp, mb * (double) nt / ms_tok, nt, ms_iq / nexp, mb / ms_iq,
                        ms_tok / ms_iq);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    int mb = 128;
    std::vector<int> nts = {1, 2, 4};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") bench = true;
        else if (a == "--mb" && i + 1 < argc) mb = std::atoi(argv[++i]);
        else if (a == "--nt" && i + 1 < argc) {
            nts.clear();
            const char* p = argv[++i];
            while (*p) { nts.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p == ',') ++p; }
        } else {
            std::printf("usage: iq_avx1_test [--bench [--mb N] [--nt 1,2,4]]\n");
            return 2;
        }
    }
    if (!cpu::cpu_avx1_ok()) {
        std::printf("iq_avx1_test SKIPPED: this CPU lacks AVX\n");
        return 77;
    }
    if (!cpu::cpu_avx2_ok())
        std::printf("iq_avx1_test: %s, the AVX1 path as an AVX-only machine runs it\n", cpu::cpu_name().c_str());
    else
        std::printf("iq_avx1_test: %s (AVX2 present; checking the AVX1 path)\n", cpu::cpu_name().c_str());
    if (bench) { run_bench(mb, nts); return 0; }
    int bad = check_rows();
    bad += check_q8k();
    std::printf("iq_avx1_test: %s\n", bad ? "FAIL" : "PASS");
    return bad == 0 ? 0 : 1;
}
