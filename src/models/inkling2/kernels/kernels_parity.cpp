// src/models/inkling2/kernels/kernels_parity.cpp - the Inkling 2 kernels against plain CPU references (double accumulation)
// at the model's geometry: the block-residual mixes, the loop controllers' norm and blend, the attention preparation
// (short convolutions, clips, cache writes), the attention with its relative bias and sink over a window ring and a full
// cache (fp16, E4M3 and INT8 caches), the post-sublayer convolutions, the experts with the softcapped SwiGLU and their weighted sum, and the softcap;
// and the decode window's fused kernels against the references and the kernels they replace, their q8_1 blocks against a
// CPU rounding of their own fp32 rows. Every kernel is checked for a row's bits not depending on the rows beside it, and
// timed. Exit 77 without a GPU.
#include "basalt/kernels/expert_plan.hpp"   // (Lapilli) moe_plan, test_experts_minb
#include "kernels_parity_common.hpp"
#include "basalt/core/device_copy.hpp"
#include "../cpu_expert_drain.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "../../../../tests/volta_skip.hpp"

using namespace basalt::models::inkling2;
namespace bk = basalt::kernels;

namespace {

template <class T> std::vector<uint8_t> bytes_of(const std::vector<T>& v) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(v.data());
    return std::vector<uint8_t>(p, p + v.size() * sizeof(T));
}
// hadamard128_warp's arithmetic in fp64: lane l of the warp holds channels 4l..4l+3.
void hadamard128_ref(double* x) {
    double v[128];
    for (int l = 0; l < 32; ++l) {
        const double a0 = x[4 * l] + x[4 * l + 1], a1 = x[4 * l] - x[4 * l + 1];
        const double a2 = x[4 * l + 2] + x[4 * l + 3], a3 = x[4 * l + 2] - x[4 * l + 3];
        v[4 * l] = a0 + a2;
        v[4 * l + 2] = a0 - a2;
        v[4 * l + 1] = a1 + a3;
        v[4 * l + 3] = a1 - a3;
    }
    for (int off = 1; off < 32; off <<= 1) {
        double w[128];
        for (int l = 0; l < 32; ++l) {
            const bool hi = (l & off) != 0;
            for (int u = 0; u < 4; ++u) {
                const int d = 4 * l + u;
                const double other = v[4 * (l ^ off) + u];
                w[d] = hi ? other - v[d] : v[d] + other;
            }
        }
        std::memcpy(v, w, sizeof v);
    }
    constexpr double inv = 0.08838834764831845;   // 1 / sqrt(128)
    for (int d = 0; d < 128; ++d) x[d] = v[d] * inv;
}
// The values row `i` of a cache in format kv holds.
void get_row(Kv kv, const uint8_t* rows, size_t i, double* out) {
    const uint8_t* r = rows + i * kv_bytes(kv);
    for (int d = 0; d < kHeadDim; ++d) {
        if (kv == kNvfp4) {
            const uint32_t q = d % 2 == 0 ? r[d / 2] & 15u : r[d / 2] >> 4;
            out[d] = e2m1_value(q) * e4m3_value(r[kHeadDim / 2 + d / 16]);
        } else if (kv == kI8) {
            uint16_t sh;
            std::memcpy(&sh, r + kHeadDim + 2 * (d / 64), 2);
            out[d] = (double) (int8_t) r[d] * h2d(sh);
        } else if (kv == kE4M3) {
            __nv_fp8_e4m3 q;
            q.__x = r[d];
            out[d] = (double) (float) q;
        } else {
            uint16_t h;
            std::memcpy(&h, r + 2 * d, 2);
            out[d] = h2d(h);
        }
    }
}

// ---- block residuals ---------------------------------------------------------------------------------------------------

void test_mix() {
    for (int n_q : {1, 3, 4}) {
        const int R = 5, n = n_q == 4 ? 2 : 5;
        std::vector<std::vector<float>> st(n);
        std::vector<float*> ds(n);
        for (int i = 0; i < n; ++i) {
            st[i] = randn((size_t) R * E, 0.5f + 0.3f * i);
            ds[i] = dev(st[i]);
        }
        const std::vector<float> q = randn((size_t) n_q * E, 0.05f);
        float* dq = dev(q);
        float* out = zeros<float>((size_t) n_q * R * E);
        MixStates ms;
        for (int i = 0; i < n; ++i) ms.s[ms.n++] = ds[i];
        attnres_mix(ms, dq, n_q, R, 1e-6f, out, (int64_t) R * E, nullptr);
        std::vector<float> got = host(out, (size_t) n_q * R * E);
        std::vector<double> ref(got.size());
        for (int r = 0; r < R; ++r) {
            std::vector<double> inv(n);
            for (int i = 0; i < n; ++i) {
                double ss = 0;
                for (int c = 0; c < E; ++c) ss += (double) st[i][(size_t) r * E + c] * st[i][(size_t) r * E + c];
                inv[i] = 1.0 / std::sqrt(ss / E + 1e-6);
            }
            for (int j = 0; j < n_q; ++j) {
                std::vector<double> sc(n);
                double m = -1e300;
                for (int i = 0; i < n; ++i) {
                    double d = 0;
                    for (int c = 0; c < E; ++c) d += (double) q[(size_t) j * E + c] * st[i][(size_t) r * E + c];
                    sc[i] = d * inv[i] / std::sqrt((double) E);
                    m = std::max(m, sc[i]);
                }
                double den = 0;
                for (double& s : sc) den += (s = std::exp(s - m));
                for (int c = 0; c < E; ++c) {
                    double acc = 0;
                    for (int i = 0; i < n; ++i) acc += sc[i] / den * st[i][(size_t) r * E + c] * inv[i];
                    ref[((size_t) j * R + r) * E + c] = acc;
                }
            }
        }
        char name[64];
        std::snprintf(name, sizeof name, "attnres_mix (%d states, %d queries)", n, n_q);
        report(name, got, ref, 2e-6);
        MixStates one;   // row 3 alone
        for (int i = 0; i < n; ++i) one.s[one.n++] = ds[i] + 3 * E;
        float* out1 = zeros<float>((size_t) n_q * E);
        attnres_mix(one, dq, n_q, 1, 1e-6f, out1, E, nullptr);
        std::vector<float> g1 = host(out1, (size_t) n_q * E);
        bool same = true;
        for (int j = 0; j < n_q; ++j) same = same && !std::memcmp(&g1[(size_t) j * E], &got[((size_t) j * R + 3) * E], E * 4);
        std::printf("%-34s %s\n", "  a row alone", same ? "bitwise" : "FAIL");
        failures += !same;
        if (n_q == 1)
            std::printf("  %.1f us a call (1 row, %d states)\n", time_us([&] { attnres_mix(one, dq, 1, 1, 1e-6f, out1, E, nullptr); }), n);
    }
}

// ---- loop controllers --------------------------------------------------------------------------------------------------

void test_ctrl() {
    const int R = 3;
    const std::vector<float> a = randn((size_t) R * E, 0.7f), b = randn((size_t) R * E, 1.3f), gf = randn((size_t) R * 2 * E, 0.8f);
    float *da = dev(a), *db = dev(b), *dgf = dev(gf), *pair = zeros<float>((size_t) R * 2 * E), *out = zeros<float>((size_t) R * E);
    ctrl_pair_norm(da, db, R, pair, nullptr);
    ctrl_blend(da, db, dgf, R, out, nullptr);
    std::vector<float> gp = host(pair, (size_t) R * 2 * E), go = host(out, (size_t) R * E);
    std::vector<double> rp(gp.size()), ro(go.size());
    for (int r = 0; r < R; ++r) {
        double sa = 0, sb = 0;
        for (int c = 0; c < E; ++c) {
            sa += (double) a[(size_t) r * E + c] * a[(size_t) r * E + c];
            sb += (double) b[(size_t) r * E + c] * b[(size_t) r * E + c];
        }
        const double ia = 1 / std::sqrt(sa / E + 1e-6), ib = 1 / std::sqrt(sb / E + 1e-6);
        for (int c = 0; c < E; ++c) {
            rp[(size_t) r * 2 * E + c] = a[(size_t) r * E + c] * ia;
            rp[(size_t) r * 2 * E + E + c] = b[(size_t) r * E + c] * ib;
            const double g = tanhd(gf[(size_t) r * 2 * E + c]), f = tanhd(gf[(size_t) r * 2 * E + E + c]);
            ro[(size_t) r * E + c] = (1 - f) * a[(size_t) r * E + c] + g * b[(size_t) r * E + c];
        }
    }
    report("ctrl_pair_norm", gp, rp, 2e-6);
    report("ctrl_blend", go, ro, 2e-6);
}

void test_prepare() {
    for (bool full : {false, true}) {
        const int R = 3, p0 = full ? 9000 : 2;   // full: past the log scale's floor; a window row: near the start (zero history)
        const int64_t cap = full ? 9100 : kExtent + 8;
        std::vector<int> pos(R);
        for (int r = 0; r < R; ++r) pos[r] = p0 + r;
        const std::vector<float> yq = randn((size_t) R * kProjQ, 1.5f), yk = randn((size_t) R * kProjKV, 2.0f), yv = randn((size_t) R * kProjKV, 0.6f);
        const std::vector<float> kc = randn(1024 * kConv, 0.3f), vc = randn(1024 * kConv, 0.3f);
        const std::vector<float> qs = randn(kHeads * kHeadDim, 0.2f, 1.f), rs = randn(kHeads * kRel, 0.2f, 1.f);
        const std::vector<float> kr = randn((size_t) kConvRing * 1024, 2.0f), vr = randn((size_t) kConvRing * 1024, 0.6f);
        float *dyq = dev(yq), *dyk = dev(yk), *dyv = dev(yv), *dkc = dev(kc), *dvc = dev(vc), *dqs = dev(qs), *drs = dev(rs);
        float *dkr = dev(kr), *dvr = dev(vr);
        int* dpos = dev(pos);
        float *q = zeros<float>((size_t) R * kHeads * kHeadDim), *rr = zeros<float>((size_t) R * kHeads * kRel), *sink = zeros<float>((size_t) R * kHeads);
        AttnPrep a;
        a.yq = dyq; a.yk = dyk; a.yv = dyv; a.pos = dpos; a.full = full; a.k_conv = dkc; a.v_conv = dvc; a.q_scale = dqs; a.r_scale = drs;
        a.k_ring = dkr; a.v_ring = dvr; a.cap = cap; a.q = q; a.r = rr; a.sink = sink;
        // keys and values: the reference
        std::vector<double> rk, rv;
        for (int r = 0; r < R; ++r)
            for (int which = 0; which < 2; ++which) {
                const std::vector<float>& y = which ? yv : yk;
                const std::vector<float>& taps = which ? vc : kc;
                const std::vector<float>& ring = which ? vr : kr;
                for (int h = 0; h < kKvHeads; ++h) {
                    std::vector<double> val(kHeadDim);
                    double ss = 0;
                    for (int d = 0; d < kHeadDim; ++d) {
                        const int c = h * kHeadDim + d;
                        double acc = 0;
                        for (int j = 0; j < kConv; ++j) {
                            double t = taps[(size_t) c * kConv + (kConv - 1 - j)];
                            if (full) t += y[(size_t) r * kProjKV + kOffTaps + h * kConv + j];
                            acc += t * conv_input(y, kProjKV, ring, 1024, pos, r, j, c);
                        }
                        val[d] = (acc + y[(size_t) r * kProjKV + c]) / std::sqrt(full ? 9.0 : 5.0);
                        ss += val[d] * val[d];
                    }
                    const double f = which == 0 ? std::min(22.627417 / (std::sqrt(ss) + 1e-6), 1.0) : 1.0 / std::sqrt(ss / kHeadDim + 1e-6);
                    for (int d = 0; d < kHeadDim; ++d) (which ? rv : rk).push_back(val[d] * f);
                }
            }
        // nvfp4 keys are stored Hadamard-rotated: the reference rows the cache check compares against, head row by head row
        std::vector<double> rk_rot = rk;
        for (size_t base = 0; base < rk_rot.size(); base += kHeadDim) hadamard128_ref(&rk_rot[base]);
        // each cache format from the same rings, into poisoned caches: the values its cells hold against the reference
        // (INT8: within half a step of its group's scale, and the row's padding written as zeros)
        for (const Kv kv : kAllKv) {
            const size_t kvb = (size_t) kKvHeads * cap * kv_bytes(kv);
            uint8_t *kcache = poisoned(kvb), *vcache = poisoned(kvb);
            basalt::core::device_copy(dkr, kr.data(), kr.size() * 4, cudaMemcpyHostToDevice);
            basalt::core::device_copy(dvr, vr.data(), vr.size() * 4, cudaMemcpyHostToDevice);
            a.k_cache = kcache; a.v_cache = vcache;
            kv_set(kv, a);
            attn_prepare(a, R, nullptr);
            cudaDeviceSynchronize();
            const std::vector<uint8_t> hk = host(kcache, kvb), hv = host(vcache, kvb);
            std::vector<float> gk, gv;
            bool pad = true;
            std::vector<double> row(kHeadDim);
            for (int r = 0; r < R; ++r)
                for (int which = 0; which < 2; ++which)
                    for (int h = 0; h < kKvHeads; ++h) {
                        const size_t cell = (size_t) (pos[r] % cap) * kKvHeads + h;
                        get_row(kv, (which ? hv : hk).data(), cell, row.data());
                        for (int d = 0; d < kHeadDim; ++d) (which ? gv : gk).push_back((float) row[d]);
                        for (size_t b = kv_pad_start(kv); (kv == kI8 || kv == kNvfp4) && b < kv_bytes(kv); ++b)
                            pad = pad && (which ? hv : hk)[cell * kv_bytes(kv) + b] == 0;
                    }
            const double tol = kv == kNvfp4 ? 2e-1 : kv == kI8 ? 4e-3 : kv == kE4M3 ? 7e-2 : 1e-3;
            char tag[64];
            std::snprintf(tag, sizeof tag, "attn_prepare keys (%s%s)", full ? "full" : "window", kv == kF16 ? ", fp16" : kv_tag(kv));
            report(tag, gk, kv == kNvfp4 ? rk_rot : rk, tol);
            std::snprintf(tag, sizeof tag, "attn_prepare values (%s%s)", full ? "full" : "window", kv == kF16 ? ", fp16" : kv_tag(kv));
            report(tag, gv, rv, tol);
            if (kv == kI8 || kv == kNvfp4) {
                std::printf("%-34s %s\n", kv == kNvfp4 ? "  NVFP4 rows' padding zeroed" : "  INT8 rows' padding zeroed", pad ? "ok" : "FAIL");
                failures += !pad;
            }
            // each format's queries as it leaves them: nvfp4's Hadamard-rotated, the others' unrotated
            {
                const std::vector<float> gqf = host(q, (size_t) R * kHeads * kHeadDim);
                std::vector<double> rqf(gqf.size());
                for (int r = 0; r < R; ++r) {
                    const double tau = full ? 1.0 + 0.1 * std::log(std::max((pos[r] + 1.0) / 8192.0, 1.0)) : 1.0;
                    for (int h = 0; h < kHeads; ++h) {
                        double ss = 0;
                        for (int d = 0; d < kHeadDim; ++d) {
                            const double v = (double) yq[(size_t) r * kProjQ + h * kHeadDim + d] * qs[h * kHeadDim + d];
                            ss += v * v;
                        }
                        const double f = std::min(22.627417 / (std::sqrt(ss) + 1e-6), 1.0) * tau;
                        for (int d = 0; d < kHeadDim; ++d)
                            rqf[((size_t) r * kHeads + h) * kHeadDim + d] = (double) yq[(size_t) r * kProjQ + h * kHeadDim + d] * qs[h * kHeadDim + d] * f;
                    }
                }
                if (kv == kNvfp4)
                    for (size_t base = 0; base < rqf.size(); base += kHeadDim) hadamard128_ref(&rqf[base]);
                std::snprintf(tag, sizeof tag, "attn_prepare queries%s", kv_tag(kv));
                report(tag, gqf, rqf, 2e-6);
            }
            if (!full) std::printf("  %.1f us a call (1 row%s)\n", time_us([&] { attn_prepare(a, 1, nullptr); }), kv_tag(kv));
            cudaFree(kcache);
            cudaFree(vcache);
        }
        // relative states and sinks (the queries are checked per format above: nvfp4 leaves them Hadamard-rotated)
        const std::vector<float> gr = host(rr, (size_t) R * kHeads * kRel), gs = host(sink, (size_t) R * kHeads);
        std::vector<double> rr2(gr.size()), rsk(gs.size());
        for (int r = 0; r < R; ++r) {
            const double tau = full ? 1.0 + 0.1 * std::log(std::max((pos[r] + 1.0) / 8192.0, 1.0)) : 1.0;
            for (int h = 0; h < kHeads; ++h) {
                double s2 = 0;
                for (int i = 0; i < kRel; ++i) {
                    const double v = (double) yq[(size_t) r * kProjQ + kOffR + h * kRel + i] * rs[h * kRel + i];
                    s2 += v * v;
                }
                const double fr = std::min(8.0 / (std::sqrt(s2) + 1e-6), 1.0) * tau;
                for (int i = 0; i < kRel; ++i)
                    rr2[((size_t) r * kHeads + h) * kRel + i] = (double) yq[(size_t) r * kProjQ + kOffR + h * kRel + i] * rs[h * kRel + i] * fr;
                rsk[(size_t) r * kHeads + h] = yq[(size_t) r * kProjQ + kOffSink + h];
            }
        }
        report("attn_prepare relative states", gr, rr2, 2e-6);
        report("attn_prepare sinks", gs, rsk, 0);
        // the rings took the window's inputs
        const std::vector<float> nkr = host(dkr, (size_t) kConvRing * 1024);
        bool ring_ok = true;
        for (int r = 0; r < R; ++r) ring_ok = ring_ok && !std::memcmp(&nkr[(size_t) (pos[r] % kConvRing) * 1024], &yk[(size_t) r * kProjKV], 1024 * 4);
        std::printf("%-34s %s\n", "  the key ring", ring_ok ? "ok" : "FAIL");
        failures += !ring_ok;
    }
}

// ---- attention ---------------------------------------------------------------------------------------------------------

void test_attention() {
    // a window ring, a full cache, a full cache of E4M3 codes, a full cache and a window ring of INT8 codes, a full cache
    // and a window ring of NVFP4 codes
    for (int mode = 0; mode < 7; ++mode) {
        const bool window = mode == 0 || mode == 4 || mode == 6;
        const Kv kv = mode == 2 ? kE4M3 : mode == 3 || mode == 4 ? kI8 : mode >= 5 ? kNvfp4 : kF16;
        // (Lapilli) the engine refuses --kv nvfp4 on a V100: a full visit's attention over it gives non-finite rows there
        if (mode == 5 && skip_on_volta("attention (full, 3k keys, NVFP4)")) continue;
        const int R = 4;
        const int p0 = window ? 2900 : 2995;
        const int64_t cap = window ? kExtent + 8 : 3000;
        std::vector<int> pos(R);
        for (int r = 0; r < R; ++r) pos[r] = p0 + r;
        std::vector<double> kd, vd;   // the cached values as the kernel reads them, [cell][kKvHeads][kHeadDim]
        std::vector<uint8_t> kb, vb;
        {
            const size_t rows = (size_t) kKvHeads * cap;
            kb.assign(rows * kv_bytes(kv), 0);
            vb.assign(rows * kv_bytes(kv), 0);
            kd.resize(rows * kHeadDim);
            vd.resize(rows * kHeadDim);
            const std::vector<float> ksrc = fixed_values(rows * kHeadDim, 0.6f, 0x21a48d3bu);
            const std::vector<float> vsrc = fixed_values(rows * kHeadDim, 1.0f, 0x7b51c2e9u);
            for (size_t i = 0; i < rows; ++i) {
                put_row(kv, &ksrc[i * kHeadDim], &kb[i * kv_bytes(kv)], &kd[i * kHeadDim]);
                put_row(kv, &vsrc[i * kHeadDim], &vb[i * kv_bytes(kv)], &vd[i * kHeadDim]);
            }
        }
        const std::vector<float> q = fixed_values((size_t) R * kHeads * kHeadDim, 0.8f, 0x44b13a97u);
        const std::vector<float> rs = fixed_values((size_t) R * kHeads * kRel, 1.0f, 0x2f9d08c5u);
        const std::vector<float> sink = fixed_values((size_t) R * kHeads, 2.0f, 0xd650a317u);
        const std::vector<float> table = fixed_values((size_t) kRel * kExtent, 0.3f, 0x94ce725bu);
        const std::vector<float> gate = fixed_values((size_t) R * kProjQ, 1.5f, 0xa17e4c03u);
        void* dk = dev(kb);
        void* dv = dev(vb);
        float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table), *out = zeros<float>((size_t) R * kHeads * kHeadDim);
        float* dgate = dev(gate);
        int* dpos = dev(pos);
        AttnArgs a;
        a.q = dq; a.r = drs; a.sink = dsink; a.rel_table = dt; a.pos = dpos; a.k_cache = dk; a.v_cache = dv; a.cap = cap;
        kv_set(kv, a);
        a.window = window ? kExtent : 0;
        const int64_t max_keys = window ? kExtent : p0 + R;
        void* scr = zeros<uint8_t>(attention_decode_scratch(R, 1 << 20));
        attention_decode(a, R, max_keys, scr, out, nullptr);
        const std::vector<float> got = host(out, (size_t) R * kHeads * kHeadDim);
        std::vector<double> ref(got.size());
        for (int r = 0; r < R; ++r)
            for (int h = 0; h < kHeads; ++h) {
                const int g = h / 3;
                const int lo = window ? std::max(0, pos[r] - kExtent + 1) : 0;
                std::vector<double> sc;
                double m = sink[(size_t) r * kHeads + h];
                for (int k = lo; k <= pos[r]; ++k) {
                    double d = 0;
                    for (int i = 0; i < kHeadDim; ++i) d += (double) q[((size_t) r * kHeads + h) * kHeadDim + i] * kd[((size_t) (k % cap) * kKvHeads + g) * kHeadDim + i];
                    d *= a.scale;
                    const int dist = pos[r] - k;
                    if (dist < kExtent)
                        for (int i = 0; i < kRel; ++i) d += (double) rs[((size_t) r * kHeads + h) * kRel + i] * table[(size_t) i * kExtent + dist];
                    sc.push_back(d);
                    m = std::max(m, d);
                }
                double den = std::exp(sink[(size_t) r * kHeads + h] - m);
                for (double& s : sc) den += (s = std::exp(s - m));
                for (int i = 0; i < kHeadDim; ++i) {
                    double acc = 0;
                    for (int k = lo; k <= pos[r]; ++k) acc += sc[(size_t) (k - lo)] * vd[((size_t) (k % cap) * kKvHeads + g) * kHeadDim + i];
                    ref[((size_t) r * kHeads + h) * kHeadDim + i] = acc / den;
                }
            }
        char tag[64];
        std::snprintf(tag, sizeof tag, "attention (%s%s)", window ? "window ring" : "full, 3k keys", kv_tag(kv));
        report(tag, got, ref, 2e-3);
        const uint64_t hash = print_hash("output", bytes_of(got));
        // Frozen outputs from the FP16/FP8 kernels on the fixed attention fixture.
        static constexpr uint64_t kBaseHashes[] = {0x72538aec1379b868ull, 0x59167d639fa4a77bull, 0x3460547e2a0576d1ull};
        static constexpr uint64_t kV100Hashes[] = {0x37a69c7be6281e30ull, 0xde59e213bef8dbb9ull, 0x8302535765d7601full};   // (Lapilli)
        if (mode < 3) {
            const bool baseline = frozen_bits_ok(hash, kBaseHashes[mode], kV100Hashes[mode], tag);
            std::printf("  previous FP16/FP8 baseline %s\n", baseline ? "matches" : "FAIL");
            failures += !baseline;
        }
        // row 2 alone, and under a launch bound of a million keys
        AttnArgs one = a;
        one.q = dq + 2 * kHeads * kHeadDim; one.r = drs + 2 * kHeads * kRel; one.sink = dsink + 2 * kHeads; one.pos = dpos + 2;
        float* out1 = zeros<float>((size_t) kHeads * kHeadDim);
        attention_decode(one, 1, max_keys, scr, out1, nullptr);
        std::vector<float> g1 = host(out1, (size_t) kHeads * kHeadDim);
        same_bits("  a row alone", g1.data(), &got[(size_t) 2 * kHeads * kHeadDim], g1.size() * 4);
        attention_decode(one, 1, 1 << 20, scr, out1, nullptr);
        g1 = host(out1, (size_t) kHeads * kHeadDim);
        same_bits("  any launch bound", g1.data(), &got[(size_t) 2 * kHeads * kHeadDim], g1.size() * 4);
        // gated, and as q8_1 blocks
        AttnArgs gq = a;
        gq.gate = dgate + kOffGate;
        gq.gate_ld = kProjQ;
        gq.q8 = zeros<uint8_t>((size_t) R * kHeads * kHeadDim / 32 * 36);
        float* outg = zeros<float>((size_t) R * kHeads * kHeadDim);
        attention_decode(gq, R, max_keys, scr, outg, nullptr);
        const std::vector<float> gg = host(outg, (size_t) R * kHeads * kHeadDim);
        std::vector<float> want(gg.size());
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < kHeads * kHeadDim; ++c) {
                const size_t i = (size_t) r * kHeads * kHeadDim + c;
                want[i] = got[i] * (1.f / (1.f + std::exp(-gate[(size_t) r * kProjQ + kOffGate + c])));
            }
        std::vector<double> wd(want.begin(), want.end());
        report("  gated", gg, wd, 1e-6);
        check_q8("  gated, its q8_1 blocks", gq.q8, gg, R, kHeads * kHeadDim);
        const double us = time_us([&] { attention_decode(one, 1, max_keys, scr, out1, nullptr); });
        const double keys = window ? kExtent : p0 + 3;
        std::printf("  %.1f us a call (1 row, %.0f keys: %.0f GB/s of K and V)\n", us, keys,
                    keys * kKvHeads * kv_bytes(kv) * 2 / us / 1e3);
        if (mode == 1) {   // a short context: the latency a decode token sees early on
            std::vector<int> p1 = {40};
            int* dp1 = dev(p1);
            AttnArgs s1 = one;
            s1.pos = dp1;
            std::printf("  %.1f us a call (1 row, 41 keys)\n", time_us([&] { attention_decode(s1, 1, 1024, scr, out1, nullptr); }));
        }
    }
}

// (Lapilli, V100) attn_rows_kernel: a decode window's rows of a full visit share each tile's loads. Against each row alone
// (attn_split_kernel): the fp32 output and the gated q8_1 blocks bitwise, for windows of 2 to 8 rows at a short context,
// mid-tile, across a slice-size step (every 8192 keys: two classes of rows in one block) and at 64K keys, fp16, E4M3 and
// INT8 caches; a row's bits under a larger launch bound; then a window's time at 64K keys against its rows one by one.
// On V100 the INT8 windows run the tensor-core decode kernel by default, bitwise the same as each row alone.
void test_attention_rows() {
    struct Case { int p0, R; };
    const Case cases[] = {{3, 2}, {40, 5}, {2995, 4}, {8189, 4}, {8190, 8}, {16380, 6}, {65530, 8}, {65532, 4},
                          {65531, 2}, {65531, 3}, {65531, 5}};
    uint64_t x = 0x9E3779B97F4A7C15ull;
    const auto next = [&x] {   // xorshift64*: the caches of 64K keys are 67M values a side
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        return x * 0x2545F4914F6CDD1Dull;
    };
    for (const Kv kv : {kF16, kE4M3, kI8})
        for (const Case& c : cases) {
            const int R = c.R, p0 = c.p0;
            const int64_t cap = p0 + R + 1;
            const size_t cells = (size_t) cap * kKvHeads * kHeadDim;
            // finite values of 2^-4 .. 4 with a random sign: fp16 codes, or E4M3 codes (exponent 3..8, never NaN)
            void *dk = nullptr, *dv = nullptr;
            if (kv == kI8) {
                dk = dev(kv_rows(kI8, (size_t) cap * kKvHeads, 0.3f));
                dv = dev(kv_rows(kI8, (size_t) cap * kKvHeads, 0.3f));
            } else if (kv == kE4M3) {
                std::vector<uint8_t> k8(cells), v8(cells);
                for (size_t i = 0; i < cells; ++i) {
                    const uint64_t r = next();
                    k8[i] = (uint8_t) (((r & 1) << 7) | ((3 + (r >> 1) % 6) << 3) | ((r >> 8) & 7));
                    v8[i] = (uint8_t) ((((r >> 16) & 1) << 7) | ((3 + (r >> 17) % 6) << 3) | ((r >> 24) & 7));
                }
                dk = dev(k8);
                dv = dev(v8);
            } else {
                std::vector<uint16_t> kh(cells), vh(cells);
                for (size_t i = 0; i < cells; ++i) {
                    const uint64_t r = next();
                    kh[i] = (uint16_t) (((r & 1) << 15) | ((11 + (r >> 1) % 6) << 10) | ((r >> 8) & 1023));
                    vh[i] = (uint16_t) ((((r >> 20) & 1) << 15) | ((11 + (r >> 21) % 6) << 10) | ((r >> 28) & 1023));
                }
                dk = dev(kh);
                dv = dev(vh);
            }
            std::vector<int> pos(R);
            for (int r = 0; r < R; ++r) pos[r] = p0 + r;
            const std::vector<float> q = randn((size_t) R * kHeads * kHeadDim, 0.3f), rs = randn((size_t) R * kHeads * kRel, 1.0f);
            const std::vector<float> sink = randn((size_t) R * kHeads, 2.0f), table = randn((size_t) kRel * kExtent, 0.3f);
            const std::vector<float> gate = randn((size_t) R * kProjQ, 1.5f);
            float *dq = dev(q), *drs = dev(rs), *dsink = dev(sink), *dt = dev(table), *dgate = dev(gate);
            int* dpos = dev(pos);
            const size_t row_f = (size_t) kHeads * kHeadDim, row_b = row_f / 32 * 36;
            AttnArgs a;
            a.q = dq; a.r = drs; a.sink = dsink; a.rel_table = dt; a.pos = dpos; a.k_cache = dk; a.v_cache = dv; a.cap = cap;
            kv_set(kv, a);
            a.window = 0;
            a.gate = dgate + kOffGate;
            a.gate_ld = kProjQ;
            a.q8 = zeros<uint8_t>(R * row_b);
            const int64_t max_keys = p0 + R;
            void* scr = zeros<uint8_t>(attention_decode_scratch(R, 1 << 20));
            float* out = zeros<float>(R * row_f);
            attention_decode(a, R, max_keys, scr, out, nullptr);
            const std::vector<float> got = host(out, R * row_f);
            const std::vector<uint8_t> got8 = host(static_cast<const uint8_t*>(a.q8), R * row_b);
            // each row alone
            std::vector<float> alone(R * row_f);
            std::vector<uint8_t> alone8(R * row_b);
            float* out1 = zeros<float>(row_f);
            AttnArgs one = a;
            one.q8 = zeros<uint8_t>(row_b);
            for (int r = 0; r < R; ++r) {
                one.q = dq + (size_t) r * row_f;
                one.r = drs + (size_t) r * kHeads * kRel;
                one.sink = dsink + (size_t) r * kHeads;
                one.pos = dpos + r;
                one.gate = dgate + (size_t) r * kProjQ + kOffGate;
                attention_decode(one, 1, max_keys, scr, out1, nullptr);
                cudaMemcpy(&alone[r * row_f], out1, row_f * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(&alone8[r * row_b], one.q8, row_b, cudaMemcpyDeviceToHost);
            }
            bool finite = true;
            for (float v : got) finite = finite && std::isfinite(v);
            char tag[96];
            std::snprintf(tag, sizeof tag, "attention rows (%s, %d rows at %d)", kv == kI8 ? "INT8" : kv == kE4M3 ? "E4M3" : "fp16", R, p0);
            same_bits(tag, alone.data(), got.data(), got.size() * 4);
            same_bits("  its q8_1 blocks", alone8.data(), got8.data(), got8.size());
            if (!finite) {
                std::printf("  FAIL: a value is not finite\n");
                ++failures;
            }
            if (c.p0 == 8190) {   // a launch bound of a million keys: more slices launched, the same bits
                float* outb = zeros<float>(R * row_f);
                attention_decode(a, R, 1 << 20, scr, outb, nullptr);
                const std::vector<float> gb = host(outb, R * row_f);
                same_bits("  any launch bound", gb.data(), got.data(), gb.size() * 4);
                cudaFree(outb);
            }
            if (p0 >= 65530) {
                attention_rows_mode(1);   // attn_split_kernel for every row, in one launch (its rows' blocks side by side)
                const double us_split = time_us([&] { attention_decode(a, R, max_keys, scr, out, nullptr); }, 20);
                attention_rows_mode(0);
                const double us = time_us([&] { attention_decode(a, R, max_keys, scr, out, nullptr); }, 20);
                const double us1 = time_us([&] {
                    for (int r = 0; r < R; ++r) {
                        one.q = dq + (size_t) r * row_f; one.r = drs + (size_t) r * kHeads * kRel; one.sink = dsink + (size_t) r * kHeads;
                        one.pos = dpos + r; one.gate = dgate + (size_t) r * kProjQ + kOffGate;
                        attention_decode(one, 1, max_keys, scr, out1, nullptr);
                    }
                }, 20);
                const double bytes = (double) max_keys * kKvHeads * kv_bytes(kv) * 2;
                std::printf("  %.1f us the window (%.0f GB/s of K and V read once); attn_split_kernel %.1f us in one launch, %.1f us"
                            " its rows one by one\n", us, bytes / us / 1e3, us_split, us1);
            }
            cudaFree(dk); cudaFree(dv); cudaFree(dq); cudaFree(drs); cudaFree(dsink); cudaFree(dt); cudaFree(dgate); cudaFree(dpos);
            cudaFree(a.q8); cudaFree(one.q8); cudaFree(scr); cudaFree(out); cudaFree(out1);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::printf("  FAIL: %s\n", cudaGetErrorString(e));
                ++failures;
            }
        }
}

// (Lapilli, V100) INT8 decode windows on the tensor cores: a row's attention output (the fp32 row, its gated q8_1 blocks and
// the slices' partials) must not depend on its window's row count, its place in the window, or the other conversations' rows
// of a batch window. Every row is first run alone (a window of one row), then in solo windows of 1 to 16 rows at several
// places, and in batch windows of 2 to 8 conversations (each with its own cache and key count, the segment table on the host
// and on the device).
std::vector<uint8_t> i8_cache(size_t head_rows, uint64_t seed) {   // random INT8 codes (-127..127) and fp16 scales of about 0.3 / 127
    std::vector<uint8_t> b(head_rows * kKvInt8RowBytes, 0);
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    const auto next = [&x] {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        return x * 0x2545F4914F6CDD1Dull;
    };
    for (size_t i = 0; i < head_rows; ++i) {
        uint8_t* r = &b[i * kKvInt8RowBytes];
        for (int d = 0; d < kHeadDim; d += 8) {
            const uint64_t v = next();
            for (int j = 0; j < 8; ++j) r[d + j] = (uint8_t) (int8_t) ((int) ((v >> (8 * j)) % 255) - 127);
        }
        for (int g = 0; g < 2; ++g) {
            const uint16_t h = f2h(0.0012f + 0.0024f * (float) (next() >> 40) * (1.f / 16777216.f));
            std::memcpy(r + kHeadDim + 2 * g, &h, 2);
        }
    }
    return b;
}

struct DecodeRows {   // what a decode call gives for its rows
    std::vector<float> out;
    std::vector<uint8_t> q8;
    std::vector<float> ml, acc;   // the slices' (m, l) and acc: [row][head][z]
};

struct DecodeBed {   // the rows' inputs [rows][...] and the call's buffers
    int rows = 0;
    float *q = nullptr, *r = nullptr, *sink = nullptr, *table = nullptr, *gate = nullptr;
    int* pos = nullptr;
    void* scr = nullptr;
    float* out = nullptr;
    uint8_t* q8 = nullptr;
    static constexpr size_t row_f = (size_t) kHeads * kHeadDim, row_b = row_f / 32 * 36;
    DecodeBed(const std::vector<int>& p) : rows((int) p.size()) {
        q = dev(randn((size_t) rows * row_f, 0.3f));
        r = dev(randn((size_t) rows * kHeads * kRel, 1.0f));
        sink = dev(randn((size_t) rows * kHeads, 2.0f));
        table = dev(randn((size_t) kRel * kExtent, 0.3f));
        gate = dev(randn((size_t) rows * kProjQ, 1.5f));
        pos = dev(p);
        scr = zeros<uint8_t>(attention_decode_scratch(rows, 1 << 20));
        out = zeros<float>((size_t) rows * row_f);
        q8 = zeros<uint8_t>((size_t) rows * row_b);
    }
    ~DecodeBed() {
        for (void* p : {(void*) q, (void*) r, (void*) sink, (void*) table, (void*) gate, (void*) pos, scr, (void*) out, (void*) q8}) cudaFree(p);
    }
    // the arguments of rows first .. first + n - 1 over the given caches
    AttnArgs args(int first, const void* k, const void* v, int64_t cap) const {
        AttnArgs a;
        a.q = q + (size_t) first * row_f; a.r = r + (size_t) first * kHeads * kRel; a.sink = sink + (size_t) first * kHeads;
        a.rel_table = table; a.pos = pos + first; a.k_cache = k; a.v_cache = v; a.cap = cap; a.int8 = true; a.window = 0;
        a.gate = gate + (size_t) first * kProjQ + kOffGate; a.gate_ld = kProjQ;
        a.q8 = q8;
        return a;
    }
    DecodeRows run(const AttnArgs& a, int n, int64_t max_keys) const {
        const int z = (int) std::min<int64_t>(kDecodeMaxSplits, std::max<int64_t>(1, (max_keys + kDecodeSpanUnit - 1) / kDecodeSpanUnit));
        cudaMemset(scr, 0, attention_decode_scratch(rows, 1 << 20));
        cudaMemset(q8, 0, (size_t) rows * row_b);
        attention_decode(a, n, max_keys, scr, out, nullptr);
        cudaDeviceSynchronize();
        DecodeRows d;
        d.out = host(out, (size_t) n * row_f);
        d.q8 = host(q8, (size_t) n * row_b);
        const float* ml = static_cast<const float*>(scr);
        d.ml = host(ml, (size_t) n * kHeads * z * 2);
        d.acc = host(ml + (size_t) n * kHeads * z * 2, (size_t) n * kHeads * z * kHeadDim);
        return d;
    }
};
// row i of `d` against row j of `ref`
bool same_row(const DecodeRows& d, int i, const DecodeRows& ref, int j, int z) {
    const size_t pm = (size_t) kHeads * z * 2, pa = (size_t) kHeads * z * kHeadDim;
    return !std::memcmp(&d.out[i * DecodeBed::row_f], &ref.out[j * DecodeBed::row_f], DecodeBed::row_f * 4) &&
           !std::memcmp(&d.q8[i * DecodeBed::row_b], &ref.q8[j * DecodeBed::row_b], DecodeBed::row_b) &&
           !std::memcmp(&d.ml[i * pm], &ref.ml[j * pm], pm * 4) && !std::memcmp(&d.acc[i * pa], &ref.acc[j * pa], pa * 4);
}
DecodeRows join_rows(const std::vector<DecodeRows>& v) {
    DecodeRows d;
    for (const DecodeRows& x : v) {
        d.out.insert(d.out.end(), x.out.begin(), x.out.end());
        d.q8.insert(d.q8.end(), x.q8.begin(), x.q8.end());
        d.ml.insert(d.ml.end(), x.ml.begin(), x.ml.end());
        d.acc.insert(d.acc.end(), x.acc.begin(), x.acc.end());
    }
    return d;
}

void test_decode_invariance() {
    {
        AttnArgs probe;
        probe.int8 = true;
        if (!attention_decode_v70_applies(probe, 1)) {
            std::printf("decode window invariance: skipped (the tensor-core decode is off)\n");
            return;
        }
    }
    // solo windows: the rows of one conversation at depths from short to past 64K keys, across slice-size steps (8192 keys)
    for (const int p0 : {0, 40, 2995, 4090, 8185, 16380, 65520, 65530, 70000}) {
        const int64_t cap = p0 + kDecodeRows, max_keys = p0 + kDecodeRows;
        const int z = (int) std::min<int64_t>(kDecodeMaxSplits, std::max<int64_t>(1, (max_keys + kDecodeSpanUnit - 1) / kDecodeSpanUnit));
        std::vector<int> pos(kDecodeRows);
        for (int i = 0; i < kDecodeRows; ++i) pos[i] = p0 + i;
        void* dk = dev(i8_cache((size_t) cap * kKvHeads, 2 * p0 + 1));
        void* dv = dev(i8_cache((size_t) cap * kKvHeads, 2 * p0 + 2));
        const DecodeBed bed(pos);
        std::vector<DecodeRows> alone;
        for (int i = 0; i < kDecodeRows; ++i) alone.push_back(bed.run(bed.args(i, dk, dv, cap), 1, max_keys));
        const DecodeRows ref = join_rows(alone);
        int windows = 0, bad = 0, bad_rows = -1, bad_first = -1;
        for (int R = 1; R <= kDecodeRows; ++R)
            for (const int first : std::set<int>{0, (kDecodeRows - R) / 2, kDecodeRows - R}) {
                const DecodeRows d = bed.run(bed.args(first, dk, dv, cap), R, max_keys);
                ++windows;
                bool ok = true;
                for (int i = 0; i < R; ++i) ok = ok && same_row(d, i, ref, first + i, z);
                if (!ok && !bad++) {
                    bad_rows = R;
                    bad_first = first;
                }
            }
        char tag[96];
        std::snprintf(tag, sizeof tag, "decode windows (INT8, rows at %d)", p0);
        if (bad) std::printf("%-46s FAIL (%d of %d windows differ from the rows alone; first: %d rows from row %d)\n", tag, bad, windows, bad_rows, bad_first);
        else std::printf("%-46s bitwise = each row alone (%d windows of 1-16 rows: fp32, q8_1, partials)\n", tag, windows);
        failures += bad != 0;
        cudaFree(dk);
        cudaFree(dv);
    }
    // batch windows: S conversations, each its own cache and key count, the segment table on the host (at) and on the device (at_d)
    constexpr int kTpat[8] = {1, 3, 2, 5, 9, 1, 16, 4};
    for (const bool deep : {false, true}) {
        const int64_t cap = deep ? 70000 : 9100;
        const int p0s[8] = {deep ? 65500 : 7, 300, deep ? 69000 : 9000, deep ? 5 : 128, deep ? 40000 : 8189, deep ? 8190 : 1,
                            deep ? 66000 : 4096, deep ? 16384 : 2995};
        void *dk[8], *dv[8];
        for (int i = 0; i < 8; ++i) {
            dk[i] = dev(i8_cache((size_t) cap * kKvHeads, 100 + 2 * i + (deep ? 50 : 0)));
            dv[i] = dev(i8_cache((size_t) cap * kKvHeads, 101 + 2 * i + (deep ? 50 : 0)));
        }
        for (int S = 2; S <= 8; ++S) {
            std::vector<int> pos, row0{0}, T(S), first(S);
            int64_t max_keys = 1;
            for (int i = 0; i < S; ++i) {
                T[i] = kTpat[(i + S) % 8];
                first[i] = p0s[(i * 3 + S) % 8];
                for (int t = 0; t < T[i]; ++t) pos.push_back(first[i] + t);
                row0.push_back((int) pos.size());
                max_keys = std::max<int64_t>(max_keys, first[i] + T[i]);
            }
            const int z = (int) std::min<int64_t>(kDecodeMaxSplits, std::max<int64_t>(1, (max_keys + kDecodeSpanUnit - 1) / kDecodeSpanUnit));
            const int R = (int) pos.size();
            const DecodeBed bed(pos);
            std::vector<DecodeRows> alone;   // each row alone over its conversation's cache
            for (int i = 0; i < S; ++i)
                for (int t = 0; t < T[i]; ++t) alone.push_back(bed.run(bed.args(row0[i] + t, dk[(i + S) % 8], dv[(i + S) % 8], cap), 1, max_keys));
            const DecodeRows ref = join_rows(alone);
            for (const bool on_device : {false, true}) {
                AttnArgs a = bed.args(0, dk[S % 8], dv[S % 8], cap);
                bk::WindowSegs ws;
                ws.n = S;
                for (int i = 0; i <= S; ++i) ws.row0[i] = row0[i];
                for (int i = 0; i < S; ++i) {
                    a.seg.c[i].k = dk[(i + S) % 8];
                    a.seg.c[i].v = dv[(i + S) % 8];
                }
                bk::WindowSegs* wd = nullptr;
                if (on_device) {
                    wd = dev(std::vector<bk::WindowSegs>{ws});
                    a.seg.at_d = wd;
                    a.seg.n_segs = S;
                    a.seg.max_seg_rows = *std::max_element(T.begin(), T.end());
                } else {
                    a.seg.at = ws;
                }
                char tag[96];
                std::snprintf(tag, sizeof tag, "decode batch (INT8, %d convs, %s, %s)", S, deep ? "to 70K keys" : "to 9K keys", on_device ? "table on device" : "table on host");
                if (!attention_decode_v70_applies(a, R)) {
                    std::printf("%-46s FAIL (the tensor-core decode does not take the batch window)\n", tag);
                    ++failures;
                } else {
                    const DecodeRows d = bed.run(a, R, max_keys);
                    int bad = 0;
                    for (int g = 0; g < R; ++g) bad += !same_row(d, g, ref, g, z);
                    if (bad) std::printf("%-46s FAIL (%d of %d rows differ from the row alone)\n", tag, bad, R);
                    else std::printf("%-46s bitwise = each row alone (%d rows: fp32, q8_1, partials)\n", tag, R);
                    failures += bad != 0;
                }
                cudaFree(wd);
            }
        }
        for (int i = 0; i < 8; ++i) {
            cudaFree(dk[i]);
            cudaFree(dv[i]);
        }
    }
}

// The time of a decode window of 1 to 16 rows at 64K keys (full INT8 visit, one conversation).
void bench_decode_windows() {
    const int64_t keys = 65536;
    void* dk = dev(i8_cache((size_t) keys * kKvHeads, 7));
    void* dv = dev(i8_cache((size_t) keys * kKvHeads, 8));
    for (const int R : {1, 2, 5, 6, 8, 9, 12, 16}) {
        std::vector<int> pos(R);
        for (int i = 0; i < R; ++i) pos[i] = (int) keys - R + i;
        const DecodeBed bed(pos);
        const AttnArgs a = bed.args(0, dk, dv, keys);
        const double us = time_us([&] { attention_decode(a, R, keys, bed.scr, bed.out, nullptr); }, 100);
        std::printf("  decode window bench (INT8, 64K keys): %2d rows %7.1f us a call (%.0f windows/s)\n", R, us, 1e6 / us);
    }
    cudaFree(dk);
    cudaFree(dv);
}

// (Lapilli, V100) the drafter's V100 products (native_q8_0_mmvq over Q8_0 blocks, 8 columns) against the same weights in
// planes (native_q8_planes_mmvq: int8 codes [rows][K], then fp16 scales [rows][K/32]) at the drafter's shapes, then each
// one's time at 8 columns.  Since the merge of Basalt 0.6 the planes sum each column in upstream's chain order (the bits of
// its one-column kernel at every width), no longer the blocks' order: the two are compared within a relative 1e-5 of the
// row's largest output (a few float roundings apart), and the planes' bits of a column must not depend on the columns
// beside it (1 to 16 columns in one call against one column a call: a V100 takes 8 columns a launch).
void test_q8_blocks_vs_planes() {
    cudaStream_t st = nullptr;   // the native products want a stream of their own
    cudaStreamCreate(&st);
    struct Sh { const char* name; int M, K; };
    const Sh shs[] = {{"q [3072 x 2304]", 3072, 2304}, {"k, v [1024 x 2304]", 1024, 2304}, {"o [2304 x 3072]", 2304, 3072},
                      {"gate, up [6144 x 2304]", 6144, 2304}, {"down [2304 x 6144]", 2304, 6144}};
    std::uniform_int_distribution<int> code(-127, 127);
    for (const Sh& sh : shs) {
        const size_t nb = (size_t) sh.M * (sh.K / 32);
        std::vector<uint8_t> blocks(nb * 34), planes((size_t) sh.M * sh.K + nb * 2);
        const std::vector<float> sf = randn(nb, 0.01f);
        for (size_t b = 0; b < nb; ++b) {   // block b = row b / (K/32), block b % (K/32): d, then 32 codes
            const uint16_t d = f2h(std::fabs(sf[b]) + 1e-4f);
            std::memcpy(&blocks[b * 34], &d, 2);
            std::memcpy(&planes[(size_t) sh.M * sh.K + b * 2], &d, 2);
            for (int j = 0; j < 32; ++j) {
                const int8_t q = (int8_t) code(rng);
                blocks[b * 34 + 2 + j] = (uint8_t) q;
                planes[b * 32 + j] = (uint8_t) q;
            }
        }
        uint8_t *dbl = dev(blocks), *dpl = dev(planes);
        const std::vector<float> xf = randn((size_t) 8 * sh.K, 1.0f);
        float* dx = dev(xf);
        void* xq = zeros<uint8_t>(bk::native_q8_1_bytes(sh.K, 8));
        bk::native_quantize_q8_1(dx, xq, sh.K, 8, st);
        float *y0 = zeros<float>((size_t) 8 * sh.M), *y1 = zeros<float>((size_t) 8 * sh.M);
        bool ok = true;
        double worst = 0;
        for (int T = 1; T <= 8; ++T) {
            bk::native_q8_0_mmvq(dbl, xq, y0, sh.K, sh.M, T, st);
            bk::native_q8_planes_mmvq(dpl, xq, y1, sh.K, sh.M, T, st);
            cudaStreamSynchronize(st);
            const std::vector<float> a = host(y0, (size_t) T * sh.M), b = host(y1, (size_t) T * sh.M);
            for (int t = 0; t < T; ++t) {   // within each column: relative to its largest output
                double big = 0, diff = 0;
                for (int m = 0; m < sh.M; ++m) {
                    big = std::max(big, (double) std::fabs(a[(size_t) t * sh.M + m]));
                    diff = std::max(diff, (double) std::fabs(a[(size_t) t * sh.M + m] - b[(size_t) t * sh.M + m]));
                }
                worst = std::max(worst, big > 0 ? diff / big : diff);
            }
        }
        ok = worst <= 1e-5;
        char tag[96];
        std::snprintf(tag, sizeof tag, "q8 blocks ~ planes %s", sh.name);
        std::printf("%-34s max rel %.2e  %s\n", tag, worst, ok ? "ok" : "FAIL");
        failures += !ok;
        {   // the planes' bits of a column whatever the columns beside it: 1 to 16 columns against one column a call
            constexpr int kCols = 16;
            const std::vector<float> xw = randn((size_t) kCols * sh.K, 1.0f);
            float* dxw = dev(xw);
            void* xqw = zeros<uint8_t>(bk::native_q8_1_bytes(sh.K, kCols));
            bk::native_quantize_q8_1(dxw, xqw, sh.K, kCols, st);
            float *yw = zeros<float>((size_t) kCols * sh.M), *y_one = zeros<float>((size_t) kCols * sh.M);
            const size_t col_bytes = bk::native_q8_1_bytes(sh.K, 1);
            for (int t = 0; t < kCols; ++t)
                bk::native_q8_planes_mmvq(dpl, (const uint8_t*) xqw + (size_t) t * col_bytes, y_one + (size_t) t * sh.M, sh.K, sh.M, 1, st);
            cudaStreamSynchronize(st);
            const std::vector<float> one = host(y_one, (size_t) kCols * sh.M);
            bool same = true;
            for (int T = 1; T <= kCols; ++T) {
                bk::native_q8_planes_mmvq(dpl, xqw, yw, sh.K, sh.M, T, st);
                cudaStreamSynchronize(st);
                const std::vector<float> w = host(yw, (size_t) T * sh.M);
                same = same && std::memcmp(w.data(), one.data(), w.size() * 4) == 0;
            }
            std::snprintf(tag, sizeof tag, "q8 planes, 1-16 columns %s", sh.name);
            std::printf("%-34s %s\n", tag, same ? "bitwise" : "FAIL");
            failures += !same;
            cudaFree(dxw); cudaFree(xqw); cudaFree(yw); cudaFree(y_one);
        }
        const double mb = (double) (nb * 34) / 1e6;
        const double u0 = time_us([&] { bk::native_q8_0_mmvq(dbl, xq, y0, sh.K, sh.M, 8, st); });
        const double u1 = time_us([&] { bk::native_q8_planes_mmvq(dpl, xq, y1, sh.K, sh.M, 8, st); });
        std::printf("  8 columns: blocks %.1f us (%.0f GB/s), planes %.1f us (%.0f GB/s)\n", u0, mb / u0 * 1e3, u1, mb / u1 * 1e3);
        cudaFree(dbl); cudaFree(dpl); cudaFree(dx); cudaFree(xq); cudaFree(y0); cudaFree(y1);
    }
    cudaStreamDestroy(st);
}

// ---- post-sublayer convolutions ----------------------------------------------------------------------------------------

void test_post_conv() {
    const int R = 4;
    std::vector<int> pos = {40, 41, 42, 43};
    const std::vector<float> x = randn((size_t) R * E, 0.4f), taps = randn((size_t) E * kConv, 0.3f), ring = randn((size_t) kConvRing * E, 0.4f),
                             add = randn((size_t) R * E, 1.0f);
    float *dx = dev(x), *dt = dev(taps), *dring = dev(ring), *dadd = dev(add), *out = zeros<float>((size_t) R * E);
    int* dpos = dev(pos);
    post_conv(dx, dpos, dt, dring, dadd, R, out, nullptr);
    const std::vector<float> got = host(out, (size_t) R * E);
    std::vector<double> ref(got.size());
    for (int r = 0; r < R; ++r)
        for (int c = 0; c < E; ++c) {
            double acc = 0;
            for (int j = 0; j < kConv; ++j) acc += (double) taps[(size_t) c * kConv + (kConv - 1 - j)] * conv_input(x, E, ring, E, pos, r, j, c);
            ref[(size_t) r * E + c] = (acc + x[(size_t) r * E + c]) / std::sqrt(5.0) + add[(size_t) r * E + c];
        }
    report("post_conv", got, ref, 2e-6);
}
}  // namespace

// The second card's expert slots: a stride on 256 bytes that is also whole blocks of the weight type, since the MMQ products step
// from one expert to the next by expert_bytes / type size (an NVFP4 block is 36 bytes).
void test_peer_stride() {
    bool ok = true;
    for (uint64_t blob : {4479232ull + 4, 4479232ull, 1000000ull, 2304ull * 1152 / 2 * 3 + 16}) {
        const uint64_t s = basalt::kernels::native_expert_stride(40, blob, 256);
        ok = ok && s >= blob && s % 256 == 0 && s % 36 == 0;
    }
    std::printf("%-34s %s\n", "peer expert stride, NVFP4", ok ? "ok" : "FAIL");
    failures += !ok;
}


int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-l2") == 0) {
        bench_projection_l2();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--decode-windows") == 0) {   // the decode windows' invariance and time alone
        test_decode_invariance();
        bench_decode_windows();
        std::printf("inkling2_kernels_parity --decode-windows: %d failures\n", failures);
        return failures ? 1 : 0;
    }
    test_mix();
    test_ctrl();
    test_prepare();
    test_attention();
    test_attention_rows();
    test_decode_invariance();
    bench_decode_windows();
    test_q8_blocks_vs_planes();
    test_post_conv();
    test_experts();
    test_experts_minb();
    test_softcap();
    test_mix_norm();
    test_controllers();
    test_decode_prepare();
    test_attention_window();
    test_post_attn();
    test_expert_prefetch();
    test_l2_fill();
    test_cpu_merge();
    test_cpu_ring();
    test_cpu_abort();
    test_cpu_rows_reuse();
    time_cpu_handoff();
    test_heat_fold();
    test_batch_window();
    test_attention_window_boundary();
    test_router_select_plan();
    test_peer_stride();
    std::printf("inkling2_kernels_parity: %d failures\n", failures);
    return failures ? 1 : 0;
}
