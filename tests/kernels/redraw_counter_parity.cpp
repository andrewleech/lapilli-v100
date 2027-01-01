// tests/kernels/redraw_counter_parity.cpp - GPU check for masked and biased redraw Philox counters.
// Runs basalt::kernels::sample_tokens on p=(0.40, 0.35, 0.25) with token 0 excluded:
//   - same counter as the refused pick: P(y=1) = 1.0000 (biased because u < 0.40 < 0.5833)
//   - mask redraw (kRedrawMaskBit): P(y=1) ~ 0.35/0.60 = 0.5833
//   - bias redraw (kRedrawBiasBit): P(y=1) ~ 0.35/0.60 = 0.5833
//   - greedy redraw (temperature=0): token 1 with both counters
// (Lapilli) and HeadDraws::redraw with the sampler a window of drawn drafts had: each row's pick is the one made without them.
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

// (Lapilli) The model gives 0.50 / 0.20 / 0.30, the drafter drew token 2 from 0.50 / 0.10 / 0.40 for each of three rows, and the
// grammar refuses it. Drawn again, a row gives token 0 with 0.50 / 0.70, as without drafts: one still tested by the window's
// first draft would draw from what that draft leaves, 0.21 / 0.40.
bool redraw_leaves_drafts(cudaStream_t s) {
    constexpr int kVocab = 3, kRows = 3, kTrials = 4000;
    std::vector<float> logits, q_p;
    std::vector<int> q_ids;
    const std::vector<int> drafts(kRows, 2);
    for (int t = 0; t < kRows; ++t) {
        for (const float p : {0.50f, 0.20f, 0.30f}) logits.push_back(std::log(p));
        for (const float q : {0.50f, 0.10f, 0.40f}) q_p.push_back(q);
        for (int v = 0; v < kVocab; ++v) q_ids.push_back(v);
    }
    std::vector<void*> taken;
    const auto take = [&](size_t bytes) {
        void* p = nullptr;
        check_cuda(cudaMalloc(&p, bytes), "malloc redraw");
        taken.push_back(p);
        return p;
    };
    const auto on_card = [&](const auto& host) {
        void* p = take(host.size() * sizeof(host[0]));
        check_cuda(cudaMemcpy(p, host.data(), host.size() * sizeof(host[0]), cudaMemcpyHostToDevice), "copy redraw");
        return p;
    };
    basalt::core::HeadRows rows;
    rows.logits = static_cast<float*>(on_card(logits));
    rows.stream = s;
    basalt::kernels::SamplerParams plain;
    plain.top_k = kVocab;
    plain.top_p = 1.0f;
    plain.min_p = 0.0f;
    plain.temperature = 1.0f;
    plain.greedy = false;
    plain.seed = 987654321ull;
    basalt::kernels::SamplerParams window = plain;
    window.drafts = static_cast<int*>(on_card(drafts));
    window.q_ids = static_cast<int*>(on_card(q_ids));
    window.q_p = static_cast<float*>(on_card(q_p));
    window.q_n = kVocab;
    window.n_drawn = kRows;
    auto* d_pick = static_cast<int32_t*>(take(sizeof(int32_t)));
    basalt::core::HeadDraws draws;
    draws.init(kVocab, take);
    const uint32_t mask[1] = {0b011u};
    int64_t differ = 0, first = 0, all = 0;
    for (int i = 0; i < kTrials; ++i)
        for (int row = 0; row < kRows; ++row, ++all) {
            plain.counter = window.counter = 5000ull + (uint64_t) i * kRows;
            int32_t a = -1, b = -1;
            std::string err;
            if (!draws.redraw(rows, row, plain, mask, nullptr, false, d_pick, &a, err) ||
                !draws.redraw(rows, row, window, mask, nullptr, false, d_pick, &b, err)) {
                std::printf("  redraw: %s\n", err.c_str());
                return false;
            }
            differ += a != b;
            first += b == 0;
        }
    for (void* p : taken) cudaFree(p);
    const double share = (double) first / (double) all, due = 0.50 / 0.70;
    std::printf("  a window's drafts:         %lld of %lld rows drawn again differ from the plain draw; P(y=0)=%.4f (err=%+.4f)\n",
                (long long) differ, (long long) all, share, share - due);
    return differ == 0 && std::fabs(share - due) < 0.02;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("redraw_counter_parity: SKIP (no CUDA device)\n");
        return 77;
    }
    check_cuda(cudaSetDevice(0), "setDevice");

    constexpr int kVocab = 3;
    const int trials = 20000;
    const uint64_t seed = 123456789ull;
    const float h_logits[kVocab] = {std::log(0.40f), std::log(0.35f), std::log(0.25f)};
    const float h_bias[kVocab] = {-1e9f, 0.0f, 0.0f};
    const uint32_t h_mask[1] = {0b110u};

    float* d_logits = nullptr;
    float* d_bias = nullptr;
    uint32_t* d_mask = nullptr;
    int* d_out = nullptr;
    cudaStream_t s = nullptr;
    check_cuda(cudaMalloc(&d_logits, sizeof(h_logits)), "malloc logits");
    check_cuda(cudaMalloc(&d_bias, sizeof(h_bias)), "malloc bias");
    check_cuda(cudaMalloc(&d_mask, sizeof(h_mask)), "malloc mask");
    check_cuda(cudaMalloc(&d_out, sizeof(int)), "malloc out");
    check_cuda(cudaMemcpy(d_logits, h_logits, sizeof(h_logits), cudaMemcpyHostToDevice), "copy logits");
    check_cuda(cudaMemcpy(d_bias, h_bias, sizeof(h_bias), cudaMemcpyHostToDevice), "copy bias");
    check_cuda(cudaMemcpy(d_mask, h_mask, sizeof(h_mask), cudaMemcpyHostToDevice), "copy mask");
    check_cuda(cudaStreamCreate(&s), "streamCreate");

    auto run_mode = [&](uint64_t xor_bit, bool use_mask, bool greedy, int& refused, int& y1, int& y2) {
        refused = y1 = y2 = 0;
        const int n = greedy ? 1 : trials;
        for (int i = 0; i < n; ++i) {
            basalt::kernels::SamplerParams sp;
            sp.top_k = kVocab;
            sp.top_p = 1.0f;
            sp.min_p = 0.0f;
            sp.temperature = greedy ? 0.0f : 1.0f;
            sp.greedy = greedy;
            sp.seed = seed;
            sp.counter = (uint64_t) i + 1000ull;
            int tok0 = -1;
            basalt::kernels::sample_tokens(d_logits, 1, kVocab, nullptr, 0, sp, d_out, s);
            check_cuda(cudaMemcpyAsync(&tok0, d_out, sizeof(int), cudaMemcpyDeviceToHost, s), "copy tok0");
            check_cuda(cudaStreamSynchronize(s), "sync tok0");
            if (tok0 == 0) {
                ++refused;
                sp.counter ^= xor_bit;
                if (use_mask) sp.allow_mask = d_mask;
                else sp.logit_bias = d_bias;
                int tok1 = -1;
                basalt::kernels::sample_tokens(d_logits, 1, kVocab, nullptr, 0, sp, d_out, s);
                check_cuda(cudaMemcpyAsync(&tok1, d_out, sizeof(int), cudaMemcpyDeviceToHost, s), "copy tok1");
                check_cuda(cudaStreamSynchronize(s), "sync tok1");
                if (tok1 == 1) ++y1;
                else if (tok1 == 2) ++y2;
            }
        }
    };

    int ref_old = 0, old1 = 0, old2 = 0;
    int ref_m = 0, m1 = 0, m2 = 0;
    int ref_b = 0, b1 = 0, b2 = 0;
    int ref_g0 = 0, g0_1 = 0, g0_2 = 0;
    int ref_g1 = 0, g1_1 = 0, g1_2 = 0;
    run_mode(0ull, true, false, ref_old, old1, old2);
    run_mode(basalt::core::kRedrawMaskBit, true, false, ref_m, m1, m2);
    run_mode(basalt::core::kRedrawBiasBit, false, false, ref_b, b1, b2);
    run_mode(0ull, true, true, ref_g0, g0_1, g0_2);
    run_mode(basalt::core::kRedrawMaskBit, true, true, ref_g1, g1_1, g1_2);

    const double target = 0.35 / 0.60;
    const double p_old = ref_old > 0 ? (double) old1 / ref_old : -1.0;
    const double p_m = ref_m > 0 ? (double) m1 / ref_m : -1.0;
    const double p_b = ref_b > 0 ? (double) b1 / ref_b : -1.0;

    std::printf("redraw_counter_parity (trials=%d, target P(y=1)=%.4f):\n", trials, target);
    std::printf("  same counter (mask):       refused=%d P(y=1)=%.4f (biased, expect 1.0000)\n", ref_old, p_old);
    std::printf("  kRedrawMaskBit (mask):     refused=%d P(y=1)=%.4f (err=%+.4f)\n", ref_m, p_m, p_m - target);
    std::printf("  kRedrawBiasBit (bias):     refused=%d P(y=1)=%.4f (err=%+.4f)\n", ref_b, p_b, p_b - target);
    std::printf("  greedy old=%d new=%d\n", g0_1, g1_1);

    const bool ok = ref_old > 0 && p_old > 0.999 &&
                    ref_m > 0 && std::fabs(p_m - target) < 0.015 &&
                    ref_b > 0 && std::fabs(p_b - target) < 0.015 &&
                    ref_g0 == 1 && ref_g1 == 1 && g0_1 == 1 && g1_1 == 1 && g0_2 == 0 && g1_2 == 0;
    const bool drafts_left = redraw_leaves_drafts(s);
    cudaFree(d_logits);
    cudaFree(d_bias);
    cudaFree(d_mask);
    cudaFree(d_out);
    cudaStreamDestroy(s);
    std::printf("redraw_counter_parity: %s\n", ok && drafts_left ? "PASS" : "FAIL");
    return ok && drafts_left ? 0 : 1;
}
