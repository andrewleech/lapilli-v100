// tests/models/mistral5/v100_cases.hpp - (Lapilli, V100) what the Mistral 5 GPU tests leave out on a V100, one line a kernel, and how they
// judge there the two things a V100 computes in its own way: the bits frozen on other cards and the attention over int8 and FP8 caches.
#pragma once

#include "../../volta_skip.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::mistral5::v100 {

/// A kernel without a V100 path. Launched there it stops at a __trap, which takes the test's whole CUDA context with it.
struct Kernel {
    const char* name;
    const char* needs;   ///< what a V100 has not; nullptr once the kernel has a path there: all its cases play
};
inline constexpr Kernel kScanPrompt{"gdp_scan_prompt", nullptr};   // gdp_scan_v70.cuh
inline constexpr Kernel kScanTc{"gdp_scan_tc_prompt", "16 x 8 x 16 tensor cores"};   // refused there: the engine takes gdp_scan_prompt
inline constexpr Kernel kIdxPanels{"idx_panels, idx_panel_scores, idx_panel_select", "FP8 tensor cores"};
inline constexpr Kernel kMxfp8Products{"native_mxfp8_mmvq, native_mxfp8_mmvq_rows, mx_screen_top1", "16 x 8 x 16 tensor cores"};
inline constexpr Kernel kPromptExperts{"prefill::mxfp8::run", "block-scaled FP8 tensor cores"};
inline constexpr Kernel kBlockScaledPeak{"bench_mma_peak", "the block-scaled FP8 tensor cores it measures"};

/// Whether the cases `what`, which launch `k`, stay out on this card; says so.
inline bool left_out(const Kernel& k, const char* what) {
    return k.needs && skip_on_volta((std::string(what) + " (" + k.name + ": needs " + k.needs + ")").c_str());
}

/// Bits frozen on another card, whose inputs are drawn the same under every standard library. A V100 may give them too: its sums run in the
/// same order. Where it does not (its square roots and exponentials start from other approximations), `v100` holds its own, recorded on
/// its first run: 0 until then, and the bits are printed, not judged.
inline bool bits_ok(unsigned long long got, unsigned long long upstream, unsigned long long v100, const char* what) {
    if (!basalt::volta::card()) return got == upstream;
    if (got == upstream) {
        std::printf("%s: %016llx on this V100, the bits frozen on the other cards\n", what, got);
        return true;
    }
    if (v100 != 0) return frozen_bits_ok(got, upstream, v100, what);
    std::printf("%s: %016llx on this V100, %016llx on the other cards: to record, not judged\n", what, got, upstream);
    return true;
}

/// The queries as the attention of this card reads them. For int8 and FP8 caches sdsa_attend_rows takes a value in two codes; a V100 has the
/// bf16 kernel for every cache, as sdsa_attend has on every card, and that one rounds them (kernels_parity's FP64 reference does too).
inline std::vector<float> queries_as_read(std::vector<float> q) {
    if (basalt::volta::card())
        for (float& x : q) {
            uint32_t u;
            std::memcpy(&u, &x, 4);
            u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
            std::memcpy(&x, &u, 4);
        }
    return q;
}

// What the bf16 kernel's arithmetic gives over the inputs of sdsa_parity, replayed on a CPU over 12 draws of them (another standard library
// draws others) and the three formats: at most 8.4e-3 from FP64 with the exact queries, 2.5e-3 between the whole row and its chunks; over
// the stress inputs, whose scores reach the hundreds, at most 1.1e-2 of the largest value with the queries as read.
inline bool rows_ok(double from_fp64, double from_chunks) { return from_fp64 < 2e-2 && from_chunks < 5e-3; }
inline bool stress_ok(double rows_rel, double chunks_rel) { return std::max(rows_rel, chunks_rel) < 3e-2; }

/// Whether 8 heads give the bits of 16: asked of the other cards alone. They are the tensor mode's, which a V100 does not run, and its products
/// are FP32 sums that the compiler fuses in each kernel as it finds best: there FP64 judges the two.
inline bool heads8_ok(bool same_bits) { return basalt::volta::card() || same_bits; }

}  // namespace basalt::models::mistral5::v100
