// tests/models/qwen4exp/kv_disk_options_test.cpp - CLI validation coverage for --kv-disk (CPU only).
#include "basalt/models/qwen4exp/options.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "models/qwen4exp/cli/options.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

using basalt::models::qwen4exp::Options;
namespace cli = basalt::models::qwen4exp::cli;
using basalt::program::GpuMode;

/// (Lapilli) The rows of the widest single-sequence window: 32, 16 on a V100. The cases below follow it.
constexpr int kWidest = basalt::kernels::kVerifySegMaxT;
/// The resident cells a window of `rows` rows needs.
constexpr int cells(int rows) { return rows * 514 * 4; }

Options base_valid() {
    Options o;
    o.kv = "int8";
    o.kv_resident = 32768;
    o.kv_disk = "/tmp/basalt_kv_disk_test";
    o.max_running = 1;
    o.batch = 0;
    o.conversation_cache_mib = 0;
    o.conversation_cache_disk_mib = 0;
    return o;
}

bool expect_null(const Options& o, bool split, const char* label) {
    const char* err = cli::kv_disk_error(o, split);
    if (err != nullptr) {
        std::fprintf(stderr, "FAIL %s: expected accepted, got '%s'\n", label, err);
        return false;
    }
    return true;
}

bool expect_err(const Options& o, bool split, const char* substr, const char* label) {
    const char* err = cli::kv_disk_error(o, split);
    if (err == nullptr) {
        std::fprintf(stderr, "FAIL %s: expected error containing '%s', got nullptr\n", label, substr);
        return false;
    }
    if (std::strstr(err, substr) == nullptr) {
        std::fprintf(stderr, "FAIL %s: expected '%s' in '%s'\n", label, substr, err);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    int fail = 0;

    // Without --kv-disk, non-int8 or missing kv_resident remains valid.
    {
        Options o;
        o.kv = "nvfp4";
        o.kv_resident = 0;
        if (!expect_null(o, true, "disabled kv-disk")) ++fail;
    }

    // Valid INT8 single-GPU configuration.
    if (!expect_null(base_valid(), false, "valid int8 single GPU")) ++fail;

    // Unquantized FP16 KV is accepted with --kv-disk too (the disk tier stores FP16 blocks).
    {
        Options o = base_valid();
        o.kv = "fp16";
        if (!expect_null(o, false, "valid fp16 single GPU")) ++fail;
    }

    // Other KV formats rejected when --kv-disk is set.
    for (const char* kv : {"nvfp4", "k8v4", "k8v5"}) {
        Options o = base_valid();
        o.kv = kv;
        if (!expect_err(o, false, "--kv int8 or fp16", kv)) ++fail;
    }

    // Missing or too-small --kv-resident rejected (no implicit default).
    {
        Options o = base_valid();
        o.kv_resident = 0;
        if (!expect_err(o, false, "positive --kv-resident", "zero resident")) ++fail;
        o.kv_resident = 16384;
        if (!expect_err(o, false, "20480", "below min resident")) ++fail;
    }

    // A wider verify window raises the floor to its rows x 514 blocks as cells (kv_stream.hpp); the message
    // names the run's own minimum, not main's fixed 20,480.  Default flags keep the 8-row window.
    {
        Options o = base_valid();
        o.spec = 12;   // prompt lookup's 2-row bonus: a window past the fused ceilings is the widest at most
        const int bonus = cells(std::min(14, kWidest));
        o.kv_resident = bonus;
        if (!expect_null(o, false, "exactly the bonus window's minimum")) ++fail;
        o.kv_resident = bonus - 1;
        if (!expect_err(o, false, std::to_string(bonus).c_str(), "one under the bonus window's minimum")) ++fail;
        o.spec = 16;   // 18 rows, or the widest window
        const int past = cells(std::min(18, kWidest));
        o.kv_resident = past;
        if (!expect_null(o, false, "exactly the minimum of spec 16 and its bonus")) ++fail;
        o.kv_resident = past - 1;
        if (!expect_err(o, false, std::to_string(past).c_str(), "one under the minimum of spec 16 and its bonus")) ++fail;
    }
    {
        Options o = base_valid();
        o.spec = kWidest - 1;
        o.suffix_draft = 0;   // no bonus: the window is the spec's own rows
        o.kv_resident = cells(kWidest - 1);
        if (!expect_null(o, false, "no bonus: the spec's own rows")) ++fail;
        o.suffix_draft = 3;
        o.kv_resident = cells(kWidest);   // the bonus clamps at the widest window
        if (!expect_null(o, false, "wide spec: the widest window")) ++fail;
        o.kv_resident = cells(kWidest) - 1;
        if (!expect_err(o, false, std::to_string(cells(kWidest)).c_str(), "one under the widest window's minimum")) ++fail;
    }
    {
        // qsa_kv_resident_min_for_rows: main's 20,480 stays the floor at 8 rows and below
        if (basalt::core::qsa_kv_resident_min_for_rows(4) != 20480 ||
            basalt::core::qsa_kv_resident_min_for_rows(8) != 20480 ||
            basalt::core::qsa_kv_resident_min_for_rows(12) != 12 * 514 * 4) {
            std::fprintf(stderr, "FAIL resident min for rows\n");
            ++fail;
        }
    }

    // A start that turns its batch slots off after the sessions' streamed KV was sized brings --spec back into
    // the window those page tables resolve: sized for half the widest window, the solo run comes back to that - and a
    // batched start that already fits is untouched, as is a whole-cache run whose every block is on the card.
    {
        constexpr int half = kWidest / 2;
        basalt::core::qsa_set_kv_window_rows(half);
        Options o = base_valid();
        o.kv_resident = cells(16);
        o.max_context = 131072;
        o.spec = kWidest;
        o.batch = 0;   // slots off: the widest solo window over tables sized for half of it
        cli::narrow_kv_window_to_sessions(o);
        if (o.spec != half) {
            std::fprintf(stderr, "FAIL slots off: spec %d, want %d\n", o.spec, half);
            ++fail;
        }
        basalt::core::qsa_set_kv_window_rows(basalt::kernels::kSegMaxT);
        o.spec = kWidest;
        o.batch = 4;   // the batched start stays: its segments already fit the sized window
        cli::narrow_kv_window_to_sessions(o);
        if (o.spec != kWidest) {
            std::fprintf(stderr, "FAIL slots on: spec %d, want %d\n", o.spec, kWidest);
            ++fail;
        }
        basalt::core::qsa_set_kv_window_rows(half);
        o.spec = kWidest;
        o.batch = 0;
        o.kv_resident = 0;   // no streaming: every block resolves, no width to keep
        cli::narrow_kv_window_to_sessions(o);
        if (o.spec != kWidest) {
            std::fprintf(stderr, "FAIL whole cache: spec %d, want %d\n", o.spec, kWidest);
            ++fail;
        }
        basalt::core::qsa_set_kv_window_rows(0);
    }

    // --spec past the verify window's rows is refused for the CLI and for --gpu-plan alike: the auto-sized cache
    // narrows o.spec before validate_generation_options would read it, so the check comes before normalize.
    {
        Options o = base_valid();   // suffix_draft's default 3: lookup's bonus rides along at spec >= 2
        bool bad = false;
        const std::string at_most = "at most " + std::to_string(kWidest);
        for (int s : {kWidest + 1, 100}) {
            o.spec = s;
            const char* err = cli::spec_window_error(o);
            if (err == nullptr || std::strstr(err, at_most.c_str()) == nullptr) {
                std::fprintf(stderr, "FAIL --spec %d: got '%s'\n", s, err != nullptr ? err : "accepted");
                bad = true;
            }
        }
        o.spec = kWidest;
        if (cli::spec_window_error(o) != nullptr) {
            std::fprintf(stderr, "FAIL --spec %d rejected\n", kWidest);
            bad = true;
        }
        o.spec = kWidest + 1;
        o.suffix_draft = 0;   // no lookup: the cap stands on its own
        if (cli::spec_window_error(o) == nullptr) {
            std::fprintf(stderr, "FAIL --spec %d without lookup accepted\n", kWidest + 1);
            bad = true;
        }
        if (bad) ++fail;
    }

    // Concurrent slots rejected.
    {
        Options o = base_valid();
        o.max_running = 2;
        if (!expect_err(o, false, "single active conversation", "max_running=2")) ++fail;
    }
    {
        Options o = base_valid();
        o.batch = 2;
        if (!expect_err(o, false, "single active conversation", "batch=2")) ++fail;
    }

    // Conversation parking/restoration rejected.
    {
        Options o = base_valid();
        o.conversation_cache_mib = 512;
        if (!expect_err(o, false, "conversation parking", "ram parking")) ++fail;
    }
    {
        Options o = base_valid();
        o.conversation_cache_disk_mib = 1024;
        if (!expect_err(o, false, "conversation parking", "disk parking")) ++fail;
    }

    // Split mode and diag_gpu_same rejected.
    if (!expect_err(base_valid(), true, "split", "split_mode")) ++fail;
    {
        Options o = base_valid();
        o.diag_gpu_same = true;
        if (!expect_err(o, false, "split", "diag_gpu_same")) ++fail;
    }

    // Multi-GPU peer requires --no-prompt-split.
    {
        Options o = base_valid();
        o.gpus.mode = GpuMode::Peer;
        o.gpus.cards.resize(2);
        o.no_prompt_split = false;
        if (!expect_err(o, false, "--no-prompt-split", "peer without no-prompt-split")) ++fail;
        o.no_prompt_split = true;
        if (!expect_null(o, false, "peer with no-prompt-split")) ++fail;
    }

    std::printf("qwen4exp_kv_disk_options_test: %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail == 0 ? 0 : 1;
}
