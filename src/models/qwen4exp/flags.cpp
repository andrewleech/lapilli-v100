// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/diag_names.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>

namespace basalt::models::qwen4exp {
namespace {
constexpr float kRelaxedDraftingDefault = 0.5f;
constexpr int kExperts = 512, kTopK = 10;   // Flash-Next's: a layer's experts, and the routed ones per token
constexpr float kRoutePriorBare = 0.5f;  // --route-prior alone: on the log probability

/// (Lapilli) The two routing flags on the experts of the pack itself: Qwen4-35B-A3B has 256, eight a token. An R of eight or more
/// drops nothing there (kernels::route_tail_skip), and the prior's pick is written for Flash-Next's counts (route_prior_top10).
std::optional<int> finish_routing(Options& o) {
    int experts = kExperts, top_k = kTopK;
    if (!o.model.empty() && (o.route.prior != 0.0f || o.route.tail_skip != 0)) {
        core::ModelFile file;
        std::string err;
        const core::Json* kv = file.open(o.model, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        if (const core::Json* n = kv ? kv->get("qwen4exp.expert_count") : nullptr) experts = (int) n->num();
        if (const core::Json* n = kv ? kv->get("qwen4exp.expert_used_count") : nullptr) top_k = (int) n->num();
    }
    if (o.route.prior != 0.0f && (experts != kExperts || top_k != kTopK)) {
        basalt::log::warn("basalt", "--route-prior is off: its pick is written for %d experts, %d a token, and this model has %d, %d a token",
                          kExperts, kTopK, experts, top_k);
        o.route.prior = 0.0f;
    }
    return model::finish_route_flags(o, top_k, kRoutePriorBare, "basalt");
}
}  // namespace

bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, Options& o, int& code) {
    using model::Flag;
    basalt::core::Diag& diag = basalt::core::diagnostics();
    const std::string text = value.text != nullptr ? value.text : "";
    switch (row.id) {
    case Flag::dump_residual: o.dump_residual = text; break;
    case Flag::dump_mixed: o.dump_mixed = text; break;
    case Flag::dump_routing: o.dump_routing = text; break;
    case Flag::ple_row_cache: o.ple_row_cache = value.number; break;
    case Flag::ple_inflight: o.ple_inflight = (int) value.number; break;
    case Flag::ple_delay_us: o.ple_delay_us = value.real; break;
    case Flag::no_capture: o.no_capture = true; break;
    case Flag::no_pool: o.no_pool = true; break;
    case Flag::diag_main_card_bits: diag.main_card_bits = true; break;
    case Flag::diag_fixed_experts: o.diag_fixed_experts = true; break;
    case Flag::stage_timing: o.stage_timing = true; break;
    case Flag::graph_only: o.graph_only = true; o.generates = false; break;
    case Flag::gpu_only_full: o.gpu_only_full = true; break;
    case Flag::prefill: {
        const std::string v = args.next(row.name);
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        model::FlagValue n;   // auto:N or N: an integer
        if (v != "auto" && !model::read_number(row.name, v.c_str() + (o.prefill_auto ? 5 : 0), model::FlagKind::I64, n, code)) return true;
        // auto:N (N = 16384, 32768, or 65536) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? n.number : 8192;
        o.prefill_auto_fit = v == "auto";
        // (Lapilli, V100) a bare `auto` keeps the default's 32768 ceiling (cli/options.cpp: why); auto:65536 asks for more
        o.prefill_auto_max = o.prefill_auto_fit   ? 32768
                             : want_max >= 65536 ? 65536
                             : want_max >= 32768 ? 32768
                             : want_max >= 16384 ? 16384
                                                 : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : n.number;
        break;
    }
    case Flag::vram_elastic: o.vram_elastic = true; break;
    case Flag::vram_segment_mib: o.vram_segment_mib = value.number; break;
    case Flag::prefill_until: o.prefill_until = value.number; break;
    case Flag::dump_final_r: o.dump_final_r = text; break;
    case Flag::spec_corrupt: o.spec_corrupt = (int) value.number; break;
    case Flag::mtp_window: o.mtp_window = value.number; break;
    case Flag::adapt_every: o.adapt_every = (int) value.number; o.adapt_every_given = true; break;
    case Flag::adapt_fixed: o.adapt_fixed = true; break;   // (Lapilli)
    case Flag::adapt_decay: o.adapt_decay = (float) value.real; o.adapt_decay_set = true; break;
    case Flag::prefill_cpu_share: o.prefill_cpu_share = value.real; break;
    case Flag::relaxed_drafting:   // the value is optional: a number in (0, 1] when one follows
        o.relaxed_drafting = kRelaxedDraftingDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 1.0f)) { basalt::log::error("basalt", "--relaxed-drafting: P must be in (0, 1]"); { code = 2; return true; } }
                o.relaxed_drafting = v;
            }
        }
        break;
    case Flag::short_read: o.short_read = value.number; break;
    case Flag::drafter: o.drafter = text; break;
    case Flag::dmtp_weights: o.dmtp_weights = text; break;
    case Flag::draft_vocab: o.draft_vocab = text; break;
    case Flag::diag_tensor_link: o.tensor_link = text; break;
    case Flag::mtp_max_t: o.mtp_max_t = (int) value.number; break;
    case Flag::adapt_swaps: o.adapt_swaps = (int) value.number; o.adapt_swaps_given = true; break;
    case Flag::peer_exclusive: o.peer_exclusive = true; o.peer_exclusive_given = true; break;
    case Flag::no_prompt_split: o.no_prompt_split = true; break;
    case Flag::peer_adapt_swaps: o.peer_adapt_swaps = (int) value.number; break;
    case Flag::gpu_stages: o.gpu_stages = true; break;
    case Flag::kv_disk: o.kv_disk = text; break;
    case Flag::shared_expert_arena: o.shared_expert_arena = text; break;
    case Flag::resident_cpu_experts: o.resident_cpu_experts = o.resident_cpu_explicit = true; break;
    case Flag::resident_experts:
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
        break;
    case Flag::stats: o.stats = true; break;
    case Flag::profile: diag.profile = true; break;
    case Flag::wait_stats: diag.wait_stats = true; break;
    case Flag::force_zero_doorbell: diag.zero_doorbell = true; break;
    case Flag::decode_timing: diag.decode_timing = true; break;
    default: return false;
    }
    return true;
}

const model::KvFormats& kv_formats() {
    // (Lapilli, V100) the NVFP4 cache (E2M1 codes) and K8V5 are upstream's newer formats, not ported to the V100: their
    // attention goes through paths written for newer cards (dense_kv_k8v5_parity: an illegal memory access on a V100)
    static const model::KvFormats formats = basalt::core::kCudaCC == 70
                                                ? model::KvFormats{{"fp16"}, {"int8"}, {"k8v4"}}
                                                : model::KvFormats{{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v4"}, {"k8v5", true}};
    return formats;
}

std::optional<int> finish_flags(Options& o) {
    if (basalt::core::kCudaCC == 70 && (o.kv == "nvfp4" || o.kv == "k8v5")) {   // (Lapilli) why, rather than the bare refusal
        basalt::log::error("basalt generate", "--kv %s is not ported to the V100: use fp16 (the default), int8 or k8v4", o.kv.c_str());
        return 2;
    }
    if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt generate")) return code;
    if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
    if (o.diag_gpu_check) {
        basalt::log::error("basalt generate", "--diag-gpu-check does not run in Qwen3.8-Flash-Next's serving engine; tools/gpu_identity.py compares its greedy tokens");
        return 2;
    }
    if (o.diag_batch_check) o.serve = true;   // the batch slots exist in the serving engine, which runs the check
    // every request is served in a slot; a K/V whose attention has no batch kernels (rotated 4-bit and K8Vx formats) runs
    // each slot's window on the verifier's solo path, the slots taking turns
    if (o.serve) o.batch = std::max(o.batch, 1);
    if (o.resident_budget_given) {   // the resident mode with a RAM budget
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
        o.resident_headroom = 0;
    }
    // (Lapilli) nothing reads the value since these models run on the shared server, which keeps a draft only when it is the
    // model's own pick: the run is as exact as one without the flag, so it is not among the lossy ones
    if (o.relaxed_drafting > 0.0f)
        basalt::log::warn("basalt", "--relaxed-drafting has no effect: a draft is kept only when it is the model's own pick");
    return finish_routing(o);
}

}  // namespace basalt::models::qwen4exp
