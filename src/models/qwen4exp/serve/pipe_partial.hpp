// src/models/qwen4exp/serve/pipe_partial.hpp - the layer split's batch pipeline with experts that do not all fit in VRAM.
#pragma once

#include <cstdint>
#include <cstdlib>

namespace basalt::models::qwen4exp::serve {

/// Whether the two chains of batch windows keep running when a card holds only some of its experts: its windows then plan
/// the misses on the device (the device-planned MoE tail) and the CPU computes them, and both chains keep their graphs
/// beside the smaller expert cache. BASALT_PIPE_PARTIAL=1 turns it on, =0 restores the rule that every expert has a slot.
inline bool partial_pipe() {
    static const bool enabled = [] {
        const char* v = std::getenv("BASALT_PIPE_PARTIAL");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}

/// What each card keeps beside its experts for the two chains' graphs when some experts are out of VRAM: every row count
/// up to `rows` captures a graph a verifier (the windows of a card with misses are not bucketed), and a margin above them
/// leaves the KV room to grow.
inline int64_t partial_graph_mib(int rows) { return 2LL * rows * 14 + 128; }

}  // namespace basalt::models::qwen4exp::serve
