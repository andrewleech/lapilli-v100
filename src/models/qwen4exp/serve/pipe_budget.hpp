#pragma once

#include <cstdint>

#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>

namespace basalt::models::qwen4exp::serve {
inline constexpr int kPipeReserveMib = 280;
inline constexpr uint64_t kPipeGraphBudgetBytes = 28ull << 20;
inline constexpr int kPipeMtpRows = 32;
inline int verify_rows(int spec, int batch, bool wide_mtp) {
    return std::min(basalt::kernels::kVerifyMaxT,
                    std::max({spec, std::min(batch, basalt::kernels::kVerifyMaxT), 2, wide_mtp ? kPipeMtpRows / 2 : 0}));
}
inline int split_mtp_spec_rows(int verifier_rows) {
    return 2 * std::min(kPipeMtpRows / 2, verifier_rows);
}
// Both verifier chains grow; this is the same per-row allowance used for batch windows.
inline int64_t wide_verify_mib(int spec, int batch, bool wide_mtp) {
    return 2LL * (verify_rows(spec, batch, wide_mtp) - verify_rows(spec, batch, false)) * 6;
}
inline bool pipe_graph_room(uint64_t free, uint64_t reserve, uint64_t headroom, uint64_t graph) {
    return free >= reserve && free - reserve >= headroom && free - reserve - headroom >= graph;
}
}
