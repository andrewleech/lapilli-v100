// src/core/expert_tier_loan.cpp - (Lapilli) the tail of an expert tier's arena lent to a prompt as one block.
//
// Without virtual memory (a V100 under Windows) the arena of copies is one allocation, and a prompt's workspaces took its place whole: the
// arena was freed for the read and allocated again after it, with none of its experts. Here the workspaces go into its tail, and each layer's
// most recently used experts wait in front of them, where the read's own products and the answer find them.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

namespace {
// Loans start at a multiple of this: aligned as an allocation, and at the same place for prompts of about one size.
constexpr uint64_t kLoanStep = 2ull << 20;
}

bool ExpertTier::recall_block() {
    const std::function<bool()> give_back = loan_owner_;   // the owner's end_block() clears the member while this one runs
    if (give_back && !give_back()) return false;
    loan_owner_ = nullptr;
    return true;
}

bool ExpertTier::lend_block(uint64_t bytes, uint64_t beside, std::function<bool()> give_back, std::string* why) {
    const auto no = [&](const std::string& reason) {
        if (why) *why = reason;
        return false;
    };
    const auto mib = [](uint64_t b) { return std::to_string(b >> 20) + " MiB"; };
    if (bytes == 0 || !give_back || !block_loans()) return no("it makes no such loan");
    if (tier_failed_ || lent_per_layer_ > 0 || !cache_.valid()) return no("it is closed");
    if (!recall_block()) return no("another prompt is reading in it");
    if (ext_lent_bytes_) return no("its slots beside the arena are on loan");
    if (has_deferred_restore() && !finish_deferred_restore(/*cancel_queued=*/true)) return no("its experts could not come back");
    const uint64_t arena = (uint64_t) cache_.full_bytes();
    if (bytes >= arena) return no("it has " + mib(arena) + " in all");
    const uint64_t front = (arena - bytes) / kLoanStep * kLoanStep;
    const int64_t in_front = cache_.slots_within((int64_t) front);
    if (in_front == 0) return no("it has " + mib(arena) + " in all");
    uint64_t free_b = 0, total_b = 0;
    std::string e;
    if (!core::device_memory(-1, free_b, total_b, e)) return no(e);
    free_b += ext_per_layer_ ? (uint64_t) ext_.mapped_bytes() : 0;   // the slots beside the arena go back below
    if (free_b < beside) return no(mib(free_b) + " free beside it, " + mib(beside) + " wanted");
    if (lent_bytes_) {   // a loan that ended without a reclaim: its slots are empty
        lent_bytes_ = 0;
        count_live();
    }
    std::vector<int64_t> keep((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        int64_t k = 0;
        while (k < base_n(l) && phys_[(size_t) (base_lo_[(size_t) l] + k)] < in_front) ++k;
        keep[(size_t) l] = k;
    }
    settle();
    // nothing launched earlier reads the slots that move or go
    if (!base_ready() || cudaDeviceSynchronize() != cudaSuccess) return no("the card did not end its work");
    const int64_t had = slots();
    keep_hottest(keep, nullptr, 0);
    if (tier_failed_) return no("its experts could not move");
    shrink();
    ++backing_epoch_;
    live_ = std::move(keep);
    lent_bytes_ = arena - front;
    loan_owner_ = std::move(give_back);
    basalt::log::info(s_.area.c_str(), "VRAM expert tier lends the last %.2f GiB of its arena: %lld of its %lld slots stay (their most recent experts)",
                      (double) lent_bytes_ / 1073741824.0, (long long) slots(), (long long) had);
    return true;
}

}  // namespace basalt::core
