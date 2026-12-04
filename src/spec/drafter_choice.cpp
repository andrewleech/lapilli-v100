// src/spec/drafter_choice.cpp - see include/basalt/spec/drafter_choice.hpp.
#include "basalt/spec/drafter_choice.hpp"

#include <algorithm>

namespace basalt::spec {
namespace {

constexpr double kLow = 2.5, kHigh = 3.4;   // tokens a window: below, the chain; above, the block
constexpr double kFade = 0.9;               // a window's weight after each later one
constexpr int kBlockWindows = 6, kChainWindows = 4;   // the fewest windows each is judged on
constexpr double kCap = 8.0;                // a window counts for no more: one long copied run is not a text

}  // namespace

void DrafterChoice::observe(int drafter, double tokens) {
    if (drafter != cur_) return;   // a window drafted before the last change
    const double e = std::min(tokens, kCap);
    level_ = seen_ == 0 ? e : kFade * level_ + (1.0 - kFade) * e;
    if (++seen_ < (cur_ == kBlock ? kBlockWindows : kChainWindows)) return;
    if (cur_ == kBlock ? level_ >= kLow : level_ <= kHigh) return;
    cur_ = cur_ == kBlock ? kChain : kBlock;
    seen_ = 0;
}

}  // namespace basalt::spec
