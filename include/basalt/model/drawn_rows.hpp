// include/basalt/model/drawn_rows.hpp - (Lapilli) which rows of a window a drawn draft decides (DecodeRequest::drawn_rows).
// Host only.
#pragma once

#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::model {

/// The rows 0 .. result - 1 of the window `r` whose pick is the test of the draft drawn for their place (speculative
/// sampling, SamplerParams::n_drawn), under DecodeRequest::drawn_rows. `drafts[0 .. n)` are the drafts the session's drafter
/// drew after r.tokens[0] at r.pos. 0 for a request that draws none: a greedy one, or one whose seed fixes its reply.
///
/// Row t follows the window's tokens 0 .. t, so drafts[t] was drawn for its place when the window begins with drafts
/// 0 .. t - 1. The pick has the model's distribution when that draft is tested whatever it is; a test left out because of
/// what the drafts say favours some tokens over others: when a copy of the text takes the window because it agrees with the
/// first draft, when a grammar refuses a draft and it leaves the window, when the window stops where the drafts look
/// unlikely. So nothing is asked here of what brought the window's other tokens, or of its width: the row after the last
/// draft in common is tested too, by a draft the window may not hold. A row's pick then depends on its logits, its draft,
/// the proposal that draft came from and its draw index alone.
///
/// A place left to the next window finds its draft again there while the drafter proposes the same for it, since it draws
/// the draft of a place with that place's own random number. A block that starts further on may propose otherwise, and the
/// widths look at the chances stated past a draft, which follow from it: on a toy model that leaves the reply 0.004 points
/// a token from the model's distribution at most, where windows as wide without those tests are 0.05 to 0.4 away.
inline int drawn_rows(const DecodeRequest& r, const int32_t* drafts, int n) {
    const kernels::SamplerParams* sp = r.sampling;
    if (!r.drawn_rows || sp == nullptr || !sp->draw_drafts || sp->greedy || sp->temperature <= 0.0f) return 0;
    if (r.n_tokens > 1 && r.row_tokens == nullptr) return 0;   // the last row alone is picked
    int same = 0;
    while (same < n && same + 1 < r.n_tokens && r.tokens[same + 1] == drafts[same]) ++same;
    return std::min({same + 1, n, r.n_tokens});
}

}  // namespace basalt::model
