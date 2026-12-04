// include/basalt/kernels/head_recent.hpp - (Lapilli, V100) a conversation's latest tokens as rows the picks of an index
// (head_index.hpp) always score.
//
// A text repeats its own tokens more than any others: names, a program's identifiers, a data format's punctuation.  An index of a
// narrow head leaves out some of them, always the same ones, at every step.  On 10,443 steps of a drafter of 1,024 columns (eight
// prompts, half of the steps in one JSON document) the pick was the head's best row 93.6 % of the time, 98.5 % with the
// conversation's last 256 tokens scored besides.  A draft only: the whole head verifies it.
#pragma once

#include "basalt/kernels/head_index.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace basalt::kernels {

class HeadRecent {
public:
    /// Its device bytes for a head of `rows` rows.
    static size_t bytes(int64_t rows);
    /// Takes `mem` (bytes(rows), device) and gives `ix` the list, empty; `ix` built with room for it (build_head_index's `recent`).
    bool init(void* mem, int64_t rows, HeadIndex& ix);
    /// Tokens used, in order: those the picks do not always score already take the oldest ones' places.
    void note(const int32_t* tokens, size_t n);
    /// What changed, to the device, on `stream` (nothing without changes).  No pick may be in flight on another stream.
    void flush(void* stream);

private:
    int32_t* ids_ = nullptr;
    uint32_t* bits_ = nullptr;
    int64_t rows_ = 0;
    int hot_ = 0, next_ = 0;
    std::vector<int32_t> now_, there_;            // [kHeadRecent] the list, and what the device holds
    std::unordered_map<int32_t, int> slot_of_;
    std::vector<int> changed_;                    // the slots whose two differ, each once
    std::vector<uint8_t> is_changed_;
};

}  // namespace basalt::kernels
