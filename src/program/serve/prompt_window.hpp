// src/program/serve/prompt_window.hpp - scheduling batch windows between synchronized prompt chunks.
#pragma once

#include <chrono>

namespace basalt::program::serve {

/// Between two prompt chunks, run at least one ready window. Start another while less than half the chunk time has elapsed.
template <class Clock, class Ready, class Next>
bool prompt_decode_windows(std::chrono::time_point<Clock> chunk_start, Ready ready, Next next) {
    const auto start = Clock::now();
    const auto budget = (start - chunk_start) / 2;
    do {
        if (!ready()) break;
        if (!next()) return false;
    } while (Clock::now() - start < budget);
    return true;
}

}  // namespace basalt::program::serve
