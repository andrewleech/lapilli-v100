// src/program/serve/encode_beside.cpp - an image encode beside the batch slots: their rounds go on while another thread
// encodes.
#include "session_runtime.hpp"

#include <future>

namespace basalt::program::serve {

bool Runtime::batch_window_step() {
    const size_t active = (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; });
    if (!next_batch_window()) return false;
    if (park_pool_active()) shed_if_low();
    // a slot that ended its request has its last figures out with its BDONE (the map's too)
    const bool ended = active != (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; });
    stats_tick(ended, ended);
    if (!batch_on()) {
        stats_peer_slots();
        slot_session(0).between_requests();
    }
    return true;
}

// ModelSession::encodes_beside: `encode` runs on another thread while this one runs the slots' rounds, so decoding does not
// stop for pictures. `windows_failed`: a round failed (its ERR is out).
basalt::model::Result SessionRuntime::encode_beside(const std::function<basalt::model::Result()>& encode, bool& windows_failed) {
    std::future<basalt::model::Result> job = std::async(std::launch::async, encode);
    basalt::model::batch_capture_held().store(true);   // building a graph would wait for the encoder's kernels
    struct Release {
        ~Release() { basalt::model::batch_capture_held().store(false); }
    } release;
    while (job.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        if (!windows_failed && read_window_ready()) {
            if (!batch_window_step()) windows_failed = true;
            basalt::core::progress_beat();
        } else {
            job.wait_for(std::chrono::microseconds(100));
        }
    }
    return job.get();
}

}  // namespace basalt::program::serve
