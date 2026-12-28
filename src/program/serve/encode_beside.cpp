// src/program/serve/encode_beside.cpp - an image encode beside the batch slots: their rounds go on while another thread
// encodes.
#include "session_runtime.hpp"

#include <future>

namespace basalt::program::serve {

// ModelSession::encodes_beside: `encode` runs on another thread while this one runs the slots' rounds, so decoding does not
// stop for pictures. `windows_failed`: a round failed (its ERR is out).
basalt::model::Result SessionRuntime::encode_beside(const std::function<basalt::model::Result()>& encode, bool& windows_failed) {
    encode_in_flight_ = true;
    std::fill(encoder_wait_.begin(), encoder_wait_.end(), 0);
    basalt::model::batch_capture_held().store(true);   // building a graph would wait for the encoder's kernels
    struct Release {
        bool& in_flight;
        ~Release() {
            basalt::model::batch_capture_held().store(false);
            in_flight = false;
        }
    } release{encode_in_flight_};
    // Declared after the guard: its destructor joins before the guard clears the in-flight state, including on exceptions.
    std::future<basalt::model::Result> job = std::async(std::launch::async, encode);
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
