#include "basalt/model/batch_driver.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt::model;

namespace {
struct State {
    std::vector<std::string> events;
    bool admitted = false;
    bool reject = false;
    bool admission_error = false;
    int fail_reserve = -1;
    bool fail_stage = false;
    bool throw_forward = false;
    bool fail_forward = false;
    bool fail_sync = false;
    bool fail_end = false;
    bool pending[2] = {};
    const DecodeRequest* expected_requests = nullptr;
    bool cancellation_policy = false;
    bool has_stop[2] = {};
    bool stopped[2] = {};
    int stop_calls[2] = {};
    bool violation = false;
};
State* active = nullptr;
cudaStream_t stream(int id) { return reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(id + 1)); }
}

// These two calls keep the driver on the CPU and make stream draining observable.
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t s) {
    const int id = s == stream(0) ? 0 : 1;
    active->events.push_back("sync" + std::to_string(id));
    if (id == 0 && active->fail_sync) {
        active->fail_sync = false;
        return cudaErrorUnknown;
    }
    active->pending[id] = false;
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaGetLastError() { return cudaSuccess; }

namespace {
class Session : public BatchSession {
public:
    Session(State& state, BatchShared& shared, int id) : state_(state), shared_(shared), id_(id) {}
    Result decode_window(const DecodeRequest&) override { return {}; }
    Result prefill_chunk(const PrefillRequest&) override { return {}; }
    int batch_rows() const override { return 2; }
protected:
    const char* batch_name() const override { return "test"; }
    int64_t batch_context() const override { return 8; }
    BatchShared& batch_shared() override { return shared_; }
    cudaStream_t batch_stream() const override { return stream(id_); }
    Result batch_admit(const DecodeRequest* requests, int n) override {
        state_.events.push_back("admit");
        if (id_ != 0 || requests != state_.expected_requests || n != 2) {
            state_.violation = true;
            return {Status::Error, "requests"};
        }
        if (state_.cancellation_policy) {
            bool all_stopped = true;
            for (int pass = 0; pass < 2; ++pass)
                for (int i = 0; i < n; ++i)
                    if (!requests[i].stop || !requests[i].stop()) all_stopped = false;
            if (all_stopped) return {Status::Cancelled, "cancelled"};
        }
        if (state_.reject) return {Status::Refused, "rejected"};
        if (state_.admission_error) return {Status::Error, "admission error"};
        if (state_.admitted) state_.violation = true;
        state_.admitted = true;
        return {};
    }
    void batch_release() override {
        state_.events.push_back("release");
        if (!state_.admitted || state_.pending[0] || state_.pending[1]) state_.violation = true;
        state_.admitted = false;
    }
    bool batch_reserve(const DecodeRequest&, std::string& err) override {
        state_.events.push_back("reserve" + std::to_string(id_));
        if (!state_.admitted) state_.violation = true;
        state_.pending[id_] = true;
        if (state_.fail_reserve == id_) { err = "reserve"; return false; }
        return true;
    }
    bool batch_stage(const BatchView&, GraphLru<basalt::core::CapturedGraph>::Key&, std::string& err) override {
        state_.events.push_back("stage");
        if (!state_.admitted) state_.violation = true;
        state_.pending[0] = true;
        if (state_.fail_stage) { err = "stage"; return false; }
        return true;
    }
    bool batch_captured() const override { return false; }
    bool batch_forward(const BatchView&, std::string&) override {
        state_.events.push_back("forward");
        if (!state_.admitted) state_.violation = true;
        state_.pending[0] = true;
        if (state_.throw_forward) throw std::runtime_error("forward");
        return !state_.fail_forward;
    }
    void batch_take(const BatchView&, int) override {
        state_.events.push_back("take" + std::to_string(id_));
        if (!state_.admitted) state_.violation = true;
    }
    const int32_t* batch_draw(const BatchView&, int, std::string&) override { return nullptr; }
    bool batch_end(std::optional<cudaError_t> synced) override {
        state_.events.push_back(!synced ? "end_early" : *synced == cudaSuccess ? "end" : "end_error");
        if (!state_.admitted || (synced != cudaErrorUnknown && state_.pending[0])) state_.violation = true;
        return !state_.fail_end && synced == cudaSuccess;
    }
private:
    State& state_;
    BatchShared& shared_;
    int id_;
};

bool run(const char* name, State& state, Status expected, bool throws, const std::vector<std::string>& events) {
    active = &state;
    BatchShared shared;
    Session leader(state, shared, 0), peer(state, shared, 1);
    ModelSession* sessions[] = {&leader, &peer};
    int32_t tokens[] = {1, 2};
    DecodeRequest requests[2];
    for (int i = 0; i < 2; ++i) { requests[i].tokens = &tokens[i]; requests[i].n_tokens = 1; }
    state.expected_requests = requests;
    for (int i = 0; i < 2; ++i)
        if (state.has_stop[i]) requests[i].stop = [&state, i] {
            ++state.stop_calls[i];
            return state.stopped[i];
        };
    bool caught = false;
    Status status = Status::Ok;
    try { status = leader.decode_batch(sessions, requests, 2).status; }
    catch (const std::runtime_error&) { caught = true; }
    if (caught != throws || (!caught && status != expected) || state.admitted || state.violation || state.events != events) {
        std::fprintf(stderr, "%s: lifecycle mismatch\n", name);
        for (const auto& event : state.events) std::fprintf(stderr, "  %s\n", event.c_str());
        return false;
    }
    return true;
}
}

int main() {
    bool ok = true;
    State rejected; rejected.reject = true;
    ok &= run("rejected", rejected, Status::Refused, false, {"admit"});
    State admission_error; admission_error.admission_error = true;
    ok &= run("admission error", admission_error, Status::Error, false, {"admit"});
    State reserve; reserve.fail_reserve = 1;
    ok &= run("reserve failure", reserve, Status::Refused, false,
              {"admit", "reserve0", "reserve1", "sync0", "sync1", "release"});
    State stage; stage.fail_stage = true;
    ok &= run("stage failure", stage, Status::Error, false,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "sync0", "sync1", "release"});
    State exception; exception.throw_forward = true;
    ok &= run("exception", exception, Status::Ok, true,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "forward", "sync0", "end_early", "sync0", "sync1", "release"});
    State forward; forward.fail_forward = true;
    ok &= run("forward failure", forward, Status::Error, false,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "forward", "sync0", "sync0", "end_early", "sync0", "sync1", "release"});
    State sync; sync.fail_sync = true;
    ok &= run("sync failure", sync, Status::Error, false,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "forward", "take0", "take1", "sync0", "end_error", "sync0", "sync1", "release"});
    State end; end.fail_end = true;
    ok &= run("end failure", end, Status::Error, false,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "forward", "take0", "take1", "sync0", "end", "sync0", "sync1", "release"});
    State normal;
    ok &= run("completion", normal, Status::Ok, false,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "forward", "take0", "take1", "sync0", "end", "release"});
    State one_stopped;
    one_stopped.cancellation_policy = true;
    one_stopped.has_stop[0] = one_stopped.has_stop[1] = true;
    one_stopped.stopped[0] = true;
    ok &= run("one stopped", one_stopped, Status::Ok, false,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "forward", "take0", "take1", "sync0", "end", "release"});
    ok &= one_stopped.stop_calls[0] == 2 && one_stopped.stop_calls[1] == 2;
    State all_stopped;
    all_stopped.cancellation_policy = true;
    all_stopped.has_stop[0] = all_stopped.has_stop[1] = true;
    all_stopped.stopped[0] = all_stopped.stopped[1] = true;
    ok &= run("all stopped", all_stopped, Status::Cancelled, false, {"admit"});
    ok &= all_stopped.stop_calls[0] == 2 && all_stopped.stop_calls[1] == 2;
    State no_stop;
    no_stop.cancellation_policy = true;
    no_stop.has_stop[0] = true;
    no_stop.stopped[0] = true;
    ok &= run("empty stop", no_stop, Status::Ok, false,
              {"admit", "reserve0", "reserve1", "sync1", "stage", "forward", "take0", "take1", "sync0", "end", "release"});
    ok &= no_stop.stop_calls[0] == 2 && no_stop.stop_calls[1] == 0;
    return ok ? 0 : 1;
}
