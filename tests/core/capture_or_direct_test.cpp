// tests/core/capture_or_direct_test.cpp - a graph that finds no device memory (core/capture_or_direct.hpp): the work runs once, without a
// graph, and the windows after it do not try again before the pause is over (CPU only: the graph is a fake).
#include "basalt/core/capture_or_direct.hpp"

#include <cstdio>
#include <map>

namespace {

using basalt::core::capture_only;
using basalt::core::capture_or_direct;
using basalt::core::CaptureRun;
using basalt::core::GraphPause;

int fails = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("capture_or_direct_test: FAIL %s\n", what);
    ++fails;
}

std::string calls;   // b begin, w the work, e end, l launch, r recover

struct FakeGraph {
    bool begins = true, ends = true, launches = true, recovers = true;
    cudaError_t code = cudaSuccess;
    bool step(char c, bool ok, std::string& err) {
        calls += c;
        if (!ok) err = "refused";
        return ok;
    }
    bool begin(int, std::string& err) { return step('b', begins, err); }
    bool end(int, std::string& err) { return step('e', ends, err); }
    bool launch(int, std::string& err) { return step('l', launches, err); }
    cudaError_t status() const { return code; }
};

CaptureRun run(FakeGraph g, std::string& err, bool now = true) {
    calls.clear();
    err.clear();
    const auto work = [] { calls += 'w'; };
    const auto recover = [&](std::string& e) { calls += 'r'; if (!g.recovers) e = "refused"; return g.recovers; };
    return now ? capture_or_direct(g, 0, work, recover, err) : capture_only(g, 0, work, recover, err);
}

void one_capture() {
    std::string err;
    FakeGraph g;
    check(run(g, err) == CaptureRun::Captured && calls == "bwel" && err.empty(), "a capture with room runs as its graph, once");
    check(run(g, err, false) == CaptureRun::Captured && calls == "bwe" && err.empty(), "a capture for later launches nothing");

    g.ends = false;
    g.code = cudaErrorMemoryAllocation;
    check(run(g, err) == CaptureRun::Direct && calls == "bwerw" && err.empty(), "no memory for the graph: clear up, then run direct, no error");
    check(run(g, err, false) == CaptureRun::Direct && calls == "bwer" && err.empty(), "no memory for a later graph: the work that ran is not run again");

    g.recovers = false;
    check(run(g, err) == CaptureRun::Failed && calls == "bwer" && err == "refused", "a stream that failed stops the window");

    g.recovers = true;
    g.code = cudaErrorInvalidValue;
    check(run(g, err) == CaptureRun::Failed && calls == "bwe" && err == "refused", "another capture error is reported and nothing runs again");

    g = {};
    g.launches = false;
    check(run(g, err) == CaptureRun::Failed && calls == "bwel" && err == "refused", "a graph that does not launch is reported");
    g.code = cudaErrorMemoryAllocation;
    check(run(g, err) == CaptureRun::Failed && calls == "bwel" && err == "refused", "nor does its work run again when memory is the reason");

    g = {};
    g.begins = false;
    check(run(g, err) == CaptureRun::Failed && calls == "b" && err == "refused", "a capture that does not start runs nothing");
    g.code = cudaErrorMemoryAllocation;
    check(run(g, err) == CaptureRun::Direct && calls == "brw" && err.empty(), "no memory at the start: the work runs once, direct");
}

// Windows of three shapes on a card with room for two graphs, as a session runs them: every window's work runs once, the third
// shape's try comes back once a pause, and it takes the room as soon as there is some.
void a_session() {
    std::map<int, int> graphs;   // shape -> its launches
    GraphPause pause(4);
    int room = 2, tries = 0, warned = 0, ran = 0;
    struct Card {
        int &room, &tries, &ran;
        bool capturing = false, short_ = false;
        void work() { if (!capturing) ++ran; }
        bool begin(int, std::string&) { ++tries; return capturing = true; }
        bool end(int, std::string& err) {
            capturing = false;
            short_ = room == 0;
            if (short_) err = "out of memory";
            else --room;
            return !short_;
        }
        bool launch(int, std::string&) { return ++ran, true; }
        cudaError_t status() const { return short_ ? cudaErrorMemoryAllocation : cudaSuccess; }
    };
    const auto window = [&](int shape) {
        std::string err;
        const int before = ran;
        if (const auto it = graphs.find(shape); it != graphs.end()) {
            ++it->second, ++ran;
        } else {
            Card g{room, tries, ran};
            if (pause.take()) {
                g.work();
            } else {
                const CaptureRun r = capture_or_direct(g, 0, [&] { g.work(); }, [&](std::string&) { return warned += pause.start(), true; }, err);
                check(r != CaptureRun::Failed && err.empty(), "a window never fails for want of a graph");
                if (r == CaptureRun::Captured) graphs[shape] = 0;
            }
        }
        check(ran == before + 1, "a window's work runs once");
    };
    for (const int s : {1, 2, 3}) window(s);
    check(graphs.size() == 2 && tries == 3 && warned == 1, "the third shape finds no room, and says it once");
    for (int i = 0; i < 4; ++i) window(3);
    check(tries == 3, "no try while the pause holds");
    for (const int s : {1, 2}) window(s);
    check(graphs[1] == 1 && graphs[2] == 1, "the shapes that have a graph keep it");
    window(3);
    check(tries == 4 && warned == 1 && graphs.size() == 2, "one more try after the pause, without a second warning");
    room = 1;
    pause.reset();
    window(3);
    check(tries == 5 && graphs.size() == 3, "graphs given back: the next window takes the room");
}

}  // namespace

int main() {
    one_capture();
    a_session();
    if (fails == 0) std::printf("capture_or_direct_test: ok\n");
    return fails == 0 ? 0 : 1;
}
