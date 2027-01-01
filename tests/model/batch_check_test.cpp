// tests/model/batch_check_test.cpp - the batch check (model/batch_check.hpp) on a fake session, three modes, CPU only.
// sound: a window's state moves at once. late commit: a window's commit is applied only by the next window or batch, and a
// prompt read from position 0 does not apply it, so a commit left open lands in the next prompt's state (the fault of the
// settle fix). late commit after batch calls only: alone windows are sound, so the alone passes repeat; the commit of a batch
// call lands late, so the control pass (the company pass again, from a fresh start) starts with the company pass's last
// commit pending and differs from it. Only the control pass shows that mode, so the check must count it.
// (Lapilli) The mixed check, on sessions that share the windows' scratch: a turn read beside rounds must find its session's last window finished.
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace basalt::model;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// overwrite: a split pipeline's stage 1 reads the card-1 hand-off buffer when its rows are kept, so a stage 0 that runs
// beside it (the overlapped pass) has already overwritten the buffer, and the stage 1 rows differ. The staged pass, with
// no stage 0 in between, reads its own values and stays bitwise the company pass.
enum class Mode { Sound, LateCommit, LateAfterBatch, Overwrite };

constexpr int kVocab = 32;
constexpr int kCap = 4;
constexpr uint64_t kSeed = 1469598103934665603ull;

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h * 1099511628211ull;
}

class Fake;

struct Engine {
    Mode mode = Mode::Sound;
    bool last_batch = false;                 // the last window call was decode_batch (not decode_window)
    std::vector<std::pair<Fake*, uint64_t>> pending;   // commits not yet applied: session and its window's digest
    uint64_t card1[kCap] = {};               // the card-1 hand-off buffer of a split pipeline, shared by the calls
};

class Fake : public ModelSession {
public:
    Fake(Engine& e, int id) : e_(e), id_(id) {}

    int batch_rows() const override { return kCap; }
    bool split_pipeline_capable() const override { return true; }
    bool split_pipeline_overlap_check() const override { return true; }

    // stage 0 settles the state and hands its value to card 1; stage 1 computes the rows from the value it was given
    Result decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        (void) reqs;
        apply_pending();
        e_.last_batch = true;
        for (int i = 0; i < n; ++i) {
            Fake* f = static_cast<Fake*>(sessions[i]);
            f->staged_ = f->h_;
            e_.card1[i] = f->h_;   // the hand-off value: the state the company pass computes from
        }
        return {};
    }

    Result decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        for (int i = 0; i < n; ++i) {
            Fake* f = static_cast<Fake*>(sessions[i]);
            f->s1_index_ = i;
            f->s1_req_ = &reqs[i];
            if (e_.mode != Mode::Overwrite) {   // the rows now; in the overwrite mode at the kept step
                f->compute_from(f->staged_, reqs[i]);
                f->s1_req_ = nullptr;
            }
        }
        return {};
    }

    Result prefill_chunk(const PrefillRequest& r) override {
        if (r.pos == 0) h_ = kSeed;   // a read from position 0 zeroes the state; it does not apply pending commits
        for (int i = 0; i < r.n_tokens; ++i) h_ = mix(h_, (uint64_t) r.tokens[i]);
        return {};
    }

    Result decode_window(const DecodeRequest& r) override {
        apply_pending();
        e_.last_batch = false;
        compute(r);
        return {};
    }

    Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        apply_pending();
        e_.last_batch = true;
        for (int i = 0; i < n; ++i) static_cast<Fake*>(sessions[i])->compute(reqs[i]);
        return {};
    }

    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        (void) kept;
        for (int i = 0; i < n; ++i) {
            Fake* f = static_cast<Fake*>(sessions[i]);
            if (f->s1_req_) {   // overwrite mode: the rows of a stage 1 are computed from the hand-off buffer as it is now
                f->compute_from(e_.card1[f->s1_index_], *f->s1_req_);
                f->s1_req_ = nullptr;
            }
            const bool late = e_.mode == Mode::LateCommit || (e_.mode == Mode::LateAfterBatch && e_.last_batch);
            if (late)
                e_.pending.emplace_back(f, f->digest_);
            else
                f->h_ = mix(f->h_, f->digest_);
        }
        return {};
    }

private:
    void apply_pending() {
        for (auto& p : e_.pending) p.first->h_ = mix(p.first->h_, p.second);
        e_.pending.clear();
    }

    // the window's rows: each row's logits and pick follow the state, the row's token and its position
    void compute(const DecodeRequest& r) { compute_from(h_, r); }

    void compute_from(uint64_t base, const DecodeRequest& r) {
        uint64_t rs = base;
        uint64_t d = kSeed;
        for (int j = 0; j < r.n_tokens; ++j) {
            rs = mix(rs, (uint64_t) r.tokens[j] * 131 + (uint64_t) (r.pos + j));
            int best = 0;
            float best_v = -1.0f;
            for (int v = 0; v < kVocab; ++v) {
                const float val = (float) (mix(rs, (uint64_t) v) % 100003) / 100003.0f;
                if (r.logits) r.logits[(size_t) j * kVocab + (size_t) v] = val;
                if (val > best_v) {
                    best_v = val;
                    best = v;
                }
            }
            if (r.row_tokens) r.row_tokens[j] = best;
            d = mix(d, (uint64_t) best);
        }
        digest_ = d;
    }

    Engine& e_;
    int id_;
    uint64_t h_ = kSeed;
    uint64_t digest_ = kSeed;
    uint64_t staged_ = 0;                       // stage 0's value for this session's window
    const DecodeRequest* s1_req_ = nullptr;     // a stage 1 whose rows are not computed yet
    int s1_index_ = 0;                          // its position in the call
};

std::vector<int32_t> make_prompt() {
    std::vector<int32_t> p(64);
    for (size_t i = 0; i < p.size(); ++i) p[i] = (int32_t) ((i * 13 + 5) % kVocab);
    return p;
}

Result run(Mode mode, BatchCheck& out) {
    Engine e;
    e.mode = mode;
    std::vector<Fake> sessions;
    sessions.reserve(4);
    for (int i = 0; i < 4; ++i) sessions.emplace_back(e, i);
    ModelSession* ss[4] = {&sessions[0], &sessions[1], &sessions[2], &sessions[3]};
    const std::vector<int32_t> prompt = make_prompt();
    return check_batch(ss, 4, prompt, 3, kVocab, out);
}

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

// (Lapilli) What a window leaves (the drafter's history) is finished by the session's next call, through the one scratch the windows use too.
// `early`: beside_begin finishes it on the thread of the windows; else the read's worker does, and waits there for a window to come by.
struct Shared {
    bool early = true;
    std::atomic<uint64_t> scratch{0};
    std::atomic<int> windows{0};
    std::thread::id serving = std::this_thread::get_id();
};

class Turns : public ModelSession {
public:
    Turns(Shared& s, int chunk) : s_(s), chunk_(chunk) {}
    int batch_rows() const override { return 8; }
    int prefill_window_rows() const override { return chunk_; }
    int max_window() const override { return 8; }
    Result beside_begin(int64_t) override {
        if (s_.early) settle();
        return {};
    }
    Result prefill_chunk(const PrefillRequest& r) override {
        settle();
        if (r.pos == 0) h_ = hist_ = kSeed;
        for (int i = 0; i < r.n_tokens; ++i) {
            h_ = mix(h_, (uint64_t) r.tokens[i]);
            hist_ = mix(hist_, (uint64_t) r.tokens[i]);
        }
        if (r.beside) meet(s_.windows.load());   // no chunk so short that no round runs beside it
        return {};
    }
    Result decode_window(const DecodeRequest& r) override {
        settle();
        const uint64_t base = through(h_, false);
        for (int j = 0; j < r.n_tokens; ++j) {
            const uint64_t row = mix(base, (uint64_t) r.tokens[j] * 131 + (uint64_t) (r.pos + j));
            for (int v = 0; r.logits && v < kVocab; ++v) r.logits[(size_t) j * kVocab + (size_t) v] = (float) (mix(row, (uint64_t) v) % 100003);
            if (r.row_tokens) r.row_tokens[j] = (int32_t) (row % kVocab);
            if (j == 0) kept_ = row;
        }
        s_.windows.fetch_add(1);
        return {};
    }
    Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        for (int i = 0; i < n; ++i) (void) sessions[i]->decode_window(reqs[i]);
        std::this_thread::sleep_for(std::chrono::microseconds(100));   // not thousands of rounds beside one read
        return {};
    }
    Result decode_kept(ModelSession* const* sessions, const int*, int n) override {
        for (int i = 0; i < n; ++i) {
            Turns* t = static_cast<Turns*>(sessions[i]);
            t->h_ = mix(t->h_, t->kept_);
            t->pending_ = true;
        }
        return {};
    }
    Result draft_begin(int32_t anchor, int64_t, int n) override {
        settle();
        anchor_ = anchor;
        made_ = n;
        return {};
    }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        n = std::min(made_, max_n);
        for (int i = 0; i < n; ++i) ids[i] = (int32_t) (mix(hist_, (uint64_t) (anchor_ + i)) % kVocab), conf[i] = 0.5f;
        return {};
    }

private:
    // on a read's worker: until a window more than `seen` has run, or 5 ms
    void meet(int seen) const {
        if (std::this_thread::get_id() == s_.serving) return;
        const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(5);
        while (s_.windows.load() == seen && std::chrono::steady_clock::now() < end) std::this_thread::yield();
    }
    // a value's way through the scratch, where what a window left stays until another window has come by
    uint64_t through(uint64_t v, bool lingers) {
        s_.scratch.store(v);
        if (lingers) meet(s_.windows.load());
        return s_.scratch.load();
    }
    void settle() {
        if (!pending_) return;
        pending_ = false;
        hist_ = mix(hist_, through(kept_, true));
    }

    Shared& s_;
    int chunk_;
    uint64_t h_ = kSeed, hist_ = kSeed, kept_ = 0;
    bool pending_ = false;
    int32_t anchor_ = 0;
    int made_ = 0;
};

Result run_turns(bool early, int chunk, BatchCheck& out) {
    Shared shared;
    shared.early = early;
    Turns a(shared, chunk), b(shared, chunk), c(shared, chunk);
    ModelSession* ss[3] = {&a, &b, &c};
    return check_mixed(ss, 3, make_prompt(), kVocab, out);
}
}  // namespace

int main() {
    {
        BatchCheck out;
        const Result r = run(Mode::Sound, out);
        check(r.ok(), "sound: the check runs");
        check(out.compared > 0, "sound: windows were compared");
        check(out.differ == 0 && out.unstable == 0 && out.control_differ == 0, "sound: no difference in any pass");
        check(!out.failed(), "sound: the check passes");
        check(contains(out.report, "control pass (company again): "), "sound: the report has the control pass line");
        check(contains(out.summary(), "0 differ in the control pass: PASSED"), "sound: the summary names the control count, PASSED");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::Sound, out);
        check(r.ok(), "staged: the check runs");
        check(contains(out.report, "staged pass (stage 0 then stage 1 per call): "), "staged: the staged pass runs");
        check(out.staged_differ == 0, "staged: stage 0 then stage 1 equals decode_batch (0 differ)");
        check(contains(out.report, "overlapped pass (stage 0 beside"), "staged: the overlapped pass runs");
        check(out.overlap_differ == 0, "staged: the overlapped pass is bitwise the alone run");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::Overwrite, out);
        check(r.ok(), "overwritten hand-off: the check runs");
        check(out.differ == 0 && out.control_differ == 0 && out.staged_differ == 0,
              "overwritten hand-off: the alone, control and staged passes agree");
        check(out.overlap_differ > 0, "overwritten hand-off: the overlapped pass differs");
        const std::string needle = ", " + std::to_string(out.overlap_differ) + " differ in the overlapped pass, ";
        check(out.summary().find(needle) != std::string::npos, "overwritten hand-off: the summary names the overlapped count");
        check(out.failed(), "overwritten hand-off: the check fails");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::LateCommit, out);
        check(r.ok(), "late commit: the check runs");
        check(out.failed(), "late commit: the check fails");
        check(out.unstable > 0, "late commit: a session does not repeat itself alone");
        check(out.control_differ > 0, "late commit: the control pass differs");
        check(contains(out.summary(), "differ in the control pass: FAILED"), "late commit: the summary names the control count, FAILED");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::LateAfterBatch, out);
        check(r.ok(), "late commit after batch calls: the check runs");
        check(out.unstable == 0, "late commit after batch calls: alone windows repeat");
        check(out.differ == 0, "late commit after batch calls: the first company pass matches the alone windows");
        check(out.control_differ > 0, "late commit after batch calls: only the control pass shows it");
        check(out.failed(), "late commit after batch calls: the check fails through the control count");
        check(contains(out.summary(), "differ in the control pass: FAILED"), "late commit after batch calls: the summary names the control count");
    }
    {
        BatchCheck out;
        const Result r = run_turns(/*early=*/true, 1024, out);
        check(r.ok() && out.differ == 0 && out.compared > 24, "turns: a session's last window finished before the worker, nothing differs");
        check(contains(out.report, "mixed: a prompt of ") && contains(out.report, "resumed: 12 turns of 24 tokens read beside ") &&
                  contains(out.report, "0 first windows and the drafts after 0 DIFFER (48 drafts made)"),
              "turns: both parts of the mixed check run and say what they compared");
    }
    {
        BatchCheck out;
        const Result r = run_turns(/*early=*/false, 1024, out);
        check(r.ok() && out.differ > 0 && !contains(out.report, "the drafts after 0 DIFFER"),
              "turns: finished by the worker beside the rounds, the drafts differ");
        check(!contains(out.report, "mixed round "), "turns: the long prompt's part alone does not see it");
    }
    {
        BatchCheck out;
        const Result r = run_turns(/*early=*/true, 256, out);
        check(r.ok() && out.differ == 0 && contains(out.report, "resumed: not run"), "turns: a model of short chunks says that they did not run");
    }
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
