// tests/program/drawn_rows_test.cpp - (Lapilli) DecodeRequest::drawn_rows (CPU only): which rows a drawn draft decides, and the
// server's two decode loops (a request alone, a batch slot) over a toy model whose drafter draws its drafts. The reply follows
// the model's distribution with it (the default) and under Basalt's rules (--exp drawn_rows=0), which give up copies for that; a
// session that left a row untested when a copy of the text or a grammar took its draft's place, as up to v0.18, would not. With
// it, windows of drafts write the same text at any width, alone or beside other slots. A request with a seed draws no draft:
// its text is the same either way.
#include "session_runtime.hpp"
#include "slot_window.hpp"
#include "basalt/core/diag_names.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/model/drawn_rows.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace basalt::program::serve;
namespace grammar = basalt::program::grammar;
using basalt::kernels::SamplerParams;
using basalt::model::DecodeRequest;
using basalt::model::Result;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                                  \
    do {                                                                                          \
        if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

uint32_t mulhi(uint32_t a, uint32_t b) { return (uint32_t) (((uint64_t) a * (uint64_t) b) >> 32); }

enum : uint32_t { kPick = 0, kDraft = 1, kKeep = 2 };   // philox.cuh's purposes

// Mirrors basalt::kernels::philox_uniform in src/kernels/cuda/philox.cuh.
double uniform(uint64_t seed, uint64_t counter, uint32_t purpose) {
    uint32_t c0 = (uint32_t) counter, c1 = (uint32_t) (counter >> 32), c2 = (uint32_t) seed, c3 = (uint32_t) (seed >> 32);
    for (uint32_t i = 0; i < 10; ++i) {
        const uint32_t hi0 = mulhi(0x9E3779B9u, c0), lo0 = 0x9E3779B9u * c0;
        const uint32_t hi1 = mulhi(0xBB67AE85u, c2), lo1 = 0xBB67AE85u * c2;
        const uint32_t n0 = hi1 ^ c1 ^ i, n2 = hi0 ^ c3 ^ purpose;
        c0 = n0;
        c1 = lo1;
        c2 = n2;
        c3 = lo0;
    }
    return (double) (c0 >> 8) / 16777216.0;
}

constexpr int kVocab = 9, kEnd = 8;   // "a" .. "h", and the end token, which the toy never writes
using Law = std::array<double, kVocab>;

// A token is followed by one of four: mostly the next letter, so the text repeats itself and lookups copy it.
Law followers(int32_t x, const std::array<double, 4>& share) {
    constexpr int kStep[4] = {1, 2, 3, 5};
    Law l{};
    for (int i = 0; i < 4; ++i) l[(size_t) ((x + kStep[i]) % kEnd)] = share[(size_t) i];
    return l;
}
Law model_law(int32_t x) { return followers(x, {0.75, 0.12, 0.08, 0.05}); }
Law draft_law(int32_t x) { return followers(x, {0.30, 0.28, 0.24, 0.18}); }

int32_t draw(const Law& l, double u) {
    double mass = 0.0, cum = 0.0;
    for (double v : l) mass += v;
    int32_t last = 0;
    for (int32_t i = 0; i < kVocab; ++i) {
        if (l[(size_t) i] <= 0.0) continue;
        cum += l[(size_t) i];
        last = i;
        if (u * mass < cum) break;
    }
    return last;
}

// drawn_pick (sampler_tail.cuh): the draft kept with min(1, p / q), else the residual (p - q)+
int32_t tested(const Law& p, const Law& q, int32_t d, uint64_t seed, uint64_t counter) {
    const double pd = p[(size_t) d], qd = q[(size_t) d];
    if (pd >= qd || uniform(seed, counter, kKeep) * qd < pd) return d;
    Law rest{};
    for (size_t i = 0; i < kVocab; ++i) rest[i] = std::max(p[i] - q[i], 0.0);
    return draw(rest, uniform(seed, counter, kPick));
}

struct ToySession final : basalt::model::ModelSession {
    int widest = 8;
    uint64_t clock = 20261227;   // an unseeded request's seed is the clock's: here one the test sets
    bool untested = false;       // as up to v0.18: a draft is tested only in a window of drafts
    // what the last window drew with, and the last block of drafts, drawn after `anchor` at `pos`: one window's
    SamplerParams last{};
    int64_t pos = -1;
    int32_t anchor = -1;
    int made = 0;
    int32_t block[8] = {};
    std::vector<int32_t> fed, picks;   // the last window's tokens and its rows' picks
    int64_t first = 0;                 // and its first position
    std::vector<int32_t> said;         // the conversation as the kept rows wrote it: the token of each position
    // what the windows were: by the drafts' own tokens or others behind them, of one row under a draft, their widths, the
    // rows kept
    int64_t windows = 0, copies = 0, lone = 0, rows = 0, kept_rows = 0;

    bool drawing() const { return last.draw_drafts && !last.greedy && last.temperature > 0.0f; }
    uint64_t seed() const { return last.draw_drafts ? clock : last.seed; }

    Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    Result set_logit_bias(const float*) override { return {}; }
    bool timed_windows() const override { return false; }   // the windows' widths follow the drafts alone, not the clock
    int max_window() const override { return widest; }
    bool copy_drafts() const override { return true; }

    Result decode_window(const DecodeRequest& r) override {
        last = SamplerParams{};
        last.greedy = true;
        if (r.sampling) last = *r.sampling;
        const int n = pos == r.pos && anchor == r.tokens[0] ? made : 0;
        made = 0;
        int same = 0;
        while (same < n && same + 1 < r.n_tokens && r.tokens[same + 1] == block[same]) ++same;
        // without drawn_rows: the window's drafts, as far as they are the drafter's (the sessions' rule then)
        const int drawn = r.drawn_rows && !untested ? basalt::model::drawn_rows(r, block, n) : r.drawn_drafts && drawing() ? same : 0;
        fed.assign(r.tokens, r.tokens + r.n_tokens);
        picks.clear();
        first = r.pos;
        for (int t = 0; t < r.n_tokens; ++t) {
            const Law p = model_law(r.tokens[t]);
            const uint64_t at = last.counter + (uint64_t) t;
            picks.push_back(t < drawn ? tested(p, draft_law(r.tokens[t]), block[t], seed(), at) : draw(p, uniform(seed(), at, kPick)));
        }
        if (r.row_tokens) std::copy(picks.begin(), picks.end(), r.row_tokens);
        else if (r.next_token) *r.next_token = picks.back();
        ++windows;
        rows += r.n_tokens;
        copies += n > 0 && same + 1 < r.n_tokens;
        lone += n > 0 && r.n_tokens == 1;
        return {};
    }
    Result resample_row(int row, const uint32_t* allow, const float* bias, int32_t& token) override {
        Law p = model_law(fed[(size_t) row]);
        for (int32_t i = 0; i < kVocab; ++i)
            if (allow && (allow[i >> 5] >> (i & 31) & 1u) == 0) p[(size_t) i] = 0.0;
        token = draw(p, uniform(seed(), basalt::core::redraw_counter(last.counter + (uint64_t) row, allow != nullptr, bias != nullptr), kPick));
        picks[(size_t) row] = token;
        return {};
    }
    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        for (int i = 0; i < n; ++i) {
            ToySession& s = *static_cast<ToySession*>(sessions[i]);
            s.kept_rows += kept[i];
            s.said.resize((size_t) (s.first + 1 + kept[i]));
            std::copy(s.picks.begin(), s.picks.begin() + kept[i], s.said.end() - kept[i]);
        }
        return {};
    }
    // A block of 8 drafts, one for each row of the widest window, so that every place of the reply has its draft. Each is
    // drawn with the number of its own position, as the drafters on the card do.
    Result draft_begin(int32_t a, int64_t p, int n) override {
        anchor = a;
        pos = p;
        made = n > 0 ? 8 : 0;
        int32_t x = a;
        for (int i = 0; i < made; ++i) {
            const Law q = draft_law(x);
            x = block[i] = drawing() ? draw(q, uniform(seed(), (uint64_t) (p + 1 + i), kDraft))
                                     : (int32_t) (std::max_element(q.begin(), q.end()) - q.begin());
        }
        return {};
    }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        n = std::min(made, max_n);
        for (int i = 0; i < n; ++i) {
            const Law q = draft_law(i == 0 ? anchor : block[i - 1]);
            ids[i] = block[i];
            conf[i] = (float) *std::max_element(q.begin(), q.end());   // the best candidate's share, whichever was drawn
        }
        return {};
    }
};

struct ToyModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    ToyModel() { d.n_vocab = kVocab; }
    const basalt::model::ModelDesc& desc() const override { return d; }
    Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    Result attach(const basalt::model::LoadRequest&, std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Server {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::vector<ToySession*> toys;
    std::unique_ptr<SessionRuntime> rt;

    Server(int slots, bool on, int lookup, int64_t context) {
        opts.batch = slots;
        opts.max_context = context;
        opts.suffix_draft = lookup;
        opts.prompt_cache = 0;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_slots = 0;
        opts.grammar = false;
        basalt::core::diagnostic_names().exp["drawn_rows"] = on ? 1 : 0;
        started.model = std::make_unique<ToyModel>();
        for (int b = 0; b < slots; ++b) {
            auto s = std::make_unique<ToySession>();
            toys.push_back(s.get());
            started.sessions.push_back(std::move(s));
        }
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        CHECK(rt->init_before_input() == 0);
        std::vector<std::string> bytes;
        for (char c = 'a'; c < 'a' + kEnd; ++c) bytes.push_back(std::string(1, c));
        bytes.emplace_back();
        rt->grammar_vocab.emplace();
        rt->grammar_vocab->vocab = std::make_shared<const grammar::Vocab>(bytes, std::vector<int32_t>{kEnd});
    }
};

struct Ask {
    bool seeded = false;
    int lookup = 3, limit = 8;
    const char* bnf = nullptr;
    int64_t tokens = 400;
    int32_t from = 7;   // the prompt's last letter
};

constexpr const char* kHalves = "root::=([a-h][a-d])*";   // every second letter one of the first four

// The first letters once each: nothing in them for a lookup, so the first window, which no draft came before, is of one row.
std::vector<int32_t> prompt(const Ask& a) {
    std::vector<int32_t> ids;
    for (int32_t i = 0; i <= a.from; ++i) ids.push_back(i);
    return ids;
}

std::string grammar_words(const Ask& a) { return std::string("{\"kind\":\"gbnf\",\"bnf\":\"") + a.bnf + "\"}"; }

std::vector<int32_t> reply(const ToySession& t, const Ask& a) {
    const size_t n = prompt(a).size();
    CHECK(t.said.size() == n + (size_t) a.tokens);
    return {t.said.begin() + (std::ptrdiff_t) std::min(n, t.said.size()), t.said.end()};
}

// A batch slot at the start of its reply, as an admission leaves it.
void admit(Server& s, int b, const Ask& a) {
    Runtime::BSlot& sl = s.rt->bs[(size_t) b];
    sl = Runtime::BSlot{};
    sl.active = true;
    sl.ids = prompt(a);
    sl.x = sl.ids.back();
    sl.ids.pop_back();
    sl.p = (int64_t) sl.ids.size();
    sl.max_new = a.tokens;
    sl.t0 = Clock::now();
    if (a.lookup > 0) {
        sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(a.lookup, 64, (size_t) s.opts.max_context + 4096, s.rt->lookup_fill_cap());
        sl.sfx->sync_and_append(sl.ids.data(), sl.ids.size(), sl.x, nullptr);
    }
    if (a.bnf) {
        sl.guard = std::make_unique<grammar::Guard>(*s.rt->grammar_vocab);
        CHECK(sl.guard->begin(grammar_words(a), nullptr, 0, s.err) && sl.guard->on());
    }
    SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 1.0f;
    sp.draw_drafts = !a.seeded;
    sp.seed = 7;
    s.rt->slot_sampling[(size_t) b] = sp;
}

// The replies of slots that decode in the same rounds, which share the batch's rows among their windows.
std::vector<std::vector<int32_t>> round_replies(Server& s, const std::vector<Ask>& asks) {
    for (size_t b = 0; b < asks.size(); ++b) admit(s, (int) b, asks[b]);
    const auto running = [&] { return std::any_of(s.rt->bs.begin(), s.rt->bs.end(), [](const Runtime::BSlot& sl) { return sl.active; }); };
    while (running())
        if (!s.rt->next_batch_window()) { CHECK(!"a round"); break; }
    std::vector<std::vector<int32_t>> out;
    for (size_t b = 0; b < asks.size(); ++b) out.push_back(reply(*s.toys[b], asks[b]));
    return out;
}

// One slot's reply in windows of `limit` rows at most.
std::vector<int32_t> slot_reply(Server& s, const Ask& a) {
    admit(s, 0, a);
    for (const char* fin = nullptr; fin == nullptr;) {
        SlotWin w;
        w.emitted = true;   // nothing of it to a client
        s.rt->slot_window_begin(0, w, a.limit);
        CHECK(s.toys[0]->decode_window(w.d).ok());
        if (!s.rt->slot_window_finish(0, w)) { CHECK(!"a slot's window"); break; }
        fin = w.fin;
    }
    return reply(*s.toys[0], a);
}

// The reply of a request alone, from its line to its end.
std::vector<int32_t> solo_reply(Server& s, const Ask& a) {
    s.toys[0]->widest = a.limit;
    std::string line = "GEN " + std::to_string(a.tokens) + " temperature=1";
    if (a.seeded) line += " seed=7";
    if (a.bnf) line += " grammar=" + grammar_words(a);
    const std::vector<int32_t> ids = prompt(a);
    for (size_t i = 0; i < ids.size(); ++i) line += (i == 0 ? " " : ",") + std::to_string(ids[i]);
    s.rt->in_lines.push_back(line);
    CHECK(s.rt->dispatch() == Flow::next);
    return reply(*s.toys[0], a);
}

// How far replies are from the model's law, in standard deviations: over their tokens, how often the likeliest token came
// against the sum of its chances (each token's under the grammar of its place).
struct Far {
    double came = 0.0, due = 0.0, var = 0.0;
    void add(const std::vector<int32_t>& text, const Ask& a) {
        int32_t x = a.from;
        for (size_t i = 0; i < text.size(); ++i) {
            Law p = model_law(x);
            if (a.bnf && i % 2 == 1) std::fill(p.begin() + 4, p.end(), 0.0);
            const size_t top = (size_t) (std::max_element(p.begin(), p.end()) - p.begin());
            double mass = 0.0;
            for (double v : p) mass += v;
            const double chance = p[top] / mass;
            came += text[i] == (int32_t) top;
            due += chance;
            var += chance * (1.0 - chance);
            x = text[i];
        }
    }
    double deviations() const { return (came - due) / std::sqrt(std::max(var, 1.0)); }
};

// Row t is tested when the window's tokens before it are the drafts before its own: neither how many rows the window has nor
// the tokens after row t change that. No row is under a request that draws none.
void test_rows() {
    SamplerParams sp;
    sp.greedy = false;
    sp.temperature = 0.7f;
    sp.draw_drafts = true;
    int32_t out[5];
    const auto digits = [](int v, int32_t* to, int n) {
        for (int i = 0; i < n; ++i, v /= 3) to[i] = v % 3;
    };
    DecodeRequest r;
    r.sampling = &sp;
    r.drawn_rows = true;
    int32_t tokens[5] = {7}, drafts[4];
    r.tokens = tokens;
    int64_t wrong = 0, rows = 0;
    for (int w = 0; w < 81; ++w) {
        digits(w, tokens + 1, 4);
        for (int d = 0; d < 81; ++d) {
            digits(d, drafts, 4);
            for (int n = 0; n <= 4; ++n)
                for (int T = 1; T <= 5; ++T) {
                    r.n_tokens = T;
                    r.row_tokens = T > 1 ? out : nullptr;
                    r.next_token = T > 1 ? nullptr : out;
                    const int tested_rows = basalt::model::drawn_rows(r, drafts, n);
                    for (int t = 0; t < T; ++t, ++rows)
                        wrong += (t < tested_rows) != (t < n && std::equal(drafts, drafts + t, tokens + 1));
                }
        }
    }
    CHECK(wrong == 0 && rows == 81 * 81 * 5 * 15);
    const auto none = [&](const char* what, const DecodeRequest& q) {
        if (basalt::model::drawn_rows(q, tokens + 1, 4) == 0) return;
        std::fprintf(stderr, "FAIL a row under a drawn draft: %s\n", what);
        ++g_fail;
    };
    CHECK(basalt::model::drawn_rows(r, tokens + 1, 4) == 4);
    DecodeRequest q = r;
    q.drawn_rows = false;
    none("the window does not ask for it", q);
    q = r;
    q.row_tokens = nullptr;
    q.next_token = out;
    none("the last of several rows alone is picked", q);
    q = r;
    q.sampling = nullptr;
    none("no sampling", q);
    for (int k = 0; k < 3; ++k) {
        SamplerParams other = sp;
        if (k == 0) other.draw_drafts = false;
        if (k == 1) other.greedy = true;
        if (k == 2) other.temperature = 0.0f;
        q = r;
        q.sampling = &other;
        none(k == 0 ? "a seed fixes the reply" : k == 1 ? "greedy" : "temperature 0", q);
    }
}

// Replies that repeat themselves, where lookups take windows from the drafts, free and under a grammar: a long one in a slot,
// many short ones alone (over a long text a lookup's match is long, and takes the window whatever the draft says). Three ways:
// Basalt's rules, ours, and ours over a session that leaves rows untested, where the defect must show.
void test_law() {
    enum Way { kBasalt, kOurs, kUntested, kWays };
    for (const bool solo : {false, true}) {
        for (const char* bnf : {(const char*) nullptr, kHalves}) {
            double z[kWays] = {}, kept[kWays] = {};
            for (int way = 0; way < kWays; ++way) {
                Server s(1, way != kBasalt, 3, 400000);
                ToySession& t = *s.toys[0];
                t.untested = way == kUntested;
                Ask a;
                a.bnf = bnf;
                a.tokens = solo ? 400 : 80000;
                Far far;
                for (int i = 0; i < (solo ? 120 : 1); ++i, ++t.clock) far.add(solo ? solo_reply(s, a) : slot_reply(s, a), a);
                z[way] = far.deviations();
                kept[way] = (double) t.kept_rows / (double) t.windows;
                std::fprintf(stderr, "law: %s, %s, %s: %+.1f standard deviations; %.3f tokens of %.2f rows a window, %lld windows of other tokens, %lld of one row\n",
                             solo ? "alone" : "a slot", bnf ? "grammar" : "free", way == kBasalt ? "Basalt's rules" : way == kOurs ? "drawn_rows" : "untested",
                             z[way], kept[way], (double) t.rows / (double) t.windows, (long long) t.copies, (long long) t.lone);
                if (way != kBasalt) CHECK(t.copies > 500);
            }
            CHECK(std::fabs(z[kBasalt]) < 4.0);
            CHECK(std::fabs(z[kOurs]) < 4.0);
            CHECK(std::fabs(z[kUntested]) > 5.0);   // the defect, or this test sees nothing
            CHECK(kept[kOurs] > kept[kBasalt]);     // what the copies given up were worth
        }
    }
}

// Every place of these replies has a draft of its own, so a row's token depends on its place alone: windows of any width write
// the same text, alone or beside other slots. Under Basalt's rules, where a window's last row has no draft, they do not.
void test_widths() {
    for (const char* bnf : {(const char*) nullptr, kHalves}) {
        for (int on = 0; on < 2; ++on) {
            Ask a;
            a.bnf = bnf;
            a.lookup = 0;
            std::vector<std::vector<int32_t>> texts;
            for (int limit : {8, 5, 3, 2}) {
                a.limit = limit;
                Server slot(1, on != 0, 0, 4096), alone(1, on != 0, 0, 4096);
                texts.push_back(slot_reply(slot, a));
                texts.push_back(solo_reply(alone, a));
            }
            Ask b = a, c = a;
            b.from = 5;
            b.tokens = 250;
            c.seeded = true;
            Server three(3, on != 0, 0, 4096);
            texts.push_back(round_replies(three, {b, a, c})[1]);
            const auto differ = std::count_if(texts.begin(), texts.end(), [&](const auto& t) { return t != texts[0]; });
            std::fprintf(stderr, "widths: %s, drawn_rows=%d: %d of %zu replies differ\n", bnf ? "grammar" : "free", on, (int) differ, texts.size());
            CHECK(on ? differ == 0 : differ > 0);
        }
    }
}

// A request with a seed draws no draft: either way its text is the plain draw of each token in turn.
void test_seeded() {
    for (const char* bnf : {(const char*) nullptr, kHalves}) {
        Ask a;
        a.seeded = true;
        a.bnf = bnf;
        std::vector<int32_t> plain;
        int32_t x = a.from;
        for (uint64_t i = 0; i < (uint64_t) a.tokens; ++i) {
            Law p = model_law(x);
            x = draw(p, uniform(7, i, kPick));
            if (bnf && i % 2 == 1 && x >= 4) {
                std::fill(p.begin() + 4, p.end(), 0.0);
                x = draw(p, uniform(7, basalt::core::redraw_counter(i, true, false), kPick));
            }
            plain.push_back(x);
        }
        for (int on = 0; on < 2; ++on) {
            for (int limit : {2, 8}) {
                a.limit = limit;
                Server slot(1, on != 0, 3, 4096), alone(1, on != 0, 3, 4096), two(2, on != 0, 3, 4096);
                CHECK(slot_reply(slot, a) == plain);
                CHECK(solo_reply(alone, a) == plain);
                Ask b = a;
                b.seeded = false;
                CHECK(round_replies(two, {b, a})[1] == plain);
            }
        }
    }
}

}  // namespace

int main() {
    // a request alone writes a line for each token to stdout: they go to a file, and this test's own words to stderr
    const std::filesystem::path lines = std::filesystem::current_path() / "drawn_rows_test.txt";
    CHECK(std::freopen(lines.string().c_str(), "w", stdout) != nullptr);
    test_rows();
    test_law();
    test_widths();
    test_seeded();
    std::fclose(stdout);
    std::error_code ec;
    std::filesystem::remove(lines, ec);
    if (g_fail) return 1;
    std::fprintf(stderr, "drawn_rows_test: ok\n");
    return 0;
}
