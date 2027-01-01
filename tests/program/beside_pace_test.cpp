// tests/program/beside_pace_test.cpp - concurrent prompt read pacing: step budget floor, depth-scaled slice cost,
// capped credit refills, wait-budget scheduling, yield isolation, and unpaced stop/drain behavior (CPU only).
#include "basalt/model/beside.hpp"

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

namespace {

int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}

void reset_beside_state() {
    basalt::model::beside_yield().store(false, std::memory_order_release);
    basalt::model::beside_unpaced().store(false, std::memory_order_release);
    basalt::model::beside_need().store(0, std::memory_order_release);
    basalt::model::beside_credit().store(0, std::memory_order_release);
}

void test_step_tokens() {
    using basalt::model::kStepTokens;
    using basalt::model::step_tokens;

    check(step_tokens(0, kStepTokens) == 2048, "zero decode rows grant the full default step");
    check(step_tokens(64, kStepTokens) == 1984, "normal decode rows subtract from default step");
    check(step_tokens(320, kStepTokens) == 1728, "wide batch within 3/4 of step subtracts cleanly");
    check(step_tokens(16, 256) == 240, "small STQ step subtracts one-slot decode rows");
    check(step_tokens(64, 256) == 192, "small STQ step subtracts four-slot decode rows");
    check(step_tokens(192, 256) == 64, "decode rows at 3/4 of step land on the 1/4 floor");
    check(step_tokens(256, 256) == 64, "decode rows equal to step keep a positive floor instead of livelocking");
    check(step_tokens(512, 256) == 64, "decode rows exceeding step keep the positive floor");
    check(step_tokens(10, 1) == 1, "unit step keeps a floor of at least one token");
    check(step_tokens(-16, 256) == 256, "negative decode rows clamp to zero used");
    check(step_tokens(0, 0) == 0 && step_tokens(16, -8) == 0, "non-positive step returns zero");
}

void test_slice_cost() {
    using basalt::model::beside_slice_cost;
    using basalt::model::kDepthCostScale;
    using basalt::model::kMaxDepthMultiplier;

    check(beside_slice_cost(0, 2, 52, 0) == 0, "zero rows cost nothing");
    check(beside_slice_cost(2048, 0, 52, 0) == 0, "zero slice layers cost nothing");
    check(beside_slice_cost(2048, 2, 0, 0) == 0, "zero total layers cost nothing");

    // Shallow context: exact ceiling division matching the base formula.
    const int64_t base = beside_slice_cost(2048, 2, 52, 0);
    check(base == 79, "2048 rows across 2 of 52 layers at pos 0 cost 79 tokens");
    check(beside_slice_cost(2048, 2, 52, -100) == base, "negative pos falls back to base cost");
    check(beside_slice_cost(2048, 100, 52, 0) == 2048, "slice layers clamp to total layers");

    // Deep context: linear growth with prefix position, capped cleanly without overflow.
    const int64_t at_8k = beside_slice_cost(2048, 2, 52, 8192);
    const int64_t at_32k = beside_slice_cost(2048, 2, 52, 32768);
    const int64_t at_64k = beside_slice_cost(2048, 2, 52, kDepthCostScale);
    const int64_t at_128k = beside_slice_cost(2048, 2, 52, 2 * kDepthCostScale);
    const int64_t at_max = beside_slice_cost(2048, 2, 52, INT64_MAX);
    check(at_8k > base && at_32k > at_8k, "slice cost grows monotonically with prefix depth");
    check(at_64k == base * 2, "at kDepthCostScale the depth multiplier is exactly 2x");
    check(at_128k == base * 3, "at 2*kDepthCostScale the depth multiplier is exactly 3x");
    check(at_max == base * kMaxDepthMultiplier, "extreme positions saturate at kMaxDepthMultiplier without overflow");
}

void test_credit_refill_and_cap() {
    using basalt::model::beside_credit_cap;
    using basalt::model::beside_initial_credit;
    using basalt::model::beside_refill;

    check(beside_initial_credit(1984, true) == 0, "ready decoders run their first round before prefill starts");
    check(beside_initial_credit(1984, false) == 1984, "absent decoders leave the initial share available");

    // Fractional carry below need is preserved without rounding drift.
    check(beside_credit_cap(224, 79) == 303, "cap accommodates one share plus the pending slice need");
    check(beside_refill(66, 224, 79) == 290, "fractional remainder below slice cost carries into the next step");

    // Slices heavier than one round's share accumulate across multiple rounds without deadlocking.
    int64_t c = 0;
    const int64_t share = 192;
    const int64_t heavy_cost = 711;   // e.g. 512K-context STQ slice
    int rounds = 0;
    while (c < heavy_cost && rounds < 16) {
        c = beside_refill(c, share, heavy_cost);
        ++rounds;
    }
    check(rounds == 4 && c == 768 && c >= heavy_cost, "heavy slice accumulates across rounds until affordable");
    c -= heavy_cost;
    check(c == 57, "remainder after paying a heavy slice is preserved");

    // Idle or over-fed rounds cannot accumulate unbounded credit.
    int64_t banked = 0;
    for (int i = 0; i < 20; ++i) banked = beside_refill(banked, 2000, 0);
    check(banked == 2500, "repeated refills with no pending need stay capped at 1.25x share");
    check(beside_refill(INT64_MAX / 2, 2000, 0) == 2500, "oversized stale credit clamps down to cap on refill");
    check(beside_refill(100, 0, 79) == 100, "non-positive share leaves credit unchanged");
}

void test_wait_budget_and_round_trigger() {
    using basalt::model::beside_should_run_round;
    using basalt::model::beside_update_round_us;
    using basalt::model::beside_wait_budget_us;
    using basalt::model::kMaxWaitUs;
    using basalt::model::kMinWaitUs;

    check(beside_wait_budget_us(0) == kMaxWaitUs, "unmeasured baseline uses the bounded maximum wait");
    check(beside_wait_budget_us(5000) == kMinWaitUs, "very fast rounds clamp wait budget at kMinWaitUs");
    check(beside_wait_budget_us(24000) == 48000, "24 ms round gives a 48 ms wait budget");
    check(beside_wait_budget_us(60000) == kMaxWaitUs, "slow rounds clamp wait budget at kMaxWaitUs");
    check(beside_wait_budget_us(INT64_MAX) == kMaxWaitUs, "huge round times clamp without overflow");

    // Asymmetric baseline tracking: fast recovery down, slow damping against upward contention spikes.
    int64_t base = beside_update_round_us(0, 24000);
    check(base == 24000, "first round initializes baseline directly");
    const int64_t spiked = beside_update_round_us(base, 104000);
    check(spiked == 34000, "single +80 ms contention spike raises baseline by only 1/8");
    const int64_t recovered = beside_update_round_us(spiked, 24000);
    check(recovered == 29000, "faster uncontended round pulls baseline halfway back immediately");
    check(beside_update_round_us(recovered, 0) == recovered, "zero sample leaves baseline unchanged");

    // Round trigger conditions.
    check(beside_should_run_round(150, 2000, 395, 0, 48000), "unsatisfied slice need triggers next decode round immediately");
    check(!beside_should_run_round(576, 192, 395, 0, 48000),
          "stale need already covered by credit waits for worker wakeup instead of spinning rounds");
    check(beside_should_run_round(500, 2000, 0, 0, 48000), "credit at or below share/4 triggers overlap decode round");
    check(!beside_should_run_round(501, 2000, 0, 10000, 48000), "ample credit within wait budget lets prefill continue");
    check(beside_should_run_round(1800, 2000, 0, 48000, 48000), "elapsed wait budget triggers decode despite remaining credit");
}

void test_concurrent_pacing_and_yield_isolation() {
    using namespace basalt::model;
    reset_beside_state();

    // 1. beside_yield pauses the worker WITHOUT setting beside_need, so draft pauses cannot trigger runaway credit refills.
    beside_credit().store(500, std::memory_order_release);
    beside_yield().store(true, std::memory_order_release);
    std::atomic<bool> started{false}, took{false};
    std::thread yield_worker([&] {
        started.store(true, std::memory_order_release);
        beside_take(100);
        took.store(true, std::memory_order_release);
    });
    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    check(!took.load(std::memory_order_acquire), "worker blocks while beside_yield is asserted");
    check(beside_need().load(std::memory_order_acquire) == 0, "beside_yield does not signal credit starvation via beside_need");
    beside_yield().store(false, std::memory_order_release);
    yield_worker.join();
    check(took.load(std::memory_order_acquire) && beside_credit().load(std::memory_order_acquire) == 400,
          "worker spends exact slice cost once beside_yield clears");

    // 2. Heavy deep-context slices (cost > share) advance across multiple rounds with exact credit accounting.
    reset_beside_state();
    constexpr int kSlices = 6;
    const int64_t cost = beside_slice_cost(2048, 2, 52, 262144);   // 79 * 5 = 395
    const int64_t share = step_tokens(64, 256);                    // 192
    check(cost == 395 && share == 192, "deep-context slice exceeds one STQ step share");
    std::atomic<int> completed{0};
    std::atomic<bool> done{false};
    std::thread heavy_worker([&] {
        for (int i = 0; i < kSlices; ++i) {
            beside_take(cost);
            completed.fetch_add(1, std::memory_order_release);
        }
        done.store(true, std::memory_order_release);
    });
    int rounds = 0;
    while (!done.load(std::memory_order_acquire)) {
        if (beside_should_run_round(beside_credit().load(std::memory_order_acquire), share,
                                    beside_need().load(std::memory_order_acquire), 0, 0)) {
            ++rounds;
            beside_grant(share);
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        check(rounds < 100, "heavy deep-context slices make bounded progress without deadlock");
    }
    heavy_worker.join();
    check(completed.load() == kSlices && rounds >= (int) ((kSlices * cost + share - 1) / share),
          "heavy slices complete all work and pay their full depth-weighted cost across rounds");
    check(beside_need().load(std::memory_order_acquire) == 0, "beside_need clears after slices finish");

    // 3. Unpaced stop/drain immediately unblocks a waiting worker without corrupting credit for subsequent paced work.
    reset_beside_state();
    std::atomic<bool> drained{false};
    std::thread drain_worker([&] {
        beside_take(500);
        drained.store(true, std::memory_order_release);
    });
    while (beside_need().load(std::memory_order_acquire) != 500) std::this_thread::sleep_for(std::chrono::microseconds(50));
    beside_unpaced().store(true, std::memory_order_release);
    drain_worker.join();
    check(drained.load(std::memory_order_acquire), "beside_unpaced immediately wakes and drains a blocked worker");
    check(beside_credit().load(std::memory_order_acquire) == 0 && beside_need().load(std::memory_order_acquire) == 0,
          "unpaced drain leaves credit clean rather than polluting it with a huge sentinel");

    // 4. Legacy unpaced sentinel used by batch_check remains compatible.
    reset_beside_state();
    beside_credit().store(INT64_MAX / 2, std::memory_order_release);
    beside_take(1024);
    check(beside_credit().load(std::memory_order_acquire) == INT64_MAX / 2 - 1024,
          "high-credit unpaced batch_check path deducts normally without blocking");
    reset_beside_state();
}

// (Lapilli) What `--exp beside_pace` asks: that of 0.18, Basalt's rule, or Basalt's with another longest wait.
void test_rules() {
    using namespace basalt::model;
    check(beside_rule().load() == kTimedRule, "a process starts with Basalt's rule");
    check(beside_rule_of(1) == kTimedRule && beside_rule_of(0) == kStepRule && beside_rule_of(300) == 300000,
          "0 is the rule of 0.18, 1 Basalt's, more Basalt's with that longest wait");
    check(beside_slice_cost(4096, 2, 64, 8192) == 144, "under Basalt's 8,192 positions before a slice add an eighth to its cost");

    beside_rule().store(kStepRule);
    check(beside_slice_cost(4096, 2, 64, 8192) == 128, "under that of 0.18 a slice costs its rows' part of the layers at any depth");
    check(beside_initial_credit(2039, true) == 2039, "the chunk starts with a step of its own, before any round");
    const int64_t unbound = beside_wait_budget_us(55000);
    check(!beside_should_run_round(510, 2039, 0, INT64_MAX, unbound), "however long it takes, the rounds wait while more than a quarter of the step is left");
    check(beside_should_run_round(509, 2039, 0, 0, unbound) && beside_should_run_round(700, 2039, 711, 0, unbound),
          "a round runs at a quarter, or when the chunk waits for more than is left");
    bool added = step_tokens(64, kStepTokens) == kStepTokens - 64;
    for (int64_t left = 0; left <= 2039 / 4; ++left) added = added && beside_refill(left, 2039, 0) == left + 2039;
    check(added && beside_refill(700, 2039, 711) == 2739, "what a round then gives is never cut: the step less its rows, added, as in 0.18");

    beside_rule().store(beside_rule_of(300));
    check(beside_wait_budget_us(55000) == 300000 && beside_initial_credit(2039, true) == 0 && beside_slice_cost(4096, 2, 64, 8192) == 144,
          "with 300 the rule is Basalt's but for a wait of 300 ms at most");
    beside_rule().store(kTimedRule);
}

struct Shared {
    int64_t read_ms = 0;      // the prompt, from its first chunk to the end of its last
    int64_t longest_ms = 0;   // the longest the other replies went without a window
    int rounds = 0;
};

// (Lapilli) A prompt read beside rounds on a virtual clock. Each decision is taken by the functions that the server (read_beside) and the models'
// chunks call; the card does one thing at a time, a round before anything else, which is the least a chunk can get of it.
Shared read_beside_rounds(int64_t tokens, int64_t tokens_a_second, int layers, int64_t round_us, int round_rows) {
    using namespace basalt::model;
    constexpr int kChunk = 4096, kSlice = 2;   // those of src/dense
    const int64_t share = step_tokens(round_rows, kStepTokens);
    Shared r;
    int64_t now = 0, last_window = 0;
    for (int64_t at = 0; at < tokens; at += kChunk) {
        const int rows = (int) std::min<int64_t>(kChunk, tokens - at), slices = (layers + kSlice - 1) / kSlice;
        int64_t credit = beside_initial_credit(share, true), baseline = 0, last_round = now;
        int64_t card[2] = {0, 0};   // what is left of the slices the card was given: two at most
        for (int next = 0; next < slices || card[0] > 0;) {
            int64_t need = 0;
            while (next < slices && card[1] == 0) {
                const int held = std::min(kSlice, layers - next * kSlice);
                const int64_t cost = beside_slice_cost(rows, held, layers, at);
                if (credit < cost) { need = cost; break; }
                credit -= cost;
                card[card[0] > 0] = rows * 1000000LL * held / (tokens_a_second * layers);
                ++next;
            }
            if (beside_should_run_round(credit, share, need, now - last_round, beside_wait_budget_us(baseline))) {
                now += round_us;
                r.longest_ms = std::max(r.longest_ms, (now - last_window) / 1000);
                last_window = last_round = now;
                ++r.rounds;
                baseline = beside_update_round_us(baseline, round_us);
                credit = beside_refill(credit, share, need);
                continue;
            }
            const int64_t passed = std::min<int64_t>(1000, card[0]);
            now += passed;
            card[0] -= passed;
            if (card[0] == 0) card[0] = std::exchange(card[1], 0);
        }
    }
    r.read_ms = now / 1000;
    return r;
}

// (Lapilli) The two rules side by side, and one between them, on Qwen3.8-27B on a V100: 1,290 tokens a second alone, a window of 55 ms for three
// replies, a prompt of 12,228 tokens.
void test_rules_side_by_side() {
    using namespace basalt::model;
    constexpr int64_t kTokens = 12228, kTokensASecond = 1290, kRoundUs = 55000;
    const int64_t alone_ms = kTokens * 1000 / kTokensASecond;
    const auto under = [&](double asked) {
        beside_rule().store(beside_rule_of(asked));
        const Shared r = read_beside_rounds(kTokens, kTokensASecond, 64, kRoundUs, 9);
        beside_rule().store(kTimedRule);
        std::printf("beside_pace=%-3.0f  read %5lld ms (%+lld%% of %lld alone), longest wait of the others %4lld ms, %3d rounds\n", asked, (long long) r.read_ms,
                    (long long) (100 * (r.read_ms - alone_ms) / alone_ms), (long long) alone_ms, (long long) r.longest_ms, r.rounds);
        return r;
    };
    const Shared steps = under(0), timed = under(1), between = under(300);
    check(timed.longest_ms <= 160 && timed.read_ms >= alone_ms * 3 / 2, "Basalt's rule hardly stops the replies, and the prompt takes half as long again");
    check(steps.read_ms <= alone_ms * 21 / 20 && steps.longest_ms >= 1200, "that of 0.18 reads within 5% of a prompt alone, and stops them for more than a second");
    check(between.longest_ms <= 400 && between.read_ms > steps.read_ms && between.read_ms < timed.read_ms, "a wait of 300 ms at most lies between the two");
    check(timed.rounds > 10 * steps.rounds, "the card does the same reading either way: only the number of rounds beside it differs");
}

}  // namespace

int main() {
    test_step_tokens();
    test_slice_cost();
    test_credit_refill_and_cap();
    test_wait_budget_and_round_trigger();
    test_concurrent_pacing_and_yield_isolation();
    test_rules();
    test_rules_side_by_side();
    std::printf("beside_pace_test: %d checks passed\n", checks);
    return 0;
}
