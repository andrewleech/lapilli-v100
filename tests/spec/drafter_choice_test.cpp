// tests/spec/drafter_choice_test.cpp - the choice between two drafters on made-up texts: windows whose tokens vary around the
// drafter's mean for the text at hand.  The chain takes over on prose and keeps it, the block keeps code, a reply
// that turns from one to the other is followed, one long run in prose does not call the block back, and a reply begins with
// the block.  Exit 1 on a failure.
#include "basalt/spec/drafter_choice.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

using basalt::spec::DrafterChoice;

namespace {

// `n` windows of a text whose windows commit `block` or `chain` tokens on average: the windows the chain drafted
int run(DrafterChoice& c, double block, double chain, int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    int by_chain = 0;
    for (int w = 0; w < n; ++w) {
        const int d = c.pick();
        by_chain += d == DrafterChoice::kChain;
        const double m = d == DrafterChoice::kBlock ? block : chain;
        c.observe(d, std::max(1.0, std::floor(m + 0.5 + 0.8 * (m - 1.0) * g(rng))));
    }
    return by_chain;
}

}  // namespace

int main() {
    int bad = 0;
    const auto check = [&](const char* what, bool ok, double v) {
        std::printf("%-60s %s (%.2f)\n", what, ok ? "ok" : "FAIL", v);
        bad += !ok;
    };
    double prose = 0, code = 0, turn = 0, back = 0;
    const int seeds = 40;
    for (int s = 0; s < seeds; ++s) {
        DrafterChoice a, b, c;
        a.begin();
        prose += run(a, 1.8, 2.3, 200, (unsigned) s) / 200.0 / seeds;
        b.begin();
        code += run(b, 4.6, 4.0, 200, (unsigned) s) / 200.0 / seeds;
        c.begin();
        run(c, 1.8, 2.3, 100, (unsigned) s);
        turn += run(c, 4.6, 4.0, 100, (unsigned) s + 1) / 100.0 / seeds;    // prose, then code in the same reply
        back += run(c, 1.8, 2.3, 100, (unsigned) s + 2) / 100.0 / seeds;    // and prose again
    }
    check("prose: the chain's windows", prose > 0.9, prose);
    check("code: the chain's windows", code < 0.05, code);
    check("a reply that turns to code: the chain's windows there", turn < 0.35, turn);
    check("and back to prose", back > 0.7, back);
    {   // one long run in prose
        DrafterChoice c;
        c.begin();
        for (int w = 0; w < 20; ++w) c.observe(c.pick(), 2.0);
        const int before = c.pick();
        c.observe(c.pick(), 16.0);
        check("one long run does not call the block back", before == DrafterChoice::kChain && c.pick() == DrafterChoice::kChain, c.pick());
        c.begin();
        check("a new reply begins with the block", c.pick() == DrafterChoice::kBlock, c.pick());
    }
    {   // a window drafted before the change is not the new drafter's
        DrafterChoice c;
        for (int w = 0; w < 6; ++w) c.observe(DrafterChoice::kBlock, 1.5);
        c.observe(DrafterChoice::kBlock, 16.0);
        check("a window of the drafter before the change is not read", c.pick() == DrafterChoice::kChain, c.pick());
    }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
