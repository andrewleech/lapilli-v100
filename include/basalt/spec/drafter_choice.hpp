// include/basalt/spec/drafter_choice.hpp - (Lapilli, V100) which of a model's two drafters makes the next window's drafts.
//
// A pack may carry two drafters that are good at different texts: a block drafter (a whole block of drafts in one pass,
// long runs kept in code and data) and the model's own next-token layer (a chain of drafts, kept more often in prose and in
// languages the block drafter saw little of).  Which one pays follows how predictable the text at hand is: where windows
// commit a token or two whatever drafts them, the chain is worth more; where they commit many, the block is.
//
// So the choice follows the tokens the windows commit, smoothed over the last windows: below kLow the chain drafts, above
// kHigh the block drafts again; a reply begins with the block, so code and data never wait for it.  No trials and no
// clocks: the same windows give the same choices.  Set on the Qwen3.8-27B's windows (two full recordings of the shared
// bench, each with one drafter: eight prompts, the same texts): simulated on them, the choice writes 99.7 % of what the
// better drafter of each prompt writes, 99.0 % at worst, and leaves code, data and thinking to the block.  Beginning a reply
// with the last one's drafter cost code 2.8 % after a reply in Chinese.  The tokens the windows
// were expected to commit served worse (91 % at worst: the block drafter is surer of French than it should be), and so did
// trials of the other drafter by tokens a ms (95 %).
//
// Which drafter drafts never changes the output: the model verifies every draft.
#pragma once

namespace basalt::spec {

class DrafterChoice {
public:
    static constexpr int kBlock = 0, kChain = 1;   // the drafters (ModelSession::use_drafter)
    /// The drafter of the next window's drafts.
    int pick() const { return cur_; }
    /// A window whose drafts came from `drafter`: the tokens it committed.
    void observe(int drafter, double tokens);
    /// A new reply: it begins with the block drafter and is judged on its own windows.
    void begin() {
        cur_ = kBlock;
        seen_ = 0;
    }

private:
    int cur_ = kBlock;
    int seen_ = 0;          // windows of cur_ since it took over (or the reply began)
    double level_ = 0.0;    // the tokens they committed, smoothed
};

}  // namespace basalt::spec
