// include/basalt/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in src/program/serve/state.hpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it;
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//   * (Lapilli) an agent's steps leave before the rest.  A step goes on from the live conversation, so nothing mounts
//     through its checkpoint, and the next one makes it older; the checkpoint of the user's own turn, which the next turn
//     mounts when the template drops a finished answer's thinking, would leave after five of them.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  `step` (may be null): which
/// items an agent's step took; the least recently used of them leaves first, but never the newest item.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, size_t root = 0, size_t anchor = SIZE_MAX,
                              const uint8_t* step = nullptr) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    const auto pinned = [&](size_t i) { return i == root || (cap >= 3 && i == anchor); };
    size_t v = n;
    if (step != nullptr) {
        size_t newest = n;
        for (size_t i = 0; i < n; ++i)
            if (!pinned(i) && (newest == n || stamps[i] > stamps[newest])) newest = i;
        for (size_t i = 0; i < n; ++i)
            if (step[i] != 0 && !pinned(i) && i != newest && (v == n || stamps[i] < stamps[v])) v = i;
        if (v != n) return v;
    }
    for (size_t i = 0; i < n; ++i)
        if (!pinned(i) && (v == n || stamps[i] < stamps[v])) v = i;
    if (v == n) return root < n ? root : 0;
    return v;
}

/// The checkpoints a batch slot keeps between its requests: its shortest (the system prompt, which other chats share)
/// and its latest turn ends.  At least kSlotCheckpoints, so a client's side request between two turns leaves the turn
/// before it, and up to `prompt_cache` when `--prompt-cache` is larger so a client that shortens older messages keeps
/// earlier turn ends to resume from.
constexpr size_t kSlotCheckpoints = 3;

inline size_t slot_checkpoints(int64_t prompt_cache) {
    return prompt_cache > (int64_t) kSlotCheckpoints ? (size_t) prompt_cache : kSlotCheckpoints;
}

/// The checkpoints inside long prompt parts (ConversationCheckpoint::kPeriodic) a chain keeps beside those, its deepest.
/// They take only what the pool's other checkpoints leave (pool_most does not count them) and are the first to go.
constexpr size_t kStrides = 4;

/// The most checkpoints the pool reserves for the chains together.  `slots` 0: the solo chain alone, `prompt_cache`.
/// One slot: the solo chain and slot 0's kSlotCheckpoints (slot 0 is the solo session: no request sets the solo chain
/// aside).  More slots: `prompt_cache` in the solo chain and in the chain of a request working in another slot, and
/// kSlotCheckpoints in every slot.  Individual slots may still retain up to slot_checkpoints(prompt_cache) when the
/// pool has spare capacity.
inline size_t pool_most(int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    if (slots <= 0) return (size_t) prompt_cache;
    if (slots == 1) return (size_t) prompt_cache + kSlotCheckpoints;
    return (size_t) (2 * (uint64_t) prompt_cache + kSlotCheckpoints * (uint64_t) slots);
}
/// The checkpoints every chain of a server holds together (the solo session's and every batch slot's) under a pool of
/// `pool_bytes`: as many as it fits past the one a save fills before the least recently used leaves, and no more than
/// the chains can hold (pool_most).  A checkpoint with no bytes takes nothing from the pool.  0: the pool fits fewer
/// than two.
inline size_t pool_checkpoints(uint64_t pool_bytes, uint64_t checkpoint_bytes, int64_t prompt_cache, int64_t slots) {
    if (prompt_cache <= 0) return 0;
    const uint64_t most = pool_most(prompt_cache, slots);
    if (checkpoint_bytes == 0) return (size_t) most;
    const uint64_t fit = pool_bytes / checkpoint_bytes;
    return fit < 2 ? 0 : (size_t) std::min(fit - 1, most);
}

/// One root per slot can fill the reserved pool, leaving no room for a later turn.
inline bool pool_only_fits_roots(size_t pool, int64_t slots) {
    return pool >= 2 && slots > 1 && pool <= (size_t) slots;
}

/// The checkpoint to drop once the chains hold more than the pool: `chains[c]` are chain c's stamps, its root first.
/// Evict the least recently used non-root before roots. If that would immediately discard the turn just
/// saved, prefer an older idle slot's lone root. {chains.size(), 0} when every chain is empty.
inline std::pair<size_t, size_t> pool_victim(const std::vector<std::vector<uint64_t>>& chains,
                                           const std::vector<size_t>& roots = {},
                                           const std::vector<bool>& idle = {}, uint64_t saved_turn = 0) {
    size_t vc = chains.size(), vi = 0;
    bool v_root = true;
    for (size_t c = 0; c < chains.size(); ++c)
        for (size_t i = 0; i < chains[c].size(); ++i) {
            const bool root = i == (c < roots.size() ? roots[c] : 0);
            if (vc == chains.size() || (v_root && !root) || (v_root == root && chains[c][i] < chains[vc][vi])) {
                vc = c;
                vi = i;
                v_root = root;
            }
        }
    if (saved_turn && !v_root && chains[vc][vi] == saved_turn) {
        for (size_t c = 0; c < chains.size() && c < idle.size(); ++c)
            if (idle[c] && chains[c].size() == 1 && chains[c][0] < chains[vc][vi]) {
                vc = c;
                vi = 0;
            }
    }
    return {vc, vi};
}

/// (Lapilli) The one place in RAM of a server of one slot with no conversation cache: which conversation it is for.
///
/// A request on another prefix takes the slot, and the conversation it displaces is read again at its next turn unless it was
/// copied to RAM first.  The request that displaces it pays for the copy, which is worth it only if the conversation comes
/// back.  A title, tags or suggestions asked beside a chat never do, nor do prompts that have nothing to do with one another:
/// copied like the rest, two of them between two turns would push the chat out, and each would slow the next for nothing.
/// What tells them apart:
///
///   KNOWN   a request went on with it, or came back to it: it will again;
///   ASKED   its request came after a pause, a person's: a chat's first turn, most likely;
///   ALONE   its request followed the one before at once, a program's: nobody knows.
///
///   * a known or an asked one goes to RAM, over one that is alone there, or no longer than it (up to kWorth times longer when
///     a person opened it: an agent's helper does not push the agent out), or over any that a displaced conversation has
///     overtaken (come back before it: that one is in use now, the other was left);
///   * one that is alone goes there when the place is free or holds a shorter one of its kind, and not when the conversation
///     in RAM is the one that comes back: it ran beside it;
///   * an asked or alone one is a bet: after kBets of them dropped unused, no more until a conversation comes back;
///   * under kShort tokens, reading again is as quick as the copies out and back.
///
/// Every conversation displaced leaves a mark, the length of its last turn and a hash of its tokens: one that was not kept is
/// read again once when it comes back, and is known from then on.  Pure, so conv_cache_test.cpp walks the scenarios.
class OnePlace {
public:
    static constexpr size_t kShort = 512, kWorth = 4, kMarks = 8;
    static constexpr int kBets = 3;
    static constexpr double kPauseMs = 2000;   ///< a request this long after the one before is a person's

    struct Live {
        const int32_t* ids;
        size_t n, turn;   ///< its tokens (0: nothing live), and where its last turn ends
        uint64_t adapter = 0; ///< (Lapilli) what it was read with (SavedConversation::adapter; 0: the model alone)
    };

    /// A request goes on with the live conversation, from one of its turns: nothing is displaced.
    void goes_on() { live_ = Known; }

    /// A request (`prompt`, `n` tokens; `asked`: it came after a pause) takes the slot from the live conversation.  `place`:
    /// the tokens of the conversation in RAM, or of the one lent for its start (0: none).  `returns`: the request takes the
    /// one in RAM back, and leaves the place free.  (Lapilli) `adapter`: what the request reads with; the same tokens under
    /// another adapter are another conversation.  True: the live conversation is to go to RAM, in place of the one there.
    bool displaces(const int32_t* prompt, size_t n, bool asked, const Live& live, size_t place, bool returns, uint64_t adapter = 0) {
        const uint64_t now = ++clock_, back = came_back(prompt, n, adapter);
        if (returns || back != 0) bets_ = kBets;
        if (returns) place = 0;
        if (place != 0 && back > kept_at_) overtaken_ = true;
        bool keep = live.n >= kShort && (live_ == Known || bets_ > 0);
        if (place == 0) keep = keep && (live_ != Alone || !returns);
        else if (live_ != Alone) keep = keep && (there_ == Alone || overtaken_ || live.n * (person_ ? kWorth : 1) >= place);
        else keep = keep && there_ == Alone && live.n > place;
        if (keep) {
            if (place != 0 && there_ != Known && bets_ > 0) --bets_;   // the one there leaves unused
            there_ = live_;
            overtaken_ = false;
            kept_at_ = now;
        }
        if (live.n > 0) {
            if (marks_.size() == kMarks) marks_.erase(marks_.begin());
            marks_.push_back({live.turn, hash(live.ids, live.turn, live.adapter), now});
        }
        live_ = returns || back != 0 ? Known : asked ? Asked : Alone;
        person_ = asked;
        return keep;
    }

private:
    struct Mark {
        size_t tokens;
        uint64_t hash, at;
    };
    static uint64_t hash(const int32_t* ids, size_t n, uint64_t adapter) {
        uint64_t h = 1469598103934665603ull ^ adapter;   // the model alone: the hash of before
        for (size_t i = 0; i < n; ++i) h = (h ^ (uint32_t) ids[i]) * 1099511628211ull;
        return h;
    }
    /// When the conversation this prompt goes on with was displaced (0: none of the marks is its start); its marks go.
    uint64_t came_back(const int32_t* prompt, size_t n, uint64_t adapter) {
        uint64_t at = 0;
        for (size_t i = marks_.size(); i-- > 0;)
            if (marks_[i].tokens > 0 && marks_[i].tokens < n && marks_[i].hash == hash(prompt, marks_[i].tokens, adapter)) {
                at = std::max(at, marks_[i].at);
                marks_.erase(marks_.begin() + (std::ptrdiff_t) i);
            }
        return at;
    }
    enum Who { Alone, Asked, Known };
    Who live_ = Alone, there_ = Alone;   // the live conversation, the one in RAM
    bool person_ = false, overtaken_ = false;
    int bets_ = kBets;
    uint64_t clock_ = 0, kept_at_ = 0;
    std::vector<Mark> marks_;   // oldest first
};

}  // namespace basalt::program::conv_cache
