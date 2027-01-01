// src/dense/session_draft.cpp - a dense session's drafts: the block drafter's and the MTP chain's, one session's and a
// batch's.
#include "session_internal.hpp"

namespace basalt::dense {

// The drafter's chain after `anchor` (the token at `pos`): step 0 pairs main's last normed row (cell pos - 1) with
// the anchor, each later step its own output with the draft before it; all on the stream, read by draft_end.
Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    n_draft_ = 0;
    drawn_block_.n = 0;
    steps_made_ = -1;
    has_tree_ = false;   // (Lapilli) a round of the MTP chain after one of the UBTree drafter's has no tree in hand
    // drafts need cells past the next window's: a pool too short for them leaves this window undrafted ((Lapilli) a lone
    // session's MTP chain offers up to a whole window whatever was asked: its cells too)
    const bool steps = !(block_ && use_block_) && drafter_ && steps_on() && !m_.split;
    const int most = steps ? max_window() - 1 : n;
    if (Result b = kv_back(std::min<int64_t>(pos + most + 1, m_.o.max_context)); !b.ok())
        return b.status == Status::Refused ? Result{} : b;
    // the GDN commit runs beside the drafter (which reads none of its rows); the stream waits for it after the drafter's
    // work (the MTP chain's first steps), so whatever comes next sees the committed state
    struct Join {
        Session& s;
        ~Join() { s.join_commit(); }
    } join{*this};
    if (block_ && use_block_) {
        if (Result s = settle(pos, true); !s.ok()) return s;
        if (max_window() < 2) return {};
        std::string err;
        // a block's drafts cost about one pass at any count, so it offers all of them whatever was asked (a wide
        // block the whole window) and the policy picks the window from their chances
        n = wide_ ? max_window() - 1 : std::clamp(n, 1, max_window() - 1);
        int width = block_width(n);
        const int64_t room = m_.o.max_context - pos;
        if (room < m_.w.dflash.block) return {};   // near the context's end: fall back to plain decode
        if (width > room) width = (int) room;
        if (!block_draft(m_, st_, anchor, pos, width, err)) return fail(err);
        n_draft_ = std::min(width - 1, max_window() - 1);
        drawn_block_.pos = pos;
        drawn_block_.anchor = anchor;
        return {};
    }
    if (!drafter_) return {Status::NotImplemented, m_.o.arch + ": no drafter is loaded"};
    if (Result s = settle(pos, true); !s.ok()) return s;
    // (Lapilli) one session's chain on one card goes a step at a time, read by draft_end, which makes the steps after the first
    // two while a window can hold them, up to a whole window whatever was asked
    if (steps) {
        Result r = steps_begin(anchor, pos);
        if (!r.ok()) cells_valid_ = 0;
        return r;
    }
    if (Result r = draft_chain(anchor, pos, n, st_.stream); !r.ok()) {
        cells_valid_ = 0;
        return r;
    }
    // sessions drafting one at a time share the model's window scratch on their own streams: finish before the next begins
    if (cudaStreamSynchronize(st_.stream) != cudaSuccess) {
        cells_valid_ = 0;
        return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    }
    return {};
}

// (Lapilli, rule C) BASALT_UBTREE_BRANCHES=1 (read once; default 0): the UBTree drafter's branching trees verified as
// upstream verifies them, with ancestor-masked attention and recurrence: other sums than the causal window, so a greedy
// answer can differ from the answer without the drafter (docs/precision/qwen38-27b.md). By default each proposal keeps
// its longest path, verified as an ordinary causal window: the drafter never changes the answer.
bool Session::ubtree_branches() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_UBTREE_BRANCHES");
        return e != nullptr && e[0] == '1' && e[1] == 0;
    }();
    return on;
}

// (Lapilli) BASALT_MTP_STEPS=0 (read once): a lone session's MTP chain in one go, as many drafts as asked.
bool Session::steps_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MTP_STEPS");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

// Step steps_made_ of the chain after the token at steps_pos_, queued on the session's stream, and the event of its end.
Result Session::step_launch() {
    const int k = steps_made_;
    const float* hid = k == 0 ? st_.tail : st_.chain + (size_t) ((k - 1) & 1) * g_.n_embd;
    const int32_t* tok = k == 0 ? st_.win_tok : reinterpret_cast<const int32_t*>(st_.lp + (size_t) (k - 1) * kernels::kLogprobStride + 2);
    std::string err;
    if (!mtp_step(m_, st_, k, hid, tok, steps_pos_ - 1 + k, st_.chain + (size_t) (k & 1) * g_.n_embd,
                  st_.lp + (size_t) k * kernels::kLogprobStride, d_lp_ + 4 * k, err, k == 0 ? st_.tail_pos3 : nullptr, st_.stream))
        return fail(err);
    if (cudaEventRecord(step_ev_[k], st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
    st_.tail_cell = -1;   // cell pos - 1 holds the right pair now
    ++steps_made_;
    return {};
}

// The chain after `anchor` (the token at `pos`) begins: its first two steps.
Result Session::steps_begin(int32_t anchor, int64_t pos) {
    if (max_window() < 2 || pos < 1 || m_.o.max_context - pos <= 1) return {};
    if (st_.tail_cell != pos - 1) return fail(m_.o.arch + ": the drafter has no row before position " + std::to_string((long long) pos));
    steps_made_ = 0;
    steps_pos_ = pos;
    steps_cap_ = (int) std::min<int64_t>(max_window() - 1, m_.o.max_context - pos - 1);
    cudaMemcpyAsync(st_.win_tok, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, st_.stream);
    for (int k = 0; k < std::min(2, steps_cap_); ++k)
        if (Result r = step_launch(); !r.ok()) return r;
    return {};
}

// The chain's drafts as their steps end.  It goes on while the drafts so far are likely enough kept together: a draft more is
// worth its joint chance of a token and costs a step and a verified row (DraftNeed's rate and row, the step's own time;
// not known: kStepStop), and a window can hold the last one (`need`).  A step is launched ahead, while the one before it
// runs, only where its draft is nearly sure to be wanted: a step made for nothing holds the next window back a step, a step
// launched late leaves the card idle a fifth of one.  On the A3B's recorded chances (seven drafts a window, a step 0.25 ms, a
// verified row about 1 ms) a stop at 0.3 to 0.5 and a lead at 0.8 wrote 4 % more conversation, 3 % more prose and 1 % more
// JSON than a chain as long as the window before; the 27B's windows cost three times as much, and its stop is lower.
Result Session::steps_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    n = 0;
    if (steps_made_ < 0) return {};
    const int cap = std::min(steps_cap_, max_n);
    const float stop = need.rate > 0.0 && need.row_ms > 0.0 && step_ms_ > 0.0
                           ? (float) std::clamp(need.rate * (need.row_ms + step_ms_), 0.05, 0.6)
                           : kStepStop;
    float joint = 1.0f;
    // the first two steps run back to back: the second one's time, when the first was still running as the host came
    bool timed = cudaEventQuery(step_ev_[0]) == cudaErrorNotReady;
    std::chrono::steady_clock::time_point first;
    for (int k = 0; k < steps_made_ && k < cap; ++k) {
        if (cudaEventSynchronize(step_ev_[k]) != cudaSuccess) return fail(m_.o.arch + ": the drafter failed");
        if (k == 0) {
            first = std::chrono::steady_clock::now();
            timed = timed && steps_made_ > 1 && cudaEventQuery(step_ev_[1]) == cudaErrorNotReady;
        } else if (k == 1 && timed) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - first).count();
            step_ms_ = step_ms_ > 0.0 ? 0.9 * step_ms_ + 0.1 * std::min(ms, 4.0 * step_ms_) : ms;
        }
        const float* r = h_lp_ + 4 * k;
        std::memcpy(ids + k, r + 2, sizeof(int32_t));
        conf[k] = std::exp(r[3]);
        n = k + 1;
        joint *= conf[k];
        if (joint < stop || (need && !need(conf, k, cap))) break;
        while (steps_made_ < cap && (steps_made_ == k + 1 || (steps_made_ == k + 2 && joint * conf[k] >= kStepLead)))
            if (Result s = step_launch(); !s.ok()) return s;
    }
    return {};
}

// The MTP chain of n drafts after `anchor` (the token at `pos`), queued on `s`.
Result Session::draft_chain(int32_t anchor, int64_t pos, int n, cudaStream_t s) {
    steps_made_ = -1;
    if (max_window() < 2 || pos < 1 || m_.o.max_context - pos <= 1) return {};
    if (st_.tail_cell != pos - 1) return fail(m_.o.arch + ": the drafter has no row before position " + std::to_string((long long) pos));
    n = (int) std::min<int64_t>(std::clamp(n, 1, max_window() - 1), m_.o.max_context - pos - 1);
    std::string err;
    cudaMemcpyAsync(st_.win_tok, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    const float* hid = st_.tail;
    const int32_t* tok = st_.win_tok;
    for (int k = 0; k < n; ++k) {
        float* out = st_.chain + (size_t) (k & 1) * g_.n_embd;
        float* lp = st_.lp + (size_t) k * kernels::kLogprobStride;
        if (!mtp_step(m_, st_, k, hid, tok, pos - 1 + k, out, lp, d_lp_ + 4 * k, err, k == 0 ? st_.tail_pos3 : nullptr, s)) return fail(err);
        hid = out;
        tok = reinterpret_cast<const int32_t*>(lp + 2);
    }
    st_.tail_cell = -1;   // cell pos - 1 holds the right pair now
    n_draft_ = n;
    return {};
}

// Several sessions' MTP chains back to back on the first one's stream (they share the model's window scratch): each other
// session's stream hands over what its chain reads, and waits for the chains before its draft_end reads its own.
Result Session::draft_batch_mtp(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    if (count <= 1 || m_.split) return ModelSession::draft_batch(peers, anchors, pos, n, count);
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
    }
    struct Cells {
        const std::vector<Session*>& ss;
        bool complete = false;
        ~Cells() {
            if (!complete)
                for (Session* s : ss) s->cells_valid_ = 0;
        }
    } cells{ss};
    for (int i = 0; i < count; ++i)
        if (!ss[(size_t) i]->done_ && cudaEventCreateWithFlags(&ss[(size_t) i]->done_, cudaEventDisableTiming) != cudaSuccess)
            return fail(m_.o.arch + ": no event");
    // each session's settle (its commit), its drafter history collected; then every history as one batch on the first
    // session's stream, after every session's settle
    const cudaStream_t s0 = ss[0]->st_.stream;
    std::vector<MtpHist> hist((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i]->hist_out_ = &hist[(size_t) i];
        const Result r = ss[(size_t) i]->settle(pos[i]);
        ss[(size_t) i]->hist_out_ = nullptr;
        if (!r.ok()) return r;
        cudaEventRecord(ss[(size_t) i]->done_, ss[(size_t) i]->st_.stream);
        cudaStreamWaitEvent(s0, ss[(size_t) i]->done_, 0);
    }
    {
        std::vector<MtpHist> act;
        for (const MtpHist& h : hist)
            if (h.st) act.push_back(h);
        std::string err;
        for (size_t a = 0; a < act.size();) {   // passes of at most Model::rows rows and kWindowSegsMax segments
            size_t b = a;
            int rows = 0;
            while (b < act.size() && (int) (b - a) < kernels::kWindowSegsMax && rows + act[b].n + 1 <= m_.rows)
                rows += act[b++].n + 1;
            if (b == a) ++b;
            if (!mtp_history_batch(m_, act.data() + a, (int) (b - a), s0, err)) return fail(err);
            a = b;
        }
        for (const MtpHist& h : act)   // the last kept row waits for the token after it
            cudaMemcpyAsync(h.st->tail, h.st->hid + (size_t) (h.n - 1) * g_.n_embd, (size_t) g_.n_embd * sizeof(float),
                            cudaMemcpyDeviceToDevice, s0);
    }
    // the chains step by step, every chain that goes on as one row of a batched drafter step (mtp_batch)
    std::vector<int> want((size_t) count, 0);
    int most = 0;
    for (int i = 0; i < count; ++i) {
        Session& se = *ss[(size_t) i];
        se.n_draft_ = 0;
        se.steps_made_ = -1;   // (Lapilli) the slot's last chain alone is done with: draft_end reads this batch's drafts
        if (se.max_window() < 2 || pos[i] < 1 || m_.o.max_context - pos[i] <= 1) continue;
        if (se.st_.tail_cell != pos[i] - 1) return fail(m_.o.arch + ": the drafter has no row before position " + std::to_string((long long) pos[i]));
        want[(size_t) i] = (int) std::min<int64_t>(std::clamp(n[i], 1, se.max_window() - 1), m_.o.max_context - pos[i] - 1);
        if (Result b = se.kv_back(pos[i] + want[(size_t) i] + 1); !b.ok()) {   // a pool too short for drafts: none
            if (b.status != Status::Refused) return b;
            want[(size_t) i] = 0;
            continue;
        }
        cudaMemcpyAsync(se.st_.win_tok, &anchors[i], sizeof(int32_t), cudaMemcpyHostToDevice, s0);
        most = std::max(most, want[(size_t) i]);
    }
    std::vector<MtpRow> rows;
    std::string err;
    for (int k = 0; k < most; ++k) {
        rows.clear();
        for (int i = 0; i < count; ++i) {
            if (k >= want[(size_t) i]) continue;
            SessionState& st = ss[(size_t) i]->st_;
            const int H = g_.n_embd;
            MtpRow r;
            r.st = &st;
            r.hid = k == 0 ? st.tail : st.chain + (size_t) ((k - 1) & 1) * H;
            r.tok = k == 0 ? st.win_tok : reinterpret_cast<const int32_t*>(st.lp + (size_t) (k - 1) * kernels::kLogprobStride + 2);
            r.c0 = pos[i] - 1 + k;
            r.pos3 = k == 0 ? st.tail_pos3 : nullptr;
            r.out = st.chain + (size_t) (k & 1) * H;
            r.lp = st.lp + (size_t) k * kernels::kLogprobStride;
            rows.push_back(r);
        }
        for (size_t a = 0; a < rows.size(); a += (size_t) kernels::kWindowSegsMax) {
            const int chunk = (int) std::min<size_t>((size_t) kernels::kWindowSegsMax, rows.size() - a);
            if (!mtp_batch(m_, rows.data() + a, chunk, s0, err)) return fail(err);
        }
    }
    for (int i = 0; i < count; ++i)
        if (want[(size_t) i] > 0) {
            ss[(size_t) i]->st_.tail_cell = -1;   // cell pos - 1 holds the right pair now
            ss[(size_t) i]->n_draft_ = want[(size_t) i];
        }
    cudaEventRecord(ss[0]->done_, s0);
    for (int i = 1; i < count; ++i) cudaStreamWaitEvent(ss[(size_t) i]->st_.stream, ss[0]->done_, 0);
    cells.complete = true;
    return {};
}

// The block drafter for several sessions in passes of as many blocks as a batch window holds: each session is settled
// on its own stream (m_.ws_done orders shared scratch uses on the GPU), the passes run on the first active session's
// stream, and the others' streams wait for them before their draft_end reads.
Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                   int count) {
    if (count <= 0) return {};
    if (count == 1) {
        peers[0]->use_drafter(0);   // a slot's window alone: the block drafter, as with others
        return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
    }
    if (drafter_ && !block_) return draft_batch_mtp(peers, anchors, pos, n, count);
    if (!block_ || 2 * m_.w.dflash.block > m_.rows) return ModelSession::draft_batch(peers, anchors, pos, n, count);
    std::vector<Session*> ss((size_t) count);
    for (int i = 0; i < count; ++i) {
        ss[(size_t) i] = dynamic_cast<Session*>(peers[i]);
        if (!ss[(size_t) i] || &ss[(size_t) i]->m_ != &m_) return fail(m_.o.arch + ": a draft batch of sessions of another model");
        ss[(size_t) i]->n_draft_ = 0;
        ss[(size_t) i]->drawn_block_.n = 0;
        ss[(size_t) i]->use_block_ = true;   // several sessions draft by blocks, in passes they share
    }
    struct JoinAll {   // every settled session's commit joins before leaving, even on error
        const std::vector<Session*>& ss;
        ~JoinAll() {
            for (Session* s : ss) s->join_commit();
        }
    } join_all{ss};
    for (int i = 0; i < count; ++i)
        if (Result r = ss[(size_t) i]->settle(pos[i], true); !r.ok()) return r;   // its commit beside the rest
    if (max_window() < 2) return {};
    // a slot's next window shares the batch's rows: no more drafts than its share takes
    const int share = std::max(1, std::min(max_window(), m_.rows / count) - 1);
    std::vector<Session*> act_ss;
    std::vector<SessionState*> act_sts;
    std::vector<int32_t> act_anchors;
    std::vector<int64_t> act_pos;
    std::vector<int> act_width;
    act_ss.reserve((size_t) count);
    act_sts.reserve((size_t) count);
    act_anchors.reserve((size_t) count);
    act_pos.reserve((size_t) count);
    act_width.reserve((size_t) count);
    for (int i = 0; i < count; ++i) {
        const int64_t room = m_.o.max_context - pos[i];
        if (room < m_.w.dflash.block) continue;   // near the context's end: this slot skips drafting
        const int ni = std::clamp(n[i], 1, share);
        int w = ss[(size_t) i]->block_width(ni);
        if (w > room) w = (int) room;
        act_ss.push_back(ss[(size_t) i]);
        act_sts.push_back(&ss[(size_t) i]->st_);
        act_anchors.push_back(anchors[i]);
        act_pos.push_back(pos[i]);
        act_width.push_back(w);
    }
    if (act_ss.empty()) return {};
    if (!done_ && cudaEventCreateWithFlags(&done_, cudaEventDisableTiming) != cudaSuccess) return fail(m_.o.arch + ": no event");
    std::string err;
    const int n_act = (int) act_ss.size();
    const cudaStream_t s0 = act_sts[0]->stream;
    for (int i = 0; i < n_act;) {
        int k = 1, rows = act_width[(size_t) i];
        while (i + k < n_act && rows + act_width[(size_t) (i + k)] <= batch_rows()) rows += act_width[(size_t) (i + k++)];
        if (!block_draft_batch(m_, act_sts.data() + i, act_anchors.data() + i, act_pos.data() + i, act_width.data() + i, k, err, s0)) {
            (void) cudaStreamSynchronize(s0);
            (void) cudaGetLastError();
            return fail(err);
        }
        i += k;
    }
    cudaEventRecord(done_, s0);
    for (int i = 1; i < n_act; ++i) cudaStreamWaitEvent(act_sts[(size_t) i]->stream, done_, 0);
    for (int i = 0; i < count; ++i)
        if (!ss[(size_t) i]->join_commit()) return fail(m_.o.arch + ": a layer split runs on at most 8 cards");
    for (int i = 0; i < n_act; ++i) {
        act_ss[(size_t) i]->n_draft_ = std::min(share, act_width[(size_t) i] - 1);   // all the block's, as solo
        act_ss[(size_t) i]->drawn_block_.pos = act_pos[(size_t) i];
        act_ss[(size_t) i]->drawn_block_.anchor = act_anchors[(size_t) i];
    }
    return {};
}

Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    if (block_ && use_block_) {
        if (m_.w.dflash.sel_u_scale != nullptr && st_.dtree != nullptr && st_.dgreedy) {
            if (n_draft_ <= 0) {
                n = 0;
                has_tree_ = false;
                return {};
            }
            if (cudaMemcpyAsync(&h_dtree_, st_.dtree, sizeof(kernels::DraftTree), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
                cudaStreamSynchronize(st_.stream) != cudaSuccess)
                return fail(m_.o.arch + ": the UBTree drafter failed");
            if (h_dtree_.n_nodes < 2 || h_dtree_.n_nodes > kWindow)
                return fail(m_.o.arch + ": invalid UBTree node count");
            if (h_dtree_.parent[0] != -1 || h_dtree_.depth[0] != 0)
                return fail(m_.o.arch + ": invalid UBTree root");
            int leaf = 0;
            for (int t = 0; t < h_dtree_.n_nodes; ++t) {
                const int pnode = h_dtree_.parent[t];
                if (t > 0 && (pnode < 0 || pnode >= t || h_dtree_.depth[t] != h_dtree_.depth[pnode] + 1))
                    return fail(m_.o.arch + ": invalid UBTree ancestry");
                if (h_dtree_.depth[t] > h_dtree_.depth[leaf]) leaf = t;
            }
            const int length = std::clamp(h_dtree_.depth[leaf] + 1, 1, kWindow);
            // Sparse alternatives do not pay for a tree pass when almost the whole proposal is one causal path.
            // (Lapilli, rule C) without BASALT_UBTREE_BRANCHES=1 every proposal keeps that path (ubtree_branches)
            if (length < h_dtree_.n_nodes && (!ubtree_branches() || length * 8 >= h_dtree_.n_nodes * 7)) {
                int32_t path[kWindow];
                float edge[kWindow];
                for (int t = length - 1, u = leaf; t >= 0; --t, u = h_dtree_.parent[u]) {
                    path[t] = h_dtree_.tokens[u];
                    edge[t] = h_dtree_.edge_p[u];
                }
                h_dtree_.n_nodes = length;
                for (int t = 0; t < length; ++t) {
                    h_dtree_.tokens[t] = path[t];
                    h_dtree_.parent[t] = t - 1;
                    h_dtree_.depth[t] = t;
                    h_dtree_.mask[t] = t == 31 ? ~0u : (1u << (t + 1)) - 1;   // (Lapilli) the chain's, with its edges
                    h_dtree_.edge_p[t] = edge[t];
                }
                // (Lapilli) the device's tree becomes the same chain: the sampler's draw offsets (depth, sampling_.row_offsets)
                // and tree_verify_sample read it there, and they must read the rows the window verifies
                if (cudaMemcpyAsync(st_.dtree, &h_dtree_, sizeof(kernels::DraftTree), cudaMemcpyHostToDevice, st_.stream) != cudaSuccess ||
                    cudaStreamSynchronize(st_.stream) != cudaSuccess)
                    return fail(m_.o.arch + ": the UBTree drafter's path failed");
            }
            n = std::min(h_dtree_.n_nodes - 1, max_n);
            for (int i = 0; i < n; ++i) {
                ids[i] = h_dtree_.tokens[i + 1];
                conf[i] = 2.0f;
            }
            has_tree_ = (n > 0);
            return {};
        }
        has_tree_ = false;
        n = std::min(n_draft_, max_n);
        if (n <= 0) {
            n = 0;
            return {};
        }
        if (cudaMemcpyAsync(ids, st_.dids, (size_t) n * sizeof(int32_t), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
            cudaMemcpyAsync(conf, st_.dconf, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost, st_.stream) != cudaSuccess ||
            cudaStreamSynchronize(st_.stream) != cudaSuccess)
            return fail(m_.o.arch + ": the block drafter failed");
        if (st_.dtemp > 0.0f) {
            std::copy(ids, ids + n, drawn_block_.ids);
            drawn_block_.n = n;
        }
        return {};
    }
    if (!drafter_) return {Status::NotImplemented, m_.o.arch + ": no drafter is loaded"};
    if (steps_made_ >= 0) return steps_end(ids, conf, max_n, n, need);
    float h[kWindow * kernels::kLogprobStride];
    n = std::min(n_draft_, max_n);
    if (n <= 0) {
        n = 0;
        return {};
    }
    if (cudaMemcpyAsync(h, st_.lp, (size_t) n_draft_ * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                        st_.stream) != cudaSuccess || cudaStreamSynchronize(st_.stream) != cudaSuccess) {
        cells_valid_ = 0;
        return fail(m_.o.arch + ": the drafter failed");
    }
    for (int k = 0; k < n; ++k) {
        const float* r = h + (size_t) k * kernels::kLogprobStride;
        int32_t id;
        std::memcpy(&id, r + 2, sizeof id);
        ids[k] = id;
        conf[k] = std::exp(r[3]);
    }
    return {};
}

}  // namespace basalt::dense
