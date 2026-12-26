// src/dense/forward_batch.cpp - a batch window of the dense stack: several sessions' rows through the layers in one
// forward, staged and launched as a graph.
#include "window_graphs.hpp"

namespace basalt::dense {

namespace {

int batch_max_n_bucket(int max_n) {
    if (max_n <= 2) return 2;
    if (max_n <= 4) return 4;
    if (max_n <= 8) return 8;
    return 16;
}

void batch_gdn(Model& m, const Layer& L, int gi, size_t gdn_floats, int S, int rows, int max_n, bool trees, cudaStream_t s) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const int H = g.n_embd, C = g.conv_channels();
    const void* xq = wnorm(m, b.x, L.attn_norm, b.xn, L.qkv, rows, g.eps, s);
    kernels::DecRecArgs a = gdn_args(m, L);
    a.qkv = b.rq;
    a.single_in_place = true;   // a one-row segment's state goes straight back (stage_batch marks its session)
    // the gates once per row and head (they read b.xn only), beside the qkv/z product
    cudaEventRecord(m.gate_fork, s);
    cudaStreamWaitEvent(m.gate_side, m.gate_fork, 0);
    {
        kernels::PdlScope p(true, true);
        kernels::dec_gdn_gates(a, rows, b.gab, m.gate_side);
    }
    cudaEventRecord(m.gate_join, m.gate_side);
    prod_group(m, b.xn, xq, L.qkv, {{&L.qkv, b.rq}, {&L.z, b.z}}, rows, s);
    cudaStreamWaitEvent(s, m.gate_join, 0);
    // the raw output in b.y, normed there in place when the out product reads fp32 rows
    a.o = b.y;
    if (on_wg(L.out.type)) { a.y16 = (uint16_t*) b.xq; a.y = nullptr; }
    // a block row a segment, its GDN rows straight into its session's store (the commit's)
    // in a graph the recurrence still starts early behind the product (its edge from the gates is programmatic too,
    // and it reads them after its wait); launched directly it follows the join the plain way
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(s, &cap);
    // (Lapilli) trees: a segment is one only in UBTree's branching windows; without one, the kernel without the tree code
    {
        kernels::PdlScope p(true, cap != cudaStreamCaptureStatusActive);
        kernels::dec_gdn_rec_seg_split(a, b.btab->first, (size_t) gi * gdn_floats, S, max_n, rows, s,
                                       b.btab->sdst, (size_t) gi * m.rows * C, (size_t) gi * m.rows * g.gdn_v_heads, b.gab,
                                       trees);
    }
    prod_add(m, L.out, on_wg(L.out.type) ? b.xq : wact(m, b.y, L.out, rows, s), b.x, rows, s);
}

}  // namespace

model::GraphLru<core::CapturedGraph>::Key batch_graph_key(const Model& m, const BatchSeg* segs, int S) {
    int max_n = 1;
    for (int k = 0; k < S; ++k) max_n = std::max(max_n, segs[k].T);
    const BatchShape shape = batch_shape(m, segs, S);
    uint64_t need_xn = 0;
    if (m.lb == 0) {
        bool xn = !on_wg(m.wd.head.type);
        for (int k = 0; k < S && !xn; ++k) xn = segs[k].st->hid != nullptr;
        need_xn = xn ? 1u : 0u;
    }
    const uint64_t attn_key = m.n_attn > 0 ? (((uint64_t) shape.tiles << 1) | (shape.ntl == 2 ? 1u : 0u)) : 0u;
    return {
        m.n_gdn > 0 ? (uint64_t) S : 0u,
        m.n_gdn > 0 ? (uint64_t) batch_max_n_bucket(max_n) : 0u,
        attn_key,
        need_xn,
        shape.attn.bits() << 1 | (uint64_t) shape.trees,
    };
}

// The batch window's work on the device, all of it from device inputs (tokens, positions, segment table and per-layer KV
// addresses), so it can be captured once per launch shape and replayed for any combination of sessions and positions.
// Per-session output copies (dacc, hid, logits) run outside the graph in Session::batch_take.
void batch_body(Model& m, const BatchSeg* segs, int S, const std::function<void()>* handed) {
    const Geometry& g = m.g;
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    const int H = g.n_embd;
    int rows = 0, max_n = 1;
    for (int k = 0; k < S; ++k) {
        rows += segs[k].T;
        max_n = std::max(max_n, segs[k].T);
    }
    const BatchShape shape = batch_shape(m, segs, S);
    const size_t gdn_floats = segs[0].st->gdn_floats;
    const Weights& w = m.wd;
    {
        kernels::PdlScope pdl(true);
        if (m.lb == 0) embed_rows(m, b.tok, rows, s);
        // the block drafter's features packed in b.dacc until Session::batch_take copies each session's rows
        window_layers(m, rows, b.dacc, [&](int il) {
            const Layer& L = w.layers[(size_t) il];
            if (L.kind == Mixer::Gdn) batch_gdn(m, L, m.gdn_index[(size_t) il], gdn_floats, S, rows, max_n, shape.trees, s);
            else batch_attn(m, L, m.attn_index[(size_t) il], rows, shape, s);
            win_ffn(m, L, rows, s);
        }, s, handed);
        if (m.lb > 0) return;   // the second card of a split has no head
        bool need_xn = !on_wg(w.head.type);
        for (int k = 0; k < S && !need_xn; ++k) need_xn = segs[k].st->hid != nullptr;
        prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head, rows, g.eps, s), b.hl, rows, s);
    }
}

void stage_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3) {
    if (S < 1 || S > kernels::kBatchSegsMax) return;
    WindowScratch& b = m.ws;
    const cudaStream_t s = segs[0].st->stream;
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    int rows = 0;
    BatchTable tab{};
    tab.ameta.n = S;
    const int G = m.g.n_kv > 0 ? m.g.n_head / m.g.n_kv : 0;
    const int R = 16 * (m.n_attn > 0 ? batch_attn_ntl(m, segs, S, false) : 1);
    std::vector<kernels::AttnSegKv> host_kv;
    if (m.n_attn > 0) host_kv.resize((size_t) S * (size_t) m.n_attn);
    for (int k = 0; k < S; ++k) {
        SessionState& st = *segs[k].st;
        const int T = segs[k].T;
        st.alt_ready = false;   // the batch recurrence leaves its state to the commit, but a one-row segment's
        st.state_written = T == 1 && m.n_gdn > 0;   // state, which it writes in place (the commit keeps the conv history)
        tab.ameta.row0[k + 1] = rows + T;
        if (G > 0) tab.ameta.tile0[k + 1] = tab.ameta.tile0[k] + (T * G + R - 1) / R;
        tab.ameta.pos0[k] = (int32_t) segs[k].pos;
        tab.ameta.tree_mask[k] = segs[k].tree ? segs[k].tree->mask : nullptr;
        for (int ai = 0; ai < m.n_attn; ++ai)
            host_kv[(size_t) k * (size_t) m.n_attn + (size_t) ai] = {
                st.kc[(size_t) ai], st.vc[(size_t) ai], st.kq[(size_t) ai], st.far_kv[(size_t) ai]};
        tab.first[k] = {st.gdn, rows, 0, T, T, k, (int32_t) segs[k].pos, segs[k].tree ? segs[k].tree->parent : nullptr};
        const size_t C = (size_t) m.g.conv_channels(), HV = (size_t) m.g.gdn_v_heads;
        if (m.n_gdn > 0) tab.sdst[k] = {b.rec_qkv + rows * C, b.rec_h + rows * C, b.rec_gate + rows * HV, b.rec_beta + rows * HV};
        st.rec_row = rows;
        rows += T;
    }
    const int32_t bounds[2] = {0, rows};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.btab, &tab, sizeof tab, cudaMemcpyHostToDevice, s);
    if (!host_kv.empty())
        cudaMemcpyAsync(b.attn_kv, host_kv.data(), host_kv.size() * sizeof(kernels::AttnSegKv), cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) rows * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) rows * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
}

namespace {

// The graph of one card of a layer split's batch window, keyed by launch shape alone in its model's batch: captured when it is
// missing, as forward_window's, and nothing launched. (Lapilli) Null: the card has no memory for it, and the shape goes without one
// from then on, as on one card (model/batch_driver.hpp).
bool batch_graph(Model& m, const BatchSeg* segs, int S, core::CapturedGraph*& graph, std::string& err) {
    using Shared = model::BatchShared;
    int rows = 0;
    for (int k = 0; k < S; ++k) rows += segs[k].T;
    model::GraphLru<core::CapturedGraph>::Key key = batch_graph_key(m, segs, S);
    key.push_back((uint64_t) rows);
    graph = m.batch.graphs.find(key);
    if (graph != nullptr) return true;
    if (const uint8_t* seen = m.batch.seen.find(key); seen != nullptr && *seen == Shared::kGraphless) return true;
    core::CapturedGraph g;
    const core::CaptureRun made = core::capture_only(g, segs[0].st->stream, [&] { batch_body(m, segs, S); }, [&](std::string&) {
        (void) cudaGetLastError();
        if (!std::exchange(m.batch.graph_short_noted, true))
            basalt::log::warn("basalt dense", "a batch window's graph found no device memory: windows of its shape run without one");
        return true;
    }, err);
    if (made == core::CaptureRun::Captured) graph = &m.batch.graphs.insert(std::move(key), std::move(g));
    if (made == core::CaptureRun::Direct) m.batch.seen.insert(std::move(key), uint8_t(Shared::kGraphless));
    return made != core::CaptureRun::Failed;
}

}  // namespace

bool forward_batch(Model& m, const BatchSeg* segs, int S, const int32_t* tokens, const int32_t* pos3, std::string& err) {
    if (S < 1 || S > kernels::kBatchSegsMax) {
        err = "dense batch window of " + std::to_string(S) + " segments exceeds kBatchSegsMax (" +
              std::to_string(kernels::kBatchSegsMax) + ")";
        return false;
    }
    SplitCards cards;
    if (!cards.list(m, err)) return false;
    std::vector<BatchSeg> peers[SplitCards::kMost];   // the later cards' sessions
    core::CapturedGraph* graph[SplitCards::kMost] = {};
    bool graphs[SplitCards::kMost];
    const auto card_segs = [&](int c) { return c == 0 ? segs : peers[c].data(); };
    for (int c = 0; c < cards.n; ++c) {
        if (c > 0) {
            const BatchSeg* before = card_segs(c - 1);
            peers[c].resize((size_t) S);
            for (int k = 0; k < S; ++k) peers[c][(size_t) k] = {before[k].st->peer.get(), before[k].T, before[k].pos};
        }
        const core::OnDevice on(cards.dev[c]);
        if (!batch_graph(*cards.m[c], card_segs(c), S, graph[c], err)) return false;
        graphs[c] = graph[c] != nullptr;
    }
    cards.lower();
    const auto stage = [&](int c) { stage_batch(*cards.m[c], card_segs(c), S, c == 0 ? tokens : nullptr, pos3); };
    return launch_split(cards.n, graphs, [&](int c) {
        const core::OnDevice on(cards.dev[c]);
        stage(c);
        return graph[c]->launch(card_segs(c)[0].st->stream, err) && cuda_ok("dense batch window", err);
    }, [&](int c, const std::function<void()>& next) {
        const core::OnDevice on(cards.dev[c]);
        stage(c);
        batch_body(*cards.m[c], card_segs(c), S, &next);
        return cuda_ok("dense batch window", err);
    }, [&] { cards.release(); });
}

}  // namespace basalt::dense
