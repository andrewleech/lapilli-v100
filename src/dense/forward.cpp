// src/dense/forward.cpp - a decode window of the dense stack: its commit, its layers' body, and its launch as a graph.
#include "window_graphs.hpp"

namespace basalt::dense {

// (Lapilli, V100) the rows a window's pairs by expert take at most (moe::quantize_units); BASALT_MOE_UNIT_ROWS sets them
int moe_unit_rows() {
    static const int n = [] {
        const char* e = std::getenv("BASALT_MOE_UNIT_ROWS");
        const int v = e ? std::atoi(e) : 0;
        return v > 0 ? std::min(v, kMoeTile) : kMoeUnitMost;
    }();
    return n;
}

kernels::GdnCommitLayers commit_args(const Model& m, const SessionState& st) {
    const Geometry& g = m.g;
    const int C = g.conv_channels();
    kernels::GdnCommitLayers a;
    a.state = st.gdn;
    const WindowScratch& b = m.ws;
    a.h = b.rec_h + (size_t) st.rec_row * C;
    a.qkv = b.rec_qkv + (size_t) st.rec_row * C;
    a.gate = b.rec_gate + (size_t) st.rec_row * g.gdn_v_heads;
    a.beta = b.rec_beta + (size_t) st.rec_row * g.gdn_v_heads;
    a.state_stride = st.gdn_floats;
    a.h_stride = (size_t) m.rows * C;
    a.gb_stride = (size_t) m.rows * g.gdn_v_heads;
    a.C = C;
    a.h_k = g.gdn_k_heads;
    a.h_v = g.gdn_v_heads;
    a.n_layers = m.n_gdn;
    return a;
}

void record_commit(Model& m, cudaStream_t s) {
    if (m.commit_n < m.commit_ev.size()) cudaEventRecord(m.commit_ev[m.commit_n++], s);
    else cudaStreamSynchronize(s);   // (more commits than events between two windows: this one lands before the next)
}

void commit_window(Model& m, SessionState& st, int n, cudaStream_t s, bool conv_only) {
    if (m.n_gdn == 0 || n <= 0) return;
    cudaMemcpyAsync(st.n_keep, &n, sizeof(int32_t), cudaMemcpyHostToDevice, s);
    kernels::GdnCommitLayers a = commit_args(m, st);
    a.n_keep = st.n_keep;
    a.conv_only = conv_only ? 1 : 0;
    kernels::gdn_commit_layers(a, s, 64, n);
    record_commit(m, s);
}

namespace {

// The window's work on the device, all of it from device inputs (tokens, positions, rows, first cell), so it can be
// captured once per row count and replayed at any position.  `handed`: window_layers.
void window_body(Model& m, SessionState& st, int T, int64_t pos, const kernels::DraftTree* tree, const std::function<void()>* handed = nullptr) {
    const Geometry& g = m.g;
    const Weights& w = m.wd;
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    const int H = g.n_embd;
    kernels::PdlScope pdl(true);   // the window gemm and its packs start early: their weights are read meanwhile
    if (m.lb == 0) embed_rows(m, b.tok, T, s);
    window_layers(m, T, st.dacc, [&](int il) {
        const Layer& L = w.layers[(size_t) il];
        if (L.kind == Mixer::Gdn) {
            win_gdn(m, st, L, m.gdn_index[(size_t) il], T, s, tree ? tree->parent : nullptr);
        } else {
            const int ai = m.attn_index[(size_t) il];
            win_attn(m, L, st.kc[(size_t) ai], st.vc[(size_t) ai], T, pos, s, st.kq[(size_t) ai], st.far_kv[(size_t) ai],
                     tree ? tree->mask : nullptr);
        }
        win_ffn(m, L, T, s);
    }, s, handed);
    if (m.lb > 0) return;   // the second card of a split has no head
    const bool need_xn = st.hid != nullptr || !on_wg(w.head.type);
    prod(m, w.head, wnorm(m, b.x, w.out_norm, need_xn ? b.xn : nullptr, w.head.type, H, T, g.eps, s), st.logits, T, s);
    if (st.hid) cudaMemcpyAsync(st.hid, b.xn, (size_t) T * H * sizeof(float), cudaMemcpyDeviceToDevice, s);   // the drafter's
}

}  // namespace

namespace {

// The graph of a window of T rows: one per row count, state buffer (a one-row window writes the other one, st.alt_ready; the graph is the
// one of the buffer in use) and kind of window.
cudaGraphExec_t& window_graph(SessionState& st, int T, const kernels::DraftTree* tree) {
    return (tree ? st.tree_wg : st.wg)[st.gdn != st.gdn_first ? 1 : 0][T];
}

// What a lone window sets in its session before its kernels are launched or captured.
void window_state(SessionState& st, int T) {
    st.alt_ready = T == 1 && st.gdn_alt != nullptr;
    st.rec_row = 0;   // its GDN rows from the window scratch's first row
}

// One card's window: its inputs uploaded, then its graph for T rows (the first window of T rows runs as launched, then is
// captured for the next ones).  `tokens` null: the card takes its rows from the other (a split's second card).  A split's card
// without its graph runs as launched, `handed` called after its hand-off (forward_window).
bool launch_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                   std::string& err, const kernels::DraftTree* tree, const std::function<void()>* handed = nullptr) {
    WindowScratch& b = m.ws;
    const cudaStream_t s = st.stream;
    auto cuda_fail = [&](const char* what, cudaError_t e) {
        err = std::string(what) + ": " + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    };
    if (m.ws_done) cudaStreamWaitEvent(s, m.ws_done, 0);
    rec_wait(m, s);
    const int32_t bounds[2] = {0, T}, first[2] = {(int32_t) pos, 0};
    cudaMemcpyAsync(b.bounds, bounds, sizeof bounds, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos0, first, sizeof first, cudaMemcpyHostToDevice, s);
    if (tokens) cudaMemcpyAsync(b.tok, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(b.pos, pos3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, s);
    window_state(st, T);
    cudaGraphExec_t& wg = window_graph(st, T, tree);
    if (wg) {
        if (const cudaError_t e = core::window_sync::timed_graph_launch(wg, s); e != cudaSuccess) return cuda_fail("dense window graph", e);
        return cuda_ok("dense window", err);
    }
    window_body(m, st, T, pos, tree, handed);
    if (!cuda_ok("dense window", err)) return false;
    return m.hand != nullptr || capture_next(st, wg, s, [&] { window_body(m, st, T, pos, tree); }, "dense window capture", err);
}

}  // namespace

bool forward_window(Model& m, SessionState& st, const int32_t* tokens, int T, int64_t pos, const int32_t* pos3,
                    std::string& err, const kernels::DraftTree* tree) {
    if (!m.split) return launch_window(m, st, tokens, T, pos, pos3, err, tree);
    // A layer split's window waits on the other card's inside its graph: it is captured first and only its graph runs, so no
    // kernel loads lazily (which waits for the card to idle) while a wait holds the card.  (Lapilli) Every card's graph is made
    // before any card is launched: the later card, launched first, waited for ever when the main card's graph then failed.
    SplitCards cards;
    if (!cards.list(m, err)) return false;
    SessionState* state[SplitCards::kMost];
    bool graphs[SplitCards::kMost];
    for (int c = 0; c < cards.n; ++c) {
        SessionState& cs = *(state[c] = c == 0 ? &st : state[c - 1]->peer.get());
        cudaGraphExec_t& wg = window_graph(cs, T, tree);
        if (!wg) {
            const core::OnDevice on(cards.dev[c]);
            window_state(cs, T);
            if (!capture_next(cs, wg, cs.stream, [&] { window_body(*cards.m[c], cs, T, pos, tree); }, "dense window capture", err)) return false;
        }
        graphs[c] = wg != nullptr;
    }
    cards.lower();
    const auto launch = [&](int c, const std::function<void()>* handed) {
        const core::OnDevice on(cards.dev[c]);
        return launch_window(*cards.m[c], *state[c], c == 0 ? tokens : nullptr, T, pos, pos3, err, tree, handed);
    };
    return launch_split(cards.n, graphs, [&](int c) { return launch(c, nullptr); },
                        [&](int c, const std::function<void()>& next) { return launch(c, &next); }, [&] { cards.release(); });
}

}  // namespace basalt::dense
