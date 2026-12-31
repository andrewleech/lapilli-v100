// src/models/mistral5/prompt_v70.cpp - (Lapilli, V100) the prompt path's products and routed experts on V100s (prompt_v70.hpp).
#include "models/mistral5/prompt_v70.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/direct_product_v70.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "basalt/prefill/narrow_product_v70.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/mistral5/kernels/prompt_v70.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace v70 = basalt::prefill::v70;

namespace {


[[noreturn]] void failed(const std::string& what) { throw std::runtime_error("mistral5 prompt (V100): " + what); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) failed(std::string(what) + ": " + cudaGetErrorString(e));
}

v70::DirectMatrix matrix(const Mx8& m, void* y, float scale = 1.0f, float relu2_cap = 0.0f) {
    if (!m.v70) failed("an MXFP8 matrix is not in a V100's order");
    return {m.w, y, m.rows, m.rows, scale, m.top, relu2_cap};
}

// y [rows][ld] (+)= scale x . w^T by a bf16 matrix, in one launch.  The kernel takes whole tiles of 64 of its rows, 2,048 of them at most: any
// other matrix goes as two halves, which share the rows it lacks to fill them (written twice then, with the same bits).
void few_rows(const Bf16& w, const uint16_t* x, int rows, float* y, int64_t ld, cudaStream_t st, float scale = 1.0f, bool add = false) {
    constexpr int64_t kTile = 64;
    const int parts = w.rows % kTile == 0 && w.rows <= v70::kNarrowRows ? 1 : 2;
    const int64_t n = parts == 1 ? w.rows : (w.rows + 2 * kTile - 1) / (2 * kTile) * kTile, second = w.rows - n;
    if (second < 0 || (add && parts * n > w.rows)) failed("no product by a bf16 matrix of " + std::to_string(w.rows) + " rows");
    const void* const ws[2] = {w.w, w.w + second * w.K};
    float* const ys[2] = {y, y + second};
    for (int p = 0; p < parts; ++p)
        if (!v70::narrow_takes(n, w.K, ld) || !v70::narrow_takes(v70::NarrowForm::BF16, x, ws[p], ys[p]))
            failed("no product by a bf16 matrix of " + std::to_string(w.rows) + " x " + std::to_string(w.K));
    v70::narrow_product(v70::NarrowForm::BF16, x, ws, ys, parts, rows, n, w.K, ld, st, scale, add);
}

}  // namespace

// A chunk's choices on the host, and the rows they make in expert order: the main card's, then the second card's.  Then a block's experts between
// their steps, in `out`: the router's rows and, over them, the experts' input and the second card's sums; the latents; this card's sums.
struct PromptV70::Lists {
    int32_t *ids = nullptr, *tok = nullptr, *map = nullptr;   // pinned, a pair each
    float *w = nullptr, *w_away = nullptr;
    cudaEvent_t chosen = nullptr;
    int64_t pairs = 0;
    struct Rows {
        const uint8_t* blob;
        int64_t first;
        int32_t n;
    };
    std::vector<Rows> here, away;
    std::vector<int64_t> next;   // by expert: its rows while counted, then where its next one goes
    std::vector<prefill::PeerShare::Expert> share;
    prefill::PeerShare::Layer layer;
    v70::Group group;

    const MoeWeights* mw = nullptr;
    int rows = 0;
    uint16_t* x16 = nullptr;
    float *out = nullptr, *sum_away = nullptr, *lat = nullptr, *sum_here = nullptr;
    bool shared = false;
};

PromptV70::PromptV70(Mistral5Model& m, PromptPath* path) : m_(m), path_(path), l_(std::make_unique<Lists>()) {}

PromptV70::~PromptV70() {
    if (l_->ids) cudaFreeHost(l_->ids);
    if (l_->chosen) cudaEventDestroy(l_->chosen);
}

int PromptV70::widest() {
    constexpr int kStep = PromptPath::kMinChunk, kMost = PromptPath::kHomeChunk;
    static const int rows = std::clamp((int) core::exp_flag("prompt_chunk_rows_v70", kMost) / kStep * kStep, kStep, kMost);
    return rows;
}

bool PromptV70::init(int rows, std::string& err) {
    const Geometry& g = m_.geo();
    Lists& l = *l_;
    l.pairs = (int64_t) rows * g.n_used;
    if (cudaHostAlloc((void**) &l.ids, (size_t) l.pairs * 5 * 4, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        l.ids = nullptr;
        err = "cannot pin the lists of a prompt chunk's experts";
        return false;
    }
    l.tok = l.ids + l.pairs, l.map = l.tok + l.pairs;
    l.w = reinterpret_cast<float*>(l.map + l.pairs), l.w_away = l.w + l.pairs;
    if (cudaEventCreateWithFlags(&l.chosen, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create the prompt's events";
        return false;
    }
    l.next.resize((size_t) g.n_expert);
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    l.group.down_at = L.down_off;
    l.group.gu_type = l.group.d_type = kTypeMxfp4;
    l.group.relu2_cap = g.clamp;
    l.group.embd = g.n_latent, l.group.ff = g.n_ff_exp;
    if (!v70::supported_gateless(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp, g.clamp)) {
        err = "no V100 kernel for this pack's experts";
        return false;
    }
    l.layer.gu_type = l.layer.d_type = kTypeMxfp4;
    l.layer.v70 = true;
    l.layer.v70_down = L.down_off;
    l.layer.relu2_cap = g.clamp;
    return true;
}

bool PromptV70::stages() const {
    const core::ExpertTier* tier = m_.tier();
    return tier && tier->peers().empty() && m_.experts_off();
}

bool PromptV70::ready() const {
    const core::ExpertTier* tier = m_.tier();
    if (!tier) return false;
    const Geometry& g = m_.geo();
    const bool one = tier->peers().empty();   // those in RAM are copied in for the chunk (PromptPath::begin)
    if (!one && tier->sparse_down()) return false;   // (the second card's share reads a down matrix in the pack's order only)
    for (int l = 0; l < g.n_moe; ++l) {
        if (tier->fmt(l).down_sectors) return false;   // (no kernel here reads that order)
        if (one) continue;
        const prefill::PeerShare* share = tier->share_for(l);
        for (int e = 0; e < g.n_expert; ++e) {
            const core::ExpertTier::Source s = tier->locate(l, e);
            if (!s.dev && !(s.peer && share && share->combines())) return false;
        }
    }
    return true;
}

bool PromptV70::open(const Work& w, uint16_t* act, uint16_t* out_act, int32_t* tok, int32_t* map) {
    const Geometry& g = m_.geo();
    const int64_t R = w.R, E = g.n_embd, LT = g.n_latent;
    w_ = &w, act_ = act, out_act_ = out_act, tok_ = tok, map_ = map;
    l_->group.down_by_columns = m_.tier()->sparse_down();
    // The hidden rows lie before the experts' rows, and before the update an MLP's second product writes; the other rows in halves of a
    // buffer of the model's width.
    const auto floats = [&](const float* to) { return (int64_t) ((reinterpret_cast<intptr_t>(to) - reinterpret_cast<intptr_t>(w.proj)) / 4); };
    hidden_rows_ = floats(w.ex_rows) * 2 / g.n_ff_exp;
    if (!std::exchange(told_, true))
        basalt::log::info("basalt mistral5", "prompt path: chunks of %lld rows, %s", (long long) R,
                          stages() ? "the experts in RAM copied in a layer ahead" : "each card computing the experts it holds");
    return R * g.n_used <= l_->pairs && hidden_rows_ >= R && floats(w.upd) * 2 >= R * std::max(g.n_ff, g.n_ff_exp) &&
           floats(w.latn) >= 0 && floats(w.latn) + R * LT / 2 <= floats(w.ex_rows) && out_act == reinterpret_cast<uint16_t*>(w.xa) + R * E &&
           act == reinterpret_cast<uint16_t*>(w.upd) && (int64_t) g.n_head * g.head_dim <= 2 * E &&
           4 * LT <= E;
}

void PromptV70::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    // An input whose product writes the update lies in xa, past the scan's output; the attention's rows are wider and take all of it, which
    // has been read by then.
    const bool wide = m.K > m_.geo().n_embd;
    uint16_t* const act = y != w_->upd ? act_ : wide ? reinterpret_cast<uint16_t*>(w_->xa) : out_act_;
    if (x) v70::rows_f16(x, act, (int64_t) rows * m.K, st);
    else if (y != w_->upd || wide) failed("a product without its input");
    const v70::DirectMatrix d = matrix(m, y);
    v70::direct_products(v70::Blocks::MXFP8, act, &d, 1, rows, m.K, st);
}

void PromptV70::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld, cudaStream_t st) {
    const v70::DirectMatrix in = matrix(g.in, proj);
    v70::direct_products(v70::Blocks::MXFP8, xa, &in, 1, rows, g.in.K, st);
    few_rows(g.ab, xa, rows, ab, ld, st);
}

void PromptV70::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    auto* const h = reinterpret_cast<uint16_t*>(w_->proj);
    const v70::DirectMatrix u = matrix(up, h, 1.0f, m_.geo().clamp), d = matrix(down, y, 1.0f / v70::kRelu2Times);
    v70::direct_products(v70::Blocks::MXFP8, out_act_, &u, 1, rows, up.K, st);
    v70::direct_products(v70::Blocks::MXFP8, h, &d, 1, rows, down.K, st);
}

void PromptV70::route(const MoeWeights& mw, const float* x, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const Work& w = *w_;
    Lists& l = *l_;
    const int K = g.n_used, LT = g.n_latent, NE = g.n_expert;
    const int64_t E = g.n_embd, R = w.R, pairs = (int64_t) rows * K;
    l.mw = &mw, l.rows = rows, l.out = out, l.shared = false;
    if (path_) path_->v70_first(rows, st);   // the first layer's experts come in beside the mixer
    l.x16 = reinterpret_cast<uint16_t*>(out), l.sum_away = out + R * LT, l.lat = out + R * (E / 2), l.sum_here = l.lat + R * LT;
    v70::rows_f16(x, l.x16, rows * E, st);
    few_rows(mw.lat_down, l.x16, rows, l.lat, LT, st);
    few_rows(mw.router, l.x16, rows, w.rlog, NE, st);
    rows_rest(x, l.x16, rows * E, st);
    few_rows(mw.router, l.x16, rows, w.rlog, NE, st, 1.0f / kRestTimes, true);
    bk::RouterArgs ra;
    ra.n_expert = NE, ra.n_embd = (int) E, ra.k = K, ra.weight_scale = g.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    bk::router_select(w.rlog, mw.bias, rows, ra, w.ids, w.rw, st);
    prefill::PeerShare* const share = m_.tier()->share_for(mw.layer);
    ck(cudaMemcpyAsync(l.ids, w.ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, st), "the experts' choices");
    if (share) ck(cudaMemcpyAsync(l.w, w.rw, (size_t) pairs * 4, cudaMemcpyDeviceToHost, st), "the experts' weights");
    ck(cudaEventRecord(l.chosen, st), "the experts' choices");
    v70::rows_f16(l.lat, l.x16, (int64_t) rows * LT, st);
    if (share) share->send_activations(v70::kActType, l.x16, rows, st);   // (rows of fp16, Dims::f16: copies only)
}

void PromptV70::hand_out(cudaStream_t st) {
    const Geometry& g = m_.geo();
    Lists& l = *l_;
    const int K = g.n_used, NE = g.n_expert, layer = l.mw->layer;
    const int64_t rows = l.rows, pairs = rows * K;
    const core::ExpertTier& tier = *m_.tier();
    prefill::PeerShare* const share = tier.share_for(layer);
    const bool staged = path_ && path_->v70_stages();
    // where an expert lies on this card, its copy in the staging with those the tier holds; null: on the second card
    const auto here = [&](int e) { return staged ? path_->v70_expert(layer, e) : tier.locate(layer, e).dev; };
    ck(cudaEventSynchronize(l.chosen), "the router");

    // each expert's rows together, their tokens rising
    std::fill(l.next.begin(), l.next.end(), 0);
    for (int64_t p = 0; p < pairs; ++p) {
        const int32_t e = l.ids[p];
        if (e < 0 || e >= NE) failed("the router returned expert " + std::to_string(e));
        ++l.next[(size_t) e];
    }
    l.here.clear(), l.away.clear();
    int64_t mine = 0, all = 0;
    for (int pass = 0; pass < 2; ++pass) {
        for (int e = 0; e < NE; ++e) {
            const int64_t n = l.next[(size_t) e];
            if (n == 0) continue;
            const uint8_t* const dev = here(e);
            if ((dev == nullptr) != (pass == 1)) continue;
            const uint8_t* const peer = dev ? nullptr : tier.locate(layer, e).peer;
            if (!dev && !(peer && share)) failed("expert " + std::to_string(e) + " of layer " + std::to_string(layer) + " is on no card");
            (dev ? l.here : l.away).push_back({dev ? dev : peer, all, (int32_t) n});
            all += n;
        }
        if (pass == 0) mine = all;
    }
    // (the counts become places: an expert's rows start where the ones before it end)
    {
        size_t a = 0, b = 0;
        for (int e = 0; e < NE; ++e) {
            if (l.next[(size_t) e] == 0) continue;
            const bool dev = here(e) != nullptr;
            l.next[(size_t) e] = dev ? l.here[a++].first : l.away[b++].first;
        }
    }
    for (int64_t p = 0, t = 0; t < rows; ++t)
        for (int k = 0; k < K; ++k, ++p) {
            const int64_t r = l.next[(size_t) l.ids[p]]++;
            l.tok[r] = (int32_t) t;
            l.map[p] = r < mine ? (int32_t) r : -1;
            if (r >= mine) l.w_away[r - mine] = l.w[p];
        }
    // The lists stay as they are until the next layer's choices, which the stream sends after it has read them.
    if (mine > 0) ck(cudaMemcpyAsync(tok_, l.tok, (size_t) mine * 4, cudaMemcpyHostToDevice, st), "the experts' rows");
    ck(cudaMemcpyAsync(map_, l.map, (size_t) pairs * 4, cudaMemcpyHostToDevice, st), "the experts' rows");

    l.shared = !l.away.empty();
    if (!l.shared) return;
    l.share.clear();
    for (const Lists::Rows& a : l.away) {
        prefill::PeerShare::Expert x1;
        x1.blob = a.blob;
        x1.on_peer = true;
        x1.tok = l.tok + a.first;
        x1.w = l.w_away + (a.first - mine);
        x1.n = a.n;
        l.share.push_back(x1);
    }
    std::string err;
    if (!share->run(l.layer, l.x16, l.rows, l.share, l.sum_away, st, err)) failed(err);
}

void PromptV70::own(cudaStream_t st) {
    const Geometry& g = m_.geo();
    const Work& w = *w_;
    Lists& l = *l_;
    v70::Group& group = l.group;
    if (path_) path_->v70_wait(l.mw->layer, st);
    int64_t held = 0;
    const auto launch = [&] {
        if (group.n > 0) v70::experts(group, l.x16, tok_, reinterpret_cast<uint16_t*>(w.proj), w.ex_rows, st);
        group.n = 0, held = 0;
    };
    for (const Lists::Rows& a : l.here) {
        if (group.n == v70::kMaxExperts || held + a.n > hidden_rows_) launch();
        group.add(a.blob, (int32_t) a.first, a.n);
        held += a.n;
    }
    launch();
    if (path_) path_->v70_done(l.mw->layer, l.rows, st);
    latent_sum(w.ex_rows, map_, w.rw, l.rows, g.n_used, g.n_latent, l.sum_here, st);
}

void PromptV70::finish(cudaStream_t st) {
    const Geometry& g = m_.geo();
    Lists& l = *l_;
    prefill::PeerShare* const share = m_.tier()->share_for(l.mw->layer);
    std::string err;
    if (l.shared && !share->join(st, err)) failed(err);
    if (share && !l.shared) share->wait_activations(st);   // the rows it was sent leave before `out` takes others
    auto* const lat16 = reinterpret_cast<uint16_t*>(w_->latn);   // over the MLP's hidden rows, which have been read
    latent_norm_f16(l.sum_here, l.shared ? l.sum_away : nullptr, l.rows, g.n_latent, l.mw->lat_norm, g.rms_eps, lat16, st);
    few_rows(l.mw->lat_up, lat16, l.rows, l.out, g.n_embd, st);
}

// ---- one V100 copies the experts it lacks in from RAM, a layer ahead of the one that runs, as PromptPath::experts does on other cards
const uint8_t* PromptPath::v70_expert(int l, int e) const {
    return static_cast<const uint8_t*>(up_h_[(size_t) l * (size_t) m_.geo().n_expert + (size_t) e]);
}

void PromptPath::v70_first(int rows, cudaStream_t st) {
    std::string err;
    if (std::exchange(first_pending_, false) && !issue(0, rows, st, err)) failed(err);
}

void PromptPath::v70_wait(int l, cudaStream_t st) {
    if (staging_) ck(cudaStreamWaitEvent(st, copied_[l % banks_], 0), "the experts' copies");
}

void PromptPath::v70_done(int l, int rows, cudaStream_t st) {
    if (!staging_ || hold_) return;   // a later chunk of the pass still reads them
    ck(cudaEventRecord(done_[l % banks_], st), "the experts' staging");
    std::string err;
    if (l + 1 < m_.geo().n_moe && !issue(l + 1, rows, st, err)) failed(err);
}

}  // namespace basalt::models::mistral5
