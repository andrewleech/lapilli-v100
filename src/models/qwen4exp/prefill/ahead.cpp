#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/core/peer_experts.hpp"
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// Whether the copies ahead may take expert e of layer L: no card holds it, and its host copy is pinned.
bool Prefill::Run::Chunk::ahead_takes(int64_t L, int32_t e) const {
    if (m.host_res[(size_t) L * m.g->n_expert + e] >= 0) return false;
    if (ppc && ppc->peer && ppc->peer->has(L, e)) return false;
    if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(L, e)) return false;
    return m.src->pinned(L, e);
}

// (Lapilli) Whether layer L's routing is worth a guess: some expert of it could be copied ahead. Basalt 952d5f29c skips the layers the
// main card holds whole; those the two cards hold between them have nothing to copy either.
bool Prefill::Run::Chunk::guess_serves(int64_t L) const {
    if (m.host_res == nullptr || m.src == nullptr) return false;
    for (int32_t e = 0; e < (int32_t) m.g->n_expert; ++e)
        if (ahead_takes(L, e)) return true;
    return false;
}

// A chunk below stream_all_min(): each layer's MoE half also runs the next layer's router on its FFN rows, and the
// experts that guess gives more rows than the CPU share takes (most first; not resident, not the peer's) are
// copied ahead into the ring's slots past STAGE for that layer's parity, once this layer has every input of its
// combine (the CPU's and the peer's rows cross the same link): the link then works through this layer's end and
// the next one's attention half, when it would idle.  The next layer reads the ones its routing picked in place;
// what was copied ahead never changes what is computed or in which order.
bool Prefill::Run::Chunk::copy_ahead(int64_t L) {
    if (ahead_n <= 0 || L >= LE || m.guess_layer != L) return true;
    // a layer whose K/V streams from the host uploads it on the compute stream: no copies ahead of it
    if (core::is_qsa_layer(g, L)) {
        int64_t qi = 0;
        for (int64_t i = 0; i < L; ++i) qi += core::is_qsa_layer(g, i) ? 1 : 0;
        if (ss.qsa_states[(size_t) qi].kv_mode == 1) return true;
    }
    if (m.ahead_ev == nullptr && cudaEventCreateWithFlags(&m.ahead_ev, cudaEventDisableTiming) != cudaSuccess) {
        m.ahead_ev = nullptr;
        return true;
    }
    std::vector<std::pair<int32_t, int32_t>> want;   // (-rows, expert)
    for (int32_t e = 0; e < (int32_t) m.g->n_expert; ++e) {
        const int32_t c = m.guess_rows[(size_t) e];
        if (c <= basalt::kernels::cpu::MAXT || !ahead_takes(L, e)) continue;
        want.emplace_back(-c, e);
    }
    std::sort(want.begin(), want.end());
    const int b = (int) (L & 1);
    std::vector<int32_t>& slot_of = m.ahead_slot[b];
    std::fill(slot_of.begin(), slot_of.end(), -1);
    m.ahead_layer[b] = L;
    if (cudaEventRecord(m.ahead_ev, m.cs) != cudaSuccess || cudaStreamWaitEvent(m.copy, m.ahead_ev, 0) != cudaSuccess) {
        err = "prefill: cannot order expert copies ahead";
        return false;
    }
    int k = 0;
    for (size_t i = 0; i < want.size() && k < ahead_n; ++i) {
        const int32_t e = want[i].second;
        const uint8_t* bl = m.src->blob(L, e);
        if (bl == nullptr) continue;
        const int sl = STAGE + b * ahead_n + k++;
        if ((m.stage_live[sl] && cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0) != cudaSuccess) ||
            cudaMemcpyAsync(m.stage_dev[sl], bl, (size_t) lay0.blob_size(L, e), cudaMemcpyHostToDevice, m.copy) != cudaSuccess ||
            cudaEventRecord(m.copied[sl], m.copy) != cudaSuccess) {
            err = std::string("prefill: an expert's copy ahead: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        m.stage_live[sl] = true;
        slot_of[(size_t) e] = sl;
        ++owner.stats_.experts_streamed;
        ++owner.stats_.experts_dma;
    }
    return true;
}

// (Lapilli) The same between two lanes, once the second one's copies for layer L - 1 are on their way: the first lane's routing of
// layer L comes an attention half later, and its copies would start only then. The experts either lane's guess gives the most
// rows go to the ring's next slots, where the first lane finds them as the second one finds the first one's (walk_v70).
bool Prefill::Run::Chunk::copy_ahead_lanes(int64_t L) {
    if (!lane_guess || m.lane != 1 || L >= LE || m.guess_layer != L) return true;
    std::vector<std::pair<int32_t, int32_t>> want;   // (-rows, expert)
    for (int32_t e = 0; e < (int32_t) m.g->n_expert; ++e) {
        const int32_t c = m.guess_rows[(size_t) e];
        if (c <= basalt::kernels::cpu::MAXT || !ahead_takes(L, e)) continue;
        want.emplace_back(-c, e);
    }
    std::sort(want.begin(), want.end());
    for (size_t i = 0; i < want.size() && i < (size_t) kLaneAhead; ++i) {
        const int32_t e = want[i].second;
        const uint8_t* bl = m.src->blob(L, e);
        if (bl == nullptr) continue;
        const int sl = m.slot_next;
        m.slot_next = (sl + 1) % m.ring;
        if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
        if (cudaMemcpyAsync(m.stage_dev[sl], bl, (size_t) lay0.blob_bytes(L), cudaMemcpyHostToDevice, m.copy) != cudaSuccess) {
            err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        cudaEventRecord(m.copied[sl], m.copy);
        m.stage_live[sl] = true;
        m.slot_key[sl] = L * m.g->n_expert + e;
        ++owner.stats_.experts_streamed;
        ++owner.stats_.experts_dma;
    }
    return true;
}

}  // namespace basalt::prefill
