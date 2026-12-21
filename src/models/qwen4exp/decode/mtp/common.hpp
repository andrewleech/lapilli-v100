#pragma once

#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/draft_cum.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/on_device.hpp"

#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/native_rope.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/models/qwen4exp/kernels/q5k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_index.hpp"
#include "basalt/models/qwen4exp/kernels/q80_proxy.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/rope.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/pdl.hpp"

#include <memory>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <optional>
#include <sstream>
#include <vector>
#include "basalt/platform/compiler.hpp"
#include "basalt/log.hpp"
#include "basalt/core/xid_diag.hpp"


namespace basalt::core::mtp_detail {

constexpr float EPS = 1e-6f;
constexpr int GGML_Q8_0 = 8;
using Clock = std::chrono::steady_clock;

// spare rows the draft head carries after the base rows, for the head rows of tokens the subset lacks
constexpr int64_t kDraftCtxRows = 512;
// of them, the rows a prompt's tokens may take: the rest stay free for the reply's own
constexpr int64_t kDraftCtxPromptRows = 384;
// the rows the target's candidates leave free for the reply's own picks
constexpr int64_t kDraftCtxPickRows = 64;

// carves one allocation: a first pass with no base counts the bytes, a second hands out the pointers
struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

double ms_since(Clock::time_point t);
/// The round and chain graphs read every hyper-connection with the one-kernel read (Flash-Next's widths).
bool dec_draft_hcf();
basalt::kernels::QsaShapes shapes_of(const ModelGeometry& g);
bool read_file(const FileRange& r, std::vector<uint8_t>& out);

// BASALT_XID_DIAG: where an MTP prefill stands when a CUDA error shows (store: the sequence it writes, main: the main one)
struct XidPrefill {
    int dev = -1, store = -1, main = -1, cur = -1;
    int64_t cell0 = 0, n = 0;
    int32_t rope_off = 0;
};

inline XidPrefill xid_at(int dev, int store, int main, int cur, int64_t cell0, int64_t n, const std::vector<int32_t>& offs) {
    return {dev, store, main, cur, cell0, n, (size_t) store < offs.size() ? offs[(size_t) store] : 0};
}

inline void xid_report(const char* what, cudaError_t e, const XidPrefill& p) {
    const std::string last = xid::last();
    xid::line("error %s: %s dev %d store %d main %d cur %d cell0 %lld n %lld rope_off %d last {%s}", what,
              cudaGetErrorString(e), p.dev, p.store, p.main, p.cur, (long long) p.cell0, (long long) p.n, (int) p.rope_off,
              last.c_str());
    xid::dump();
}

// an error the last fence found already pending: the prefill's own failure then is not reported as raised by it
inline bool& xid_pending_seen() {
    static bool seen = false;
    return seen;
}

// the device's work so far runs out here, before the prefill enqueues anything (the error stays for the usual path)
inline void xid_fence(const XidPrefill& p, cudaStream_t s) {
    const OnDevice on(p.dev);
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) e = cudaPeekAtLastError();
    if (e == cudaSuccess) {
        const cudaError_t q = cudaStreamQuery(s);
        if (q != cudaErrorNotReady) e = q;
    }
    xid_pending_seen() = e != cudaSuccess;
    if (e != cudaSuccess) xid_report("pending BEFORE mtp prefill", e, p);
}

}
