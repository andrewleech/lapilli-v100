// tests/prefill/moe_v70_peer_test.cu - (Lapilli, two V100s) a second card's share of a prompt chunk's experts on Volta's own
// kernels (PeerShare with Layer::v70): the same bits as the main card computing the same rows, whether the share takes the chunk
// in one run or in pieces, and whatever the launches. Flash-Next's shapes and formats; then experts without a gate, Mistral 5's, on rows
// that cross as fp16 (Dims::f16), with the time such a layer takes, alone and behind a long job of the main card. Exit 1 on a difference, 77
// without two V100s.
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "mmq_random_blocks.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace mmq = basalt::prefill::mmq;
namespace v70 = basalt::prefill::v70;
using basalt::prefill::PeerShare;

constexpr int N = 2560, FF = 640, K = 10, E = 40, T = 1700;
constexpr ggml_type kGu = GGML_TYPE_Q4_K, kDown = GGML_TYPE_Q5_1;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
template <class V> V* put(const std::vector<V>& v) {
    V* p = nullptr;
    ck(cudaMalloc((void**) &p, v.size() * sizeof(V) + 4096), "cudaMalloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class V> V* room(size_t n) {
    V* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(V) + 4096), "cudaMalloc");
    return p;
}

int run() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 0.02f), nx(0.0f, 1.0f);
    const size_t gb = mmq::matrix_bytes(kGu, FF, N), db = mmq::matrix_bytes(kDown, N, FF), blob = 2 * gb + db;
    // the experts' matrices on both cards
    std::vector<uint8_t> w(blob * E);
    for (int e = 0; e < E; ++e) {
        if (e >= 3) { std::memcpy(w.data() + blob * (size_t) e, w.data() + blob * (size_t) (e % 3), blob); continue; }
        std::vector<float> v((size_t) 3 * FF * N);
        for (float& x : v) x = nd(rng);
        ggml_quantize_chunk(kGu, v.data(), w.data() + blob * (size_t) e, 0, 2 * FF, N);
        ggml_quantize_chunk(kDown, v.data() + (size_t) 2 * FF * N, w.data() + blob * (size_t) e + 2 * gb, 0, N, FF);
    }
    std::vector<float> x((size_t) T * N);
    for (float& v : x) v = nx(rng);
    // each token picks K experts, the first ones more often
    std::vector<std::vector<int32_t>> tok(E);
    std::vector<std::vector<float>> wt(E);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<char> has(E, 0);
        for (int k = 0; k < K;) {
            const int e = std::min<int>(E - 1, (int) (E * ud(rng) * ud(rng)));
            if (has[(size_t) e]) continue;
            has[(size_t) e] = 1;
            tok[(size_t) e].push_back(t);
            wt[(size_t) e].push_back(ud(rng));
            ++k;
        }
    }
    cudaSetDevice(1);
    uint8_t* w1 = put(w);
    cudaSetDevice(0);
    uint8_t* w0 = put(w);
    float* dx = put(x);
    // the main card: every row, then the tokens' sums in expert order, and their fp16 rows
    std::vector<int32_t> src, of{0}, ix, ut;
    std::vector<float> rw;
    std::vector<std::vector<int32_t>> of_token(T);
    v70::Group g;
    g.gu_type = kGu; g.d_type = kDown; g.embd = N; g.ff = FF; g.up_at = gb; g.down_at = 2 * gb;
    for (int e = 0; e < E; ++e) {
        const uint8_t* b = w0 + blob * (size_t) e;
        g.add(b, (int32_t) src.size(), (int32_t) tok[(size_t) e].size());
        for (size_t i = 0; i < tok[(size_t) e].size(); ++i) {
            of_token[(size_t) tok[(size_t) e][i]].push_back((int32_t) src.size());
            src.push_back(tok[(size_t) e][i]);
            rw.push_back(wt[(size_t) e][i]);
        }
    }
    for (int t = 0; t < T; ++t) {
        ut.push_back(t);
        ix.insert(ix.end(), of_token[(size_t) t].begin(), of_token[(size_t) t].end());
        of.push_back((int32_t) ix.size());
    }
    const size_t R = src.size();
    uint8_t* q8 = room<uint8_t>(mmq::q8_bytes(T, N));
    uint16_t *x16 = room<uint16_t>((size_t) T * N), *h = room<uint16_t>(R * FF);
    uint8_t* packed = room<uint8_t>(basalt::kernels::b10_row_bytes(N) * (size_t) T);
    float *rows = room<float>(R * N), *acc = room<float>((size_t) T * N), *dst = room<float>((size_t) T * N);
    int32_t *dsrc = put(src), *dut = put(ut), *dof = put(of), *dix = put(ix);
    float* drw = put(rw);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    mmq::quantize(dx, nullptr, q8, v70::kActType, N, N, T, st);
    v70::activations(q8, T, N, x16, st);
    v70::experts(g, x16, dsrc, h, rows, st);
    cudaMemsetAsync(acc, 0, (size_t) T * N * 4, st);
    basalt::kernels::accumulate_rows_csr(acc, rows, drw, dut, dof, dix, T, N, st);
    basalt::kernels::rows_to_b10(acc, packed, T, N, st);
    void* host = nullptr;
    ck(cudaHostAlloc(&host, basalt::kernels::b10_row_bytes(N) * (size_t) T, cudaHostAllocPortable | cudaHostAllocMapped), "host");
    ck(cudaMemcpyAsync(host, packed, basalt::kernels::b10_row_bytes(N) * (size_t) T, cudaMemcpyDeviceToHost, st), "to the host");
    ck(cudaStreamSynchronize(st), "the main card");
    basalt::kernels::rows_from_b10_mapped(dst, host, T, N, st);
    ck(cudaStreamSynchronize(st), "the main card's sums");
    std::vector<float> want((size_t) T * N), got((size_t) T * N);
    ck(cudaMemcpy(want.data(), dst, want.size() * 4, cudaMemcpyDeviceToHost), "want");

    PeerShare::Layer L;
    L.gu_type = kGu;
    L.d_type = kDown;
    L.v70 = true;
    L.v70_up = gb;
    L.v70_down = 2 * gb;
    std::vector<PeerShare::Expert> ex((size_t) E);
    for (int e = 0; e < E; ++e) {
        ex[(size_t) e].blob = w1 + blob * (size_t) e;
        ex[(size_t) e].on_peer = true;
        ex[(size_t) e].tok = tok[(size_t) e].data();
        ex[(size_t) e].w = wt[(size_t) e].data();
        ex[(size_t) e].n = (int) tok[(size_t) e].size();
    }
    int fails = 0;
    struct Case { int tokens, pieces, experts, launch_rows; };
    for (const Case& c : {Case{T, 1, 64, T}, Case{T, 1, 5, T}, Case{600, 3, 64, 600}, Case{440, 4, 7, 440}}) {
        PeerShare::Dims d;
        d.n_embd = N;
        d.n_ff = FF;
        d.group_bytes = 256;
        d.act_bytes = mmq::q8_bytes(c.tokens, N);
        d.max_tokens = c.tokens;
        d.max_rows = (int64_t) c.tokens * K;
        d.n_expert = E;
        d.launch_experts = c.experts;
        d.launch_rows = c.launch_rows;
        d.stage_bufs = d.bufs = 2;
        d.combine = d.sums10 = d.acc_fused = true;
        d.pieces = c.pieces;
        d.v70 = true;
        PeerShare share;
        std::string err;
        if (!share.open(0, 1, d, err)) throw std::runtime_error(err);
        // the groups: as many rows as a launch holds
        int64_t rows_in = 0;
        int in = 0;
        for (size_t i = 0; i < ex.size(); ++i) {
            ex[i].group = i == 0 || in == c.experts || rows_in + ex[i].n > c.launch_rows;
            if (ex[i].group) { rows_in = 0; in = 0; }
            rows_in += ex[i].n;
            ++in;
        }
        size_t diff = 0;
        for (int rep = 0; rep < 3; ++rep) {
            cudaMemsetAsync(dst, 0xFF, (size_t) T * N * 4, st);
            if (!share.run(L, dx, T, ex, dst, st, err) || !share.join(st, err)) throw std::runtime_error(err);
            ck(cudaStreamSynchronize(st), "the share");
            ck(cudaMemcpy(got.data(), dst, got.size() * 4, cudaMemcpyDeviceToHost), "got");
            for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
        }
        std::printf("second card, %d tokens %s, up to %d experts a launch: %s (%zu of %zu values differ)\n", T,
                    c.pieces == 1 ? "in one run" : ("in pieces of " + std::to_string(c.tokens)).c_str(), c.experts, diff ? "DIFFERS" : "the main card's bits", diff,
                    3 * got.size());
        fails += diff != 0;
    }
    for (void* p : std::initializer_list<void*>{w0, dx, q8, x16, h, packed, rows, acc, dst, dsrc, dut, dof, dix, drw}) cudaFree(p);
    cudaSetDevice(1);
    cudaFree(w1);
    cudaSetDevice(0);
    return fails;
}

// A chunk of 8,192 tokens, ten experts of 512 each, the first 346 of them on the second card: the sums it sends back, in fp32, are the main
// card's own of the same rows, bit by bit, for shorter chunks too, whatever the launches, the activations sent ahead or with the run.
int run_f16() {
    constexpr int W = 768, H = 4096, PICKS = 10, ALL = 512, AWAY = 346, CHUNK = 8192;
    constexpr float kCap = 16.0f;
    std::mt19937 rng(12);
    const size_t half = mmq::matrix_bytes(GGML_TYPE_MXFP4, H, W), blob = 2 * half;
    std::vector<uint8_t> w(blob * AWAY);
    for (int e = 0; e < AWAY; ++e)
        if (e < 5) mmq_test::random_blocks(GGML_TYPE_MXFP4, w.data() + blob * (size_t) e, blob, rng);
        else std::memcpy(w.data() + blob * (size_t) e, w.data() + blob * (size_t) (e % 5), blob);
    std::vector<float> x((size_t) CHUNK * W);
    std::normal_distribution<float> nx(0.0f, 0.02f);
    for (float& v : x) v = nx(rng);
    std::vector<std::vector<int32_t>> tok(AWAY), rows_of(CHUNK);
    std::vector<std::vector<float>> wt(AWAY);
    for (int t = 0; t < CHUNK; ++t) {
        std::vector<char> has(ALL, 0);
        for (int k = 0; k < PICKS;) {
            const int e = (int) (rng() % ALL);
            if (has[(size_t) e]) continue;
            has[(size_t) e] = 1, ++k;
            if (e < AWAY) tok[(size_t) e].push_back(t), wt[(size_t) e].push_back((float) (rng() % 4096) / 4096.0f);
        }
    }
    cudaSetDevice(1);
    uint8_t* const w1 = put(w);
    cudaSetDevice(0);
    uint8_t* const w0 = put(w);
    float *const dx = put(x), *const dst = room<float>(x.size()), *const acc = room<float>(x.size());
    uint16_t* const x16 = room<uint16_t>(x.size());
    std::vector<int32_t> src, off{0}, at, every;
    std::vector<float> rw;
    std::vector<v70::Group> groups;
    int64_t held = 0, most = 0;
    for (int e = 0; e < AWAY; ++e) {
        if (groups.empty() || groups.back().n == v70::kMaxExperts) {
            v70::Group g;
            g.gu_type = g.d_type = GGML_TYPE_MXFP4, g.relu2_cap = kCap, g.embd = W, g.ff = H, g.down_at = half;
            groups.push_back(g);
            held = 0;
        }
        const std::vector<int32_t>& of = tok[(size_t) e];
        groups.back().add(w0 + blob * (size_t) e, (int32_t) src.size(), (int32_t) of.size());
        most = std::max(most, held += (int64_t) of.size());
        for (size_t i = 0; i < of.size(); ++i) {
            rows_of[(size_t) of[i]].push_back((int32_t) src.size());
            src.push_back(of[i]);
            rw.push_back(wt[(size_t) e][i]);
        }
    }
    for (int t = 0; t < CHUNK; ++t) {
        every.push_back(t);
        at.insert(at.end(), rows_of[(size_t) t].begin(), rows_of[(size_t) t].end());
        off.push_back((int32_t) at.size());
    }
    int32_t *const dsrc = put(src), *const dev = put(every), *const doff = put(off), *const dat = put(at);
    float *const drw = put(rw), *const out = room<float>(src.size() * W);
    uint16_t* const h = room<uint16_t>((size_t) most * H);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    using clock = std::chrono::steady_clock;
    const auto since = [](clock::time_point a) { return std::chrono::duration<double, std::milli>(clock::now() - a).count(); };
    const auto middle = [](std::vector<double>& v) { return std::sort(v.begin(), v.end()), v[v.size() / 2]; };
    const auto here = [&] { for (const v70::Group& g : groups) v70::experts(g, x16, dsrc, h, out, st); };   // the same rows, on the main card
    v70::rows_f16(dx, x16, (int64_t) CHUNK * W, st);
    std::vector<double> own;
    for (int i = 0; i < 7; ++i) {
        ck(cudaStreamSynchronize(st), "the main card");
        const auto a = clock::now();
        here();
        ck(cudaStreamSynchronize(st), "the main card");
        own.push_back(since(a));
    }
    cudaMemsetAsync(acc, 0, x.size() * 4, st);
    basalt::kernels::accumulate_rows_csr(acc, out, drw, dev, doff, dat, CHUNK, W, st);
    ck(cudaStreamSynchronize(st), "the main card");
    std::vector<float> want(x.size()), got(x.size());
    ck(cudaMemcpy(want.data(), acc, want.size() * 4, cudaMemcpyDeviceToHost), "want");
    size_t odd = 0;
    for (const float v : want) odd += !(std::fabs(v) < 1e30f);

    PeerShare::Layer L;
    L.gu_type = L.d_type = GGML_TYPE_MXFP4;
    L.v70 = true;
    L.v70_down = half;
    L.relu2_cap = kCap;
    int fails = odd != 0;
    if (odd) std::printf("%zu sums are not numbers\n", odd);
    struct Case { int experts, launch_rows; };
    for (const Case& c : {Case{v70::kMaxExperts, 16384}, Case{40, 4096}, Case{7, 100}}) {   // the first: the expert tier's (ExpertTier::share_dims)
        PeerShare::Dims d;
        d.n_embd = W, d.n_ff = H;
        d.group_bytes = 256;
        d.act_bytes = x.size() * 2;
        d.max_tokens = CHUNK;
        d.max_rows = (int64_t) CHUNK * PICKS;
        d.n_expert = ALL;
        d.launch_experts = c.experts, d.launch_rows = c.launch_rows;
        d.combine = d.acc_fused = d.v70 = d.f16 = true;
        PeerShare share;
        std::string err;
        if (!share.open(0, 1, d, err)) throw std::runtime_error(err);
        size_t diff = 0, values = 0;
        std::vector<double> alone, behind;
        for (const int n : {CHUNK, 2500, 1000, 90, 1, CHUNK, CHUNK, CHUNK, CHUNK, CHUNK, CHUNK})
            for (const int ahead : {1, 2, 0}) {   // the rows leave ahead of the run; ahead, and the main card then has its own job; with the run
                std::vector<PeerShare::Expert> ex((size_t) AWAY);
                int64_t rows = 0;
                for (int e = 0; e < AWAY; ++e) {
                    PeerShare::Expert& q = ex[(size_t) e];
                    q.blob = w1 + blob * (size_t) e;
                    q.on_peer = true;
                    q.tok = tok[(size_t) e].data(), q.w = wt[(size_t) e].data();
                    q.n = (int) (std::lower_bound(tok[(size_t) e].begin(), tok[(size_t) e].end(), n) - tok[(size_t) e].begin());
                    rows += q.n;
                }
                cudaMemsetAsync(dst, 0xFF, x.size() * 4, st);
                ck(cudaStreamSynchronize(st), "before a run");
                const auto a = clock::now();
                if (ahead) share.send_activations(v70::kActType, x16, n, st);
                if (ahead == 2) here();
                if (rows > 0 && (!share.run(L, x16, n, ex, dst, st, err) || !share.join(st, err))) throw std::runtime_error(err);
                ck(cudaStreamSynchronize(st), "the share");
                if (n == CHUNK && ahead) (ahead == 1 ? alone : behind).push_back(since(a));
                if (rows == 0) continue;
                ck(cudaMemcpy(got.data(), dst, got.size() * 4, cudaMemcpyDeviceToHost), "got");
                for (size_t i = 0; i < (size_t) n * W; ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
                for (size_t i = (size_t) n * W; i < got.size(); ++i) diff += got[i] == got[i];   // past the chunk: what was there, a NaN
                values += got.size();
            }
        std::printf("second card, fp16 rows, up to %d experts and %d rows a launch: %s (%zu of %zu values differ)\n", c.experts, c.launch_rows,
                    diff ? "DIFFERS" : "the main card's bits", diff, values);
        std::printf("  a layer of %d tokens, %zu rows there, from its activations to its sums on the main card: %.2f ms alone; %.2f ms with a job of\n"
                    "  %.2f ms queued on the main card before the run (when neither card waits for the other: the longer of the two)\n", CHUNK,
                    src.size(), middle(alone), middle(behind), middle(own));
        std::fflush(stdout);
        fails += diff != 0;
    }
    return fails;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 2) return 77;
    for (int dev = 0; dev < 2; ++dev) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        if (major != 7 || minor >= 5) return 77;
    }
    try {
        const int fails = run() + run_f16();
        std::printf("moe_v70_peer_test: %s\n", fails ? "FAILS" : "OK");
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("moe_v70_peer_test: error: %s\n", e.what());
        return 1;
    }
}
