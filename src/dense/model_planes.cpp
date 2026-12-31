// src/dense/model_planes.cpp - the dense stack's weights in the forms decode windows read: the block drafter's matrices and a
// routed-expert model's dense matrices as planes on the window gemm.
#include "internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/head_index_build.hpp"   // (Lapilli, V100)
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

namespace basalt::dense {

// (Lapilli, V100) A drafter's matrices as ggml NVFP4 blocks, rounded from their Q8_0 once the weights have landed: 36 bytes a
// 64 values against 68, on dense_mmvq's NVFP4 route (the tensor cores from 5 rows), for the drafts' precision only: the model
// verifies every draft, so the output does not change.  As upstream makes its drafters' big products NVFP4 planes on a card
// with FP4 tensor cores.  BASALT_DRAFTER_NVFP4=0 (read once): they stay Q8_0.
class DrafterFp4 {
public:
    explicit DrafterFp4(Model& m) : m_(m) {}
    static bool on() {
        static const bool v = [] {
            const char* e = std::getenv("BASALT_DRAFTER_NVFP4");
            return !(e != nullptr && e[0] == '0' && e[1] == 0);
        }();
        return v;
    }
    /// A matrix prompt chunks never read: in its own bytes.
    bool in_place(Linear& l) {
        if (!takes(l)) return true;
        void* sc = scale();
        if (sc == nullptr) return false;
        const size_t q8 = q8_bytes(l), at = (q8 + 255) / 256 * 256;
        m_.drafter_tmp = std::max(m_.drafter_tmp, at + kernels::nvfp4p::bytes(l.rows, l.cols));
        void* w = const_cast<void*>(l.w);
        const int64_t rows = l.rows, cols = l.cols;
        m_.drafter_steps.push_back([=](void* tmp) {   // its Q8_0 and its planes in the scratch
            if (basalt::core::device_copy(tmp, w, q8, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            void* planes = (uint8_t*) tmp + at;
            kernels::nvfp4p::from_q8(tmp, rows, cols, planes, (float*) sc, nullptr);
            kernels::nvfp4p::to_blocks(planes, rows, cols, w, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;
        });
        l.type = kTypeNvfp4;
        l.scale = (const float*) sc;
        return true;
    }
    /// One they read as Q8_0: a copy.
    bool copy(Linear& l) {
        if (!takes(l)) return true;
        void *sc = scale(), *blocks = nullptr;
        if (sc == nullptr || cudaMalloc(&blocks, kernels::nvfp4p::bytes(l.rows, l.cols)) != cudaSuccess) return false;
        m_.owned.push_back(blocks);
        m_.drafter_tmp = std::max(m_.drafter_tmp, kernels::nvfp4p::bytes(l.rows, l.cols));
        const void* w = l.w;
        const int64_t rows = l.rows, cols = l.cols;
        m_.drafter_steps.push_back([=](void* tmp) {
            kernels::nvfp4p::from_q8(w, rows, cols, tmp, (float*) sc, nullptr);
            kernels::nvfp4p::to_blocks(tmp, rows, cols, blocks, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;
        });
        l.w = blocks;
        l.type = kTypeNvfp4;
        l.scale = (const float*) sc;
        return true;
    }

private:
    static bool takes(const Linear& l) {
        return l.w != nullptr && l.type == kTypeQ8_0 && l.scale == nullptr && l.cols % 512 == 0 && kernels::nvfp4p::fits(l.rows, l.cols);
    }
    static size_t q8_bytes(const Linear& l) { return (size_t) l.rows * (size_t) l.cols / 32 * 34; }
    void* scale() {
        void* sc = nullptr;
        if (cudaMalloc(&sc, 16) != cudaSuccess) return nullptr;
        m_.owned.push_back(sc);
        return sc;
    }
    Model& m_;
};

// The block drafter as decode windows run it, on the window gemm: q, o, gate, up and down rounded to NVFP4 planes in place
// and the convolutions repacked to Q8 planes in place (prompt chunks never read them); k and v (NVFP4) and the feature
// projection (Q8 planes), which prompt chunks read as blocks, get copies.  Then the window gemm's workspace grows to its
// calls if they need more.
bool decode_drafter(Model& m, std::string& err) {
    m.bd_dec = m.w.dflash;
    BlockDrafter& bd = m.bd_dec;
    if (!bd.present || !has_block(m.o.drafter)) return true;
    // (Lapilli, V100) no FP4 / Q8-plane window gemm on this card: the drafter's big matrices as NVFP4 blocks in place, with
    // NVFP4 copies of k and v (which prompt chunks read) so that q, k and v stay one launch; the rest keeps its Q8_0
    if (!fp4_hardware()) {
        if (!DrafterFp4::on()) return true;
        DrafterFp4 f(m);
        for (BlockDrafter::Layer& D : bd.layers) {
            bool ok = true;
            for (Linear* l : {&D.gate, &D.up, &D.down, &D.q, &D.o}) ok = ok && f.in_place(*l);
            for (Linear* l : {&D.k, &D.v}) ok = ok && f.copy(*l);
            if (!ok) {
                err = m.o.arch + ": out of device memory for the block drafter's NVFP4 matrices";
                return false;
            }
        }
        return true;
    }
    // the memory and the new forms now (later sizing sees them); the kernels that make them once the weights have landed
    // (attach_drafter), in this order, through one scratch buffer of the largest matrix
    std::vector<std::function<bool(void*)>>& steps = m.drafter_steps;
    size_t& tmp_bytes = m.drafter_tmp;
    auto q8 = [](const Linear& l) { return l.type == 8 && l.cols % 256 == 0 && l.rows > 0; };
    auto bytes = [](const Linear& l) { return (size_t) l.rows * (size_t) l.cols / 32 * 34; };
    auto in_place = [&](Linear& l) -> bool {
        if (!q8(l)) return true;
        const size_t n = bytes(l);
        tmp_bytes = std::max(tmp_bytes, n);
        void* w = const_cast<void*>(l.w);
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void* tmp) {
            if (basalt::core::device_copy(tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            kernels::wgemm::q8_planes(tmp, rows, cols, w, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;
        });
        l.type = kTypeQ8P;
        return true;
    };
    auto copy = [&](Linear& l) -> bool {
        if (!q8(l)) return true;
        void* p = nullptr;
        if (cudaMalloc(&p, bytes(l)) != cudaSuccess) return false;
        m.owned.push_back(p);
        const void* w = l.w;
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void*) {
            kernels::wgemm::q8_planes(w, rows, cols, p, nullptr);
            return true;
        });
        l.w = p;
        l.type = kTypeQ8P;
        return true;
    };
    // The drafter's big products (gate, up, down, q, o) in NVFP4 planes, rounded from its Q8_0 at load: the drafts' precision
    // only (every draft is verified exactly, so the output does not change); about half the bytes a pass reads.
    auto to_fp4 = [&](Linear& l) -> bool {
        if (!q8(l) || !kernels::nvfp4p::fits(l.rows, l.cols)) return in_place(l);
        const size_t n = bytes(l);
        tmp_bytes = std::max(tmp_bytes, n);
        void* sc = nullptr;
        if (cudaMalloc(&sc, 16) != cudaSuccess) return false;
        m.owned.push_back(sc);
        void* w = const_cast<void*>(l.w);
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void* tmp) {
            if (basalt::core::device_copy(tmp, w, n, cudaMemcpyDeviceToDevice) != cudaSuccess) return false;
            kernels::nvfp4p::from_q8(tmp, rows, cols, w, (float*) sc, nullptr);
            return cudaDeviceSynchronize() == cudaSuccess;
        });
        l.scale = (const float*) sc;
        l.type = kTypeNvfp4Planes;
        return true;
    };
    bool ok = true;
    for (BlockDrafter::Layer& D : bd.layers) {
        for (Linear* l : {&D.gate, &D.up, &D.down, &D.q, &D.o}) ok = ok && to_fp4(*l);
        for (Linear* l : {&D.conv_a, &D.conv_f}) ok = ok && in_place(*l);
        if (kernels::nvfp4p::fits(D.k.rows, D.k.cols) && kernels::nvfp4p::fits(D.v.rows, D.v.cols)) {
            // k and v as NVFP4 copies (prompt chunks read their blocks), so q, k and v stay one call
            for (Linear* l : {&D.k, &D.v}) {
                void* p = nullptr;
                void* sc = nullptr;
                if (!q8(*l) || cudaMalloc(&p, kernels::nvfp4p::bytes(l->rows, l->cols)) != cudaSuccess ||
                    cudaMalloc(&sc, 16) != cudaSuccess) {
                    ok = false;
                    break;
                }
                m.owned.push_back(p);
                m.owned.push_back(sc);
                const void* w = l->w;
                const int rows = l->rows, cols = l->cols;
                steps.push_back([=](void*) {
                    kernels::nvfp4p::from_q8(w, rows, cols, p, (float*) sc, nullptr);
                    return true;
                });
                l->w = p;
                l->scale = (const float*) sc;
                l->type = kTypeNvfp4Planes;
            }
        } else {
            ok = ok && copy(D.k) && copy(D.v);
        }
    }
    for (Linear& l : bd.fc) ok = ok && copy(l);
    if (!ok) {
        err = m.o.arch + ": laying out the block drafter for decode windows failed";
        return false;
    }
    // the workspace for the drafter's calls (each matrix, q + k + v, k + v)
    namespace wg = kernels::wgemm;
    size_t need_p = m.ws.w8.partial_floats, need_t = m.ws.w8.tickets_n;
    auto need = [&](std::initializer_list<const Linear*> ls) {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.n = 0;
        for (const Linear* l : ls) {
            if (l->type != kTypeQ8P && l->type != kTypeNvfp4Planes) return;
            c.fmt = l->type == kTypeQ8P ? wg::Format::Q8 : wg::Format::Nvfp4;
            c.K = l->cols;
            c.m[c.n++].rows = l->rows;
        }
        if (ls.size() == 2 && c.fmt == wg::Format::Nvfp4) c.epi = wg::Epilogue::SwiGLU;   // the FFN pair
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    };
    for (const BlockDrafter::Layer& D : bd.layers) {
        for (const Linear* l : {&D.q, &D.k, &D.v, &D.o, &D.gate, &D.up, &D.down, &D.conv_a, &D.conv_f}) need({l});
        need({&D.q, &D.k, &D.v});
        need({&D.k, &D.v});
        need({&D.gate, &D.up});
    }
    for (const Linear& l : bd.fc) need({&l});
    if (need_p > m.ws.w8.partial_floats || need_t > m.ws.w8.tickets_n) {
        void *p = nullptr, *t = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(need_p, 1) * 4) != cudaSuccess || cudaMalloc(&t, need_t * 4) != cudaSuccess ||
            cudaMemset(t, 0, need_t * 4) != cudaSuccess) {
            err = m.o.arch + ": out of device memory for the drafter's workspace";
            return false;
        }
        m.owned.push_back(p);
        m.owned.push_back(t);
        m.ws.w8.partial = (float*) p;
        m.ws.w8.tickets = (int32_t*) t;
        m.ws.w8.partial_floats = need_p;
        m.ws.w8.tickets_n = need_t;
    }
    return true;
}

// A routed-expert model's dense matrices (Q8_0 blocks, which prompt chunks read through MMQ) as Q8 planes on the window gemm for
// decode windows, which it reads in a fraction of MMQ's time: copies, made once the weights have landed (attach_drafter).  Other
// models read the weights as they are.
// (Lapilli, V100) the MTP drafter reads the NVFP4 copy of its head (v100_mtp_head) unless BASALT_MTP_HEAD_NVFP4=0 (read once).
// Measured on the A3B (the shared bench's eight decode prompts, two alternating rounds): 5.7 to 8.4 % faster on
// every one of them (JSON 318.9 -> 345.8, conversation 190.9 -> 202.4, Chinese 179.4 -> 190.1, French 177.8 -> 189.4 tok/s),
// the same texts.
bool mtp_head_nvfp4_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MTP_HEAD_NVFP4");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    return on;
}
// (Lapilli, V100) The MTP drafter's head as ggml NVFP4 blocks, from the Q8_0 head (the pack's F8 head turned at load): 36
// bytes a 64 values against 68, which each draft step's head reads (a sixth of the A3B's decode on a V100, nvprof), for the
// drafts' precision only: every draft is verified by the Q8_0 head, so the output does not change. Upstream makes the same
// rounding as NVFP4 planes on a card with FP4 tensor cores (decode_planes below); here nvfp4p::from_q8 rounds the Q8_0 head
// (a global scale, UE4M3 scales per 16 values, E2M1 codes) into planes, then nvfp4p::to_blocks lays them out for dense_mmvq's
// route, once the weights have landed (attach_drafter), the planes in a scratch of their own. No room: the drafter keeps
// the Q8_0 head (said once).
// (Lapilli, V100) The MTP drafter's picks from an index of the Q8_0 head (basalt/kernels/head_index.hpp) instead of all its
// rows: the NVFP4 copy below took two thirds of a draft step on the A3B (389 of about 600 us), an index's pick an eighth of
// that, with more of the head's best rows (99.4 % against 97.1 %) and 270 MiB less.  Built once the weights have landed; every
// draft is verified by the head itself, so the output does not change.  BASALT_MTP_INDEX=0 (read once): the NVFP4 copy.
bool mtp_index_on() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MTP_INDEX");
        return !(e != nullptr && e[0] == '0' && e[1] == 0);
    }();
    return on;
}
bool v100_mtp_index(Model& m) {
    const Linear& hd = m.w.head;
    if (!mtp_index_on() || hd.type != kTypeQ8_0 || hd.w == nullptr || mtp_vocab(m) != hd.rows || !kernels::head_index_fits(hd.rows, hd.cols))
        return false;
    const size_t bytes = kernels::head_index_bytes(hd.rows, hd.cols);
    void* mem = nullptr;
    if (cudaMalloc(&mem, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    m.owned.push_back(mem);
    const void* w = hd.w;
    const int64_t rows = hd.rows, cols = hd.cols;
    Model* mp = &m;
    m.drafter_steps.push_back([=](void*) {
        const auto t0 = std::chrono::steady_clock::now();
        std::string why;
        if (!kernels::build_head_index(w, rows, cols, mem, mp->head_ix, why)) {
            basalt::log::warn("basalt dense", "the MTP drafter's index of the head: %s: the drafter reads the whole head", why.c_str());
            return true;
        }
        basalt::log::info("basalt dense", "the MTP drafter picks from an index of the head (%lld rows in %d blocks of tiles, %.0f MiB, "
                          "built in %.1f s)", (long long) rows, mp->head_ix.blocks, (double) bytes / 1048576.0,
                          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        return true;
    });
    return true;
}

void v100_mtp_head(Model& m) {
    if (!has_mtp(m.o.drafter)) return;
    if (v100_mtp_index(m) || !mtp_head_nvfp4_on()) return;
    const Linear& hd = m.w.head;
    const int64_t nv = mtp_vocab(m);
    if (hd.type != kTypeQ8_0 || hd.w == nullptr || !kernels::nvfp4p::fits(nv, hd.cols)) return;
    const size_t bytes = kernels::nvfp4p::bytes(nv, hd.cols);
    void *blocks = nullptr, *sc = nullptr;
    if (cudaMalloc(&blocks, bytes) != cudaSuccess || cudaMalloc(&sc, 16) != cudaSuccess) {
        if (blocks) cudaFree(blocks);
        (void) cudaGetLastError();
        basalt::log::warn("basalt dense", "the MTP drafter's NVFP4 head: no room for %.0f MiB: the drafter reads the Q8_0 head",
                          (double) bytes / 1048576.0);
        return;
    }
    m.owned.push_back(blocks);
    m.owned.push_back(sc);
    m.mtp_head = hd;
    m.mtp_head.w = blocks;
    m.mtp_head.rows = nv;
    m.mtp_head.type = kTypeNvfp4;
    m.mtp_head.scale = (const float*) sc;
    m.mtp_head.row_scales = nullptr;
    const void* w = hd.w;
    const int64_t cols = hd.cols;
    Model* mp = &m;
    m.drafter_steps.push_back([=](void*) {
        void* planes = nullptr;
        if (cudaMalloc(&planes, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            mp->mtp_head = Linear{};   // the drafter reads the Q8_0 head
            basalt::log::warn("basalt dense", "the MTP drafter's NVFP4 head: no room for its %.0f MiB of planes: the drafter "
                              "reads the Q8_0 head", (double) bytes / 1048576.0);
            return true;
        }
        kernels::nvfp4p::from_q8(w, nv, cols, planes, (float*) sc, nullptr);
        kernels::nvfp4p::to_blocks(planes, nv, cols, blocks, nullptr);
        const bool ok = cudaDeviceSynchronize() == cudaSuccess;
        cudaFree(planes);
        if (ok)
            basalt::log::info("basalt dense", "the MTP drafter reads an NVFP4 copy of the head (%lld rows, %.0f MiB)", (long long) nv,
                              (double) bytes / 1048576.0);
        return ok;
    });
}

bool decode_planes(Model& m, std::string& err) {
    if (m.g.moe_experts > 0) {   // each routed-expert layer's blob addresses, for the decode windows' expert plans
        const size_t E = (size_t) m.g.moe_experts, blob = kernels::moe::blob_bytes(m.g.n_embd, m.g.moe_ff);
        auto table = [&](Layer& L) {
            if (!L.experts) return true;
            std::vector<unsigned long long> t(E);
            for (size_t e = 0; e < E; ++e) t[e] = (unsigned long long) (uintptr_t) (L.experts + e * blob);
            void* p = nullptr;
            if (cudaMalloc(&p, E * 8) != cudaSuccess || cudaMemcpy(p, t.data(), E * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
                if (p) cudaFree(p);
                return false;
            }
            m.owned.push_back(p);
            L.expert_blobs = (const unsigned long long*) p;
            return true;
        };
        bool ok = true;
        for (Layer& L : m.w.layers) ok = ok && table(L);
        if (m.w.mtp.present) ok = ok && table(m.w.mtp.layer);
        if (!ok) {
            err = m.o.arch + ": out of device memory for the experts' tables";
            return false;
        }
    }
    m.wd = m.w;
    // (Lapilli, V100) the window gemm's Q8 planes stop at once on a card without FP4 / FP8 tensor cores (window_gemm_parity
    // skips there): decode windows read the Q8_0 blocks themselves, on dense_mmvq's dp4a route as the 27B's do; the MTP
    // drafter's picks may come from an index of the head, or from an NVFP4 copy of it (v100_mtp_head)
    if (!fp4_hardware()) {
        v100_mtp_head(m);
        // a dense model's MTP layer: its big matrices as NVFP4 blocks in place, copies of those prompt chunks read
        if (has_mtp(m.o.drafter) && m.g.moe_experts <= 0 && DrafterFp4::on()) {
            DrafterFp4 f(m);
            Layer& L = m.wd.mtp.layer;
            bool ok = true;
            for (Linear* l : {&L.gate, &L.up, &L.down, &L.q, &L.o}) ok = ok && f.in_place(*l);
            for (Linear* l : {&m.wd.mtp.fc, &L.k, &L.v}) ok = ok && f.copy(*l);
            if (!ok) {
                err = m.o.arch + ": out of device memory for the MTP layer's NVFP4 matrices";
                return false;
            }
        }
        return true;
    }
    if (m.g.moe_experts <= 0) return true;
    namespace wg = kernels::wgemm;
    std::vector<std::function<bool(void*)>>& steps = m.drafter_steps;
    bool ok = true;
    auto conv = [&](Linear& l) {
        const size_t n = l.w ? (size_t) q8_planes_bytes(l.type, l.rows, l.cols) : 0;
        if (n == 0) return;
        void* p = nullptr;
        if (cudaMalloc(&p, n) != cudaSuccess) {
            ok = false;
            return;
        }
        m.owned.push_back(p);
        const void* w = l.w;
        const int rows = l.rows, cols = l.cols;
        steps.push_back([=](void*) {
            kernels::wgemm::q8_planes(w, rows, cols, p, nullptr);
            return true;
        });
        l.w = p;
        l.type = kTypeQ8P;
    };
    auto layer = [&](Layer& L) {
        for (Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) conv(*l);
    };
    for (Layer& L : m.wd.layers) layer(L);
    if (has_mtp(m.o.drafter)) {
        conv(m.wd.mtp.fc);
        layer(m.wd.mtp.layer);
        // the drafter's head rows from the F8 head as NVFP4 planes: the drafts' precision only (every draft is verified
        // exactly, so the output does not change); a bit over half the bytes each draft step's head reads
        const Linear& hd = m.w.head;
        const int64_t nv = mtp_vocab(m);
        if (hd.type == kTypeF8 && hd.row_scales && nv < m.g.n_vocab && kernels::nvfp4p::fits(nv, hd.cols)) {
            void *p = nullptr, *sc = nullptr;
            if (cudaMalloc(&p, kernels::nvfp4p::bytes(nv, hd.cols)) != cudaSuccess || cudaMalloc(&sc, 16) != cudaSuccess) {
                if (p) cudaFree(p);
                err = m.o.arch + ": out of device memory for the drafter's head";
                return false;
            }
            m.owned.push_back(p);
            m.owned.push_back(sc);
            const void* w = hd.w;
            const float* rs = hd.row_scales;
            const int64_t cols = hd.cols;
            steps.push_back([=](void*) {
                kernels::nvfp4p::from_f8(w, rs, nv, cols, p, (float*) sc, nullptr);
                return true;
            });
            m.mtp_head = hd;
            m.mtp_head.w = p;
            m.mtp_head.rows = nv;
            m.mtp_head.type = kTypeNvfp4Planes;
            m.mtp_head.scale = (const float*) sc;
            m.mtp_head.row_scales = nullptr;
        }
    }
    // the window gemm's workspace for these calls (each matrix alone and the groups a layer runs together)
    size_t need_p = m.ws.w8.partial_floats, need_t = m.ws.w8.tickets_n;
    auto need = [&](std::initializer_list<const Linear*> ls) {
        wg::Call c;
        c.fmt = wg::Format::Q8;
        c.n = 0;
        for (const Linear* l : ls) {
            if (l->type != kTypeQ8P) return;
            c.K = l->cols;
            c.m[c.n++].rows = l->rows;
        }
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    };
    auto needs = [&](const Layer& L) {
        for (const Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) need({l});
        need({&L.qkv, &L.z});
        need({&L.q, &L.k, &L.v});
        need({&L.gate, &L.up});
    };
    for (const Layer& L : m.wd.layers) needs(L);
    if (has_mtp(m.o.drafter)) {
        need({&m.wd.mtp.fc});
        needs(m.wd.mtp.layer);
    }
    if (m.mtp_head.w) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = m.mtp_head.cols;
        c.m[0].rows = m.mtp_head.rows;
        size_t p, t;
        wg::workspace_need(c, p, t);
        need_p = std::max(need_p, p);
        need_t = std::max(need_t, t);
    }
    if (need_p > m.ws.w8.partial_floats || need_t > m.ws.w8.tickets_n) {
        void *p = nullptr, *t = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(need_p, 1) * 4) != cudaSuccess || cudaMalloc(&t, need_t * 4) != cudaSuccess ||
            cudaMemset(t, 0, need_t * 4) != cudaSuccess) {
            err = m.o.arch + ": out of device memory for the decode windows' workspace";
            return false;
        }
        m.owned.push_back(p);
        m.owned.push_back(t);
        m.ws.w8.partial = (float*) p;
        m.ws.w8.tickets = (int32_t*) t;
        m.ws.w8.partial_floats = need_p;
        m.ws.w8.tickets_n = need_t;
    }
    if (!ok) err = m.o.arch + ": out of device memory for the decode windows' Q8 planes";
    return ok;
}

}  // namespace basalt::dense
