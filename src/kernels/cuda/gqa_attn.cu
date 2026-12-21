// src/kernels/cuda/gqa_attn.cu - see include/basalt/kernels/gqa_attn.hpp.
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/dense_decode.cuh"
#include "basalt/kernels/mma884.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include "basalt/log.hpp"
#include "basalt/kernels/volta_card.hpp"
#include "basalt/kernels/volta_compat.cuh"


// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "gqa_common.cuh"
#include "gqa_decode.cuh"
#include "gqa_mma.cuh"
#include "gqa_decode_mma.cuh"
#include "gqa_prompt_common.cuh"
#include "gqa_prompt_f16.cuh"
#include "gqa_prompt_i8.cuh"

namespace basalt::kernels {

void kv4_to_int8(const KvInt8& f4, const KvInt8& out, int64_t cells, int n_kv, void* stream) {
    const int64_t groups = cells * n_kv * (HD / 16);
    if (groups <= 0) return;
    kv4_to_int8_kernel<<<(unsigned) ((groups + 255) / 256), 256, 0, (cudaStream_t) stream>>>(f4, out, groups, n_kv);
    check("kv4_to_int8");
}

size_t gqa_decode_scratch_floats(int64_t max_cells, int T, int n_head, int head_dim) {
    const int64_t chunks = (max_cells + CHUNK - 1) / CHUNK + 1;
    return (size_t) T * n_head * decode_splits(chunks) * (head_dim + 2);
}

void gqa_set_decode_variant(int v) { g_decode_variant = v; }
void gqa_set_prompt_wmma(int v) { g_prompt_wmma = v; }

bool gqa_wmma_layout_ok() {
    float* d = nullptr;
    if (cudaMalloc(&d, 256 * 4) != cudaSuccess) return false;
    wmma_acc_layout_kernel<<<1, 32>>>(d);
    float h[256];
    const bool copied = cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost) == cudaSuccess;
    cudaFree(d);
    if (!copied) return false;
    for (int lane = 0; lane < 32; ++lane)
        for (int e = 0; e < 8; ++e) {   // decode_wmma3_kernel's rows: r0 for elements 0, 1, 4, 5 and r0 + 2 for 2, 3, 6, 7
            const int r0 = (lane & 1) + 8 * ((lane >> 2) & 1) + 4 * ((lane >> 4) & 1);
            if ((int) h[lane * 8 + e] / 16 != r0 + ((e & 2) ? 2 : 0)) return false;
        }
    return true;
}

void gqa_decode_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv,
                     int64_t pos0, int T, float* scratch, int64_t max_cells, float* out, void* stream,
                     const int32_t* pos_dev, KvInt8 q8, const float* gate_q, uint16_t* gated16, KvFar far_kv,
                     const uint32_t* tree_mask) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX || pos0 + T > max_cells) {
        basalt::log::error("basalt", "gqa_decode_attn: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = pos0;
    r.cap = max_cells;
    r.pos_dev = pos_dev;
    r.tree_mask = tree_mask;
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    launch_window<256>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8, gate_q, gated16,
                       far_kv);
}

void gqa_decode_attn_segs(const float* q, int n_head, int n_kv, const GqaSeg* segs, int n_seg, float* scratch,
                          int64_t max_cells, float* out, void* stream, const float* gate_q, uint16_t* gated16) {
    if (n_seg < 1 || n_seg > kMaxSegs || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX) {
        basalt::log::error("basalt", "gqa_decode_attn_segs: invalid arguments");
        std::exit(1);
    }
    DecSegs d;
    d.n = n_seg;
    for (int k = 0; k < n_seg; ++k) {
        const GqaSeg& g = segs[k];
        if (g.T < 1 || g.pos0 + g.T > max_cells || d.row0[k] + g.T > kGqaMaxWindow) {
            basalt::log::error("basalt", "gqa_decode_attn_segs: invalid segment");
            std::exit(1);
        }
        d.row0[k + 1] = d.row0[k] + g.T;
        d.kc[k] = (const __half*) g.k_cache;
        d.vc[k] = (const __half*) g.v_cache;
        d.q8[k] = g.q8;
        d.far_kv[k] = g.far_kv;
        d.r[k].pos0 = g.pos0;
        d.r[k].cap = max_cells;
        d.r[k].pos_dev = g.pos_dev;
        d.r[k].tree_mask = g.tree_mask;
    }
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    launch_segs<256>(q, n_head, n_kv, d, scratch, n_chunks, out, (cudaStream_t) stream, gate_q, gated16);
}

AttnBatchShape attn_batch_shape(const AttnBatchMeta& meta, const AttnSegKv* kv, int kv_stride, int layers) {
    AttnBatchShape s{true, false, false, false};
    for (int k = 0; k < meta.n; ++k) {
        s.paired = s.paired && (meta.tile0[k + 1] - meta.tile0[k]) % 2 == 0;
        s.trees = s.trees || meta.tree_mask[k] != nullptr;
        for (int l = 0; l < layers; ++l) {
            const AttnSegKv& c = kv[(size_t) k * (size_t) kv_stride + (size_t) l];
            s.pool = s.pool || c.q8.cs != 0 || c.far_kv.q8.cs != 0;
            s.k8v5 = s.k8v5 || c.q8.k8v5;
        }
    }
    return s;
}

int gqa_decode_segs_dev_ntl(int tiles1, int tiles2, int64_t max_cells, bool i8, bool f4) {
    // Two-tile CTAs pay extra per-CTA work, so only switch when NTL=2 cuts total batch tiles by more than a quarter
    // (4 * tiles2 < 3 * tiles1: always true for a single wide segment, while keeping narrow-dominated mixed batches on NTL=1).
    if (tiles1 < 1 || tiles2 < 1 || 4 * tiles2 >= 3 * tiles1 || max_cells < 1) return 1;
    if (basalt::volta::card()) return 1;   // (Lapilli) the V100's kernels pair 16-row tiles themselves (AttnBatchShape::paired)
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    const int gx = decode_splits(n_chunks);
    if (n_chunks < 4 * gx) return 1;
    constexpr size_t smem2 = decode_mma_dyn_smem<256, 2>();
    bool ok = false;
    if (i8 && f4) ok = ensure_decode_dyn_smem<256, true, true, DevDecSegs>(smem2);
    else if (i8) ok = ensure_decode_dyn_smem<256, true, false, DevDecSegs>(smem2);
    else ok = ensure_decode_dyn_smem<256, false, false, DevDecSegs>(smem2);
    return ok ? 2 : 1;
}

void gqa_decode_attn_segs_dev(const float* q, int n_head, int n_kv, int rows, int total_tiles, const AttnBatchMeta* meta,
                              const AttnSegKv* kv, int kv_stride, bool i8, bool f4, const AttnBatchShape& shape, float* scratch,
                              int64_t max_cells, float* out, void* stream, const float* gate_q, uint16_t* gated16, int ntl) {
    if (rows < 1 || rows > kGqaMaxWindow || total_tiles < 1 || !meta || !kv || kv_stride < 1 || n_kv < 1 ||
        n_head % n_kv || n_head / n_kv > GMAX || max_cells < 1 || (ntl != 1 && ntl != 2) ||
        (volta_decode() && ((uintptr_t) q & 15) != 0)) {   // (Lapilli) its only V100 kernel reads the queries four at a time
        basalt::log::error("basalt", "gqa_decode_attn_segs_dev: invalid arguments");
        std::exit(1);
    }
    const int n_chunks = (int) ((max_cells + CHUNK - 1) / CHUNK);
    const int gx = decode_splits(n_chunks);
    const float scale = 1.4426950408889634f / sqrtf(256.0f);
    const DevDecSegs segs{meta, kv, kv_stride, max_cells};
    const dim3 grid((unsigned) gx, (unsigned) n_kv, (unsigned) total_tiles);
    const cudaStream_t s = (cudaStream_t) stream;
    constexpr size_t smem2 = decode_mma_dyn_smem<256, 2>();
    if (ntl == 2) {
        const bool ok = (i8 && f4) ? ensure_decode_dyn_smem<256, true, true, DevDecSegs>(smem2)
                        : i8       ? ensure_decode_dyn_smem<256, true, false, DevDecSegs>(smem2)
                                   : ensure_decode_dyn_smem<256, false, false, DevDecSegs>(smem2);
        if (!ok) {
            basalt::log::error("basalt", "gqa_decode_attn_segs_dev: NTL=2 dynamic shared-memory opt-in failed");
            std::exit(1);
        }
    }
    const size_t dyn_smem = ntl == 2 ? smem2 : 0;
    const auto run = [&](auto kernel) {
        launch_pdl(kernel, grid, dim3(128), dyn_smem, s, q, n_head, n_kv, segs, n_chunks, scale, scratch);
    };
    if (volta_decode() && !f4 && !shape.k8v5 && !shape.trees) {   // (Lapilli) as launch_segs: the V100's own kernel, two tiles a block where they pair
        if (shape.paired) {
            const dim3 pairs((unsigned) gx, (unsigned) n_kv, (unsigned) total_tiles / 2);
            const auto two = [&](auto kernel) { launch_pdl(kernel, pairs, dim3(256), 0, s, q, n_head, n_kv, segs, n_chunks, scale, scratch); };
            if (shape.pool) two(decode_wmma3_kernel<256, 2, true, DevDecSegs>);
            else two(decode_wmma3_kernel<256, 2, false, DevDecSegs>);
        } else if (shape.pool) run(decode_wmma3_kernel<256, 1, true, DevDecSegs>);
        else run(decode_wmma3_kernel<256, 1, false, DevDecSegs>);
    } else if (ntl == 2) {
        if (i8 && f4) run(decode_mma_kernel<256, true, true, 2, DevDecSegs>);
        else if (i8) run(decode_mma_kernel<256, true, false, 2, DevDecSegs>);
        else run(decode_mma_kernel<256, false, false, 2, DevDecSegs>);
    } else {
        if (i8 && f4) run(decode_mma_kernel<256, true, true, 1, DevDecSegs>);
        else if (i8) run(decode_mma_kernel<256, true, false, 1, DevDecSegs>);
        else run(decode_mma_kernel<256, false, false, 1, DevDecSegs>);
    }
    check("gqa decode attention dev");
    launch_pdl(decode_merge_kernel<256, DevDecSegs>, dim3((unsigned) n_head, (unsigned) rows), dim3(256), 0, s,
               (const float*) scratch, n_head, gx, out, gate_q, gated16, segs);
    check("gqa decode attention/merge dev");
}

void gqa_window_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv, int head_dim,
                     int64_t pos0, int T, int64_t hi, int64_t window, int64_t cap, float* scratch, int64_t scratch_cells,
                     float* out, void* stream, bool block, KvInt8 q8, int64_t min_pos) {
    if (T < 1 || T > kGqaMaxWindow || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX || window <= 0 ||
        (head_dim != 128 && head_dim != 256) || pos0 < 0 || cap <= 0 || hi < pos0 + T || min_pos < 0 || min_pos > pos0 ||
        q8.fp4) {
        basalt::log::error("basalt", "gqa_window_attn: invalid arguments");
        std::exit(1);
    }
    Range r;
    r.pos0 = pos0;
    r.hi = hi;
    r.window = window;
    r.cap = cap;
    r.min_pos = min_pos;
    r.causal = 0;
    r.block = block ? 1 : 0;
    const int64_t lo = std::max<int64_t>(min_pos, pos0 - window + 1);
    r.base = (int) (lo / CHUNK);
    const int used = (int) ((hi + CHUNK - 1) / CHUNK) - r.base;
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    if (used > n_chunks) {
        basalt::log::error("basalt", "gqa_window_attn: the window passes its scratch");
        std::exit(1);
    }
    if (head_dim == 128) launch_window<128>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8);
    else launch_window<256>(q, k_cache, v_cache, n_head, n_kv, r, T, scratch, n_chunks, out, (cudaStream_t) stream, q8);
}

void gqa_window_attn_segs(const float* q, int n_head, int n_kv, int head_dim, const GqaWindowSeg* segs, int n_seg,
                          float* scratch, int64_t scratch_cells, float* out, void* stream, bool wide, uint16_t* out16) {
    if (n_seg < 1 || n_seg > kMaxSegs || n_kv < 1 || n_head % n_kv || n_head / n_kv > GMAX ||
        (head_dim != 128 && head_dim != 256)) {
        basalt::log::error("basalt", "gqa_window_attn_segs: invalid arguments");
        std::exit(1);
    }
    const int n_chunks = (int) ((scratch_cells + CHUNK - 1) / CHUNK) + 1;
    DecSegs d;
    d.n = n_seg;
    for (int k = 0; k < n_seg; ++k) {
        const GqaWindowSeg& g = segs[k];
        if (g.T < 1 || g.window <= 0 || g.pos0 < 0 || g.cap <= 0 || g.hi < g.pos0 + g.T || g.min_pos < 0 ||
            g.min_pos > g.pos0 || g.q8.fp4 || (g.q8.k != nullptr) != (segs[0].q8.k != nullptr)) {
            basalt::log::error("basalt", "gqa_window_attn_segs: invalid segment");
            std::exit(1);
        }
        d.row0[k + 1] = d.row0[k] + g.T;
        d.kc[k] = (const __half*) g.k_cache;
        d.vc[k] = (const __half*) g.v_cache;
        d.q8[k] = g.q8;
        Range& r = d.r[k];
        r.pos0 = g.pos0;
        r.hi = g.pos_dev ? g.T : g.hi;
        r.window = g.window;
        r.cap = g.cap;
        r.min_pos = g.min_pos;
        r.causal = g.causal ? 1 : 0;
        r.block = g.block && !g.causal ? 1 : 0;
        r.pos_dev = g.pos_dev;
        // pos_dev: kernels derive the chunk base on-device from row 0's window start; the baked 0 is a placeholder.
        const int64_t lo = g.pos_dev ? 0 : std::max<int64_t>(g.min_pos, g.pos0 - g.window + 1);
        r.base = (int) (lo / CHUNK);
        const int used = g.pos_dev ? n_chunks : (int) ((g.hi + CHUNK - 1) / CHUNK) - r.base;
        if (used > n_chunks) {
            basalt::log::error("basalt", "gqa_window_attn_segs: the window passes its scratch");
            std::exit(1);
        }
    }
    const cudaStream_t s = (cudaStream_t) stream;
    if (head_dim == 128) launch_segs<128>(q, n_head, n_kv, d, scratch, n_chunks, out, s, nullptr, out16, wide);
    else launch_segs<256>(q, n_head, n_kv, d, scratch, n_chunks, out, s, nullptr, out16, wide);
}

void gqa_prompt_plan_device(int device) { plan_device.store(device, std::memory_order_relaxed); }

void gqa_warmup() {
    if (basalt::volta::card()) return;   // (Lapilli) a V100 launches none of them (gqa_decode_segs_dev_ntl)
    constexpr size_t smem2 = decode_mma_dyn_smem<256, 2>();
    (void) ensure_decode_dyn_smem<256, false, false, DecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, false, DecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, true, DecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, false, false, DevDecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, false, DevDecSegs>(smem2);
    (void) ensure_decode_dyn_smem<256, true, true, DevDecSegs>(smem2);
}

size_t gqa_prompt_split_floats(int64_t T, int n_head, int splits) {
    return (size_t) splits * T * n_head * (HD + 2);   // the splits' rows, then their (max, sum) pairs
}

namespace {
// the runs of cell tiles a chunk's blocks are cut into on prompt_wmma8_kernel: as many as leave the card's SMs the least to do
// (a chunk of some hundred rows has fewer blocks than the card has SMs, each with the whole cache to go through)
int plan_prompt_w8(int n_head, int n_kv, int64_t T, int64_t cells, size_t split_floats) {
    int dev = plan_device.load(std::memory_order_relaxed), sms = 0;
    if (dev < 0) cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    sms = std::max(sms, 1);
    constexpr int kMost = 64, kFewest = 8;        // splits, and the tiles of one
    constexpr double kStart = 4.0;                // a block's queries and output rows, in tiles
    constexpr double kMerge = 4e-4;               // a row of one split merged, in tiles of the card's time
    const int pb = W8ROWS / (n_head / n_kv);
    const int64_t blocks = (T + pb - 1) / pb * n_kv, tiles = (cells + WBN - 1) / WBN;
    const auto waves = [&](int64_t n) { return (double) ((n + sms - 1) / sms); };
    int best = 1;
    double least = waves(blocks) * ((double) tiles + kStart);
    for (int s = 2; s <= kMost; ++s) {
        if (gqa_prompt_split_floats(T, n_head, s) > split_floats || tiles / s < kFewest) break;
        const double t = waves(blocks * s) * ((double) ((tiles + s - 1) / s) + kStart) + kMerge * (double) (T * n_head * s);
        if (t < 0.98 * least) {
            best = s;
            least = t;
        }
    }
    return best;
}

template <bool I8, bool SPLIT, bool POOL>
void launch_w8(dim3 grid, const float* q, const __half* kc, const __half* vc, KvInt8 q8, int n_head, int n_kv, int64_t pos0, int64_t T, float* out,
               KvFar far_kv, float2* stats, cudaStream_t st) {
    static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
    const int dev = opt_in_device();
    if (!raised[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_wmma8_kernel<I8, SPLIT, POOL>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PromptSmemW8)) != cudaSuccess) {
            basalt::log::error("basalt", "gqa_prompt_attn: shared-memory opt-in failed (tensor cores)");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    prompt_wmma8_kernel<I8, SPLIT, POOL><<<grid, W8NTH, sizeof(PromptSmemW8), st>>>(q, kc, vc, q8, n_head, n_kv, pos0, T, out, far_kv, stats);
}

void launch_prompt_wmma8(const float* q, const __half* kc, const __half* vc, KvInt8 q8, int n_head, int n_kv, int64_t pos0, int64_t T, float* out,
                         cudaStream_t st, float* scratch, size_t split_floats, KvFar far_kv) {
    const int pb = W8ROWS / (n_head / n_kv);
    const int splits = plan_prompt_w8(n_head, n_kv, T, pos0 + T, scratch ? split_floats : 0);
    const dim3 grid((unsigned) ((T + pb - 1) / pb), (unsigned) n_kv, (unsigned) splits);
    const bool i8 = q8.k != nullptr;
    const bool pool = q8.cs != 0 || far_kv.q8.cs != 0;   // (Lapilli, v0.13) the KV pool's strides: their own kernels
    if (splits == 1) {
        if (i8) (pool ? launch_w8<true, false, true> : launch_w8<true, false, false>)(grid, q, kc, vc, q8, n_head, n_kv, pos0, T, out, far_kv, nullptr, st);
        else (pool ? launch_w8<false, false, true> : launch_w8<false, false, false>)(grid, q, kc, vc, q8, n_head, n_kv, pos0, T, out, far_kv, nullptr, st);
        check("gqa_prompt_attn (tensor cores)");
        return;
    }
    float2* stats = reinterpret_cast<float2*>(scratch + (size_t) splits * T * n_head * HD);
    if (i8) (pool ? launch_w8<true, true, true> : launch_w8<true, true, false>)(grid, q, kc, vc, q8, n_head, n_kv, pos0, T, scratch, far_kv, stats, st);
    else (pool ? launch_w8<false, true, true> : launch_w8<false, true, false>)(grid, q, kc, vc, q8, n_head, n_kv, pos0, T, scratch, far_kv, stats, st);
    check("gqa_prompt_attn (tensor cores)");
    prompt_wmma8_merge_kernel<<<dim3((unsigned) T, (unsigned) n_head), HD, 0, st>>>(scratch, stats, n_head, T, splits, out);
    check("gqa_prompt_attn (tensor cores, merge)");
}
}  // namespace

void gqa_prompt_attn_bf16(const uint16_t* q, int n_head, int n_kv, int64_t pos0, int64_t T, uint16_t* out, void* stream,
                          KvInt8 q8, float* split_scratch, size_t split_floats, KvFar far_kv) {
    if (T <= 0) return;
    if (!q8.k || q8.fp4 || n_kv < 1 || n_head % n_kv || pos0 + T > INT32_MAX) {
        basalt::log::error("basalt", "gqa_prompt_attn_bf16: an int8 cache and a supported head layout");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    const __nv_bfloat16* qb = reinterpret_cast<const __nv_bfloat16*>(q);
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(out);
    if (q8.k8v5) {
        launch_prompt_k8v5(qb, q8, n_head, n_kv, pos0, T, ob, st);
        return;
    }
    const I8Plan p = plan_prompt_i8(n_head, T, pos0 + T, split_scratch ? split_floats : 0);
    if (p.warps == 4) launch_prompt_i8<4, false>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, 1, nullptr, st, far_kv);
    else if (p.splits == 1) launch_prompt_i8<8, false>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, 1, nullptr, st, far_kv);
    else launch_prompt_i8<8, true>(qb, n_head, n_kv, (int) pos0, (int) T, ob, q8, p.splits, split_scratch, st, far_kv);
    check("gqa_prompt_attn_bf16");
}

void gqa_prompt_attn(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int n_head, int n_kv,
                     int64_t pos0, int64_t T, float* out, void* stream, KvInt8 q8, float* split_scratch, size_t split_floats,
                     KvFar far_kv) {
    if (T <= 0) return;
    if (n_kv < 1 || n_head % n_kv || (!q8.k && PROWS % (n_head / n_kv)) || pos0 + T > INT32_MAX || q8.fp4) {
        basalt::log::error("basalt", "gqa_prompt_attn: unsupported head layout or cell count (an NVFP4 cache: kv4_to_int8 first)");
        std::exit(1);
    }
    const cudaStream_t st = (cudaStream_t) stream;
    if (!q8.k8v5 && prompt_wmma_on() && g_prompt_wmma != 3 && n_head / n_kv <= W8ROWS) {   // Volta's tensor cores, the fp16 and int8 caches (not K8V5)
        launch_prompt_wmma8(q, (const __half*) k_cache, (const __half*) v_cache, q8, n_head, n_kv, pos0, T, out, st, split_scratch, split_floats, far_kv);
        return;
    }
    if (!q8.k8v5 && prompt_wmma_on() && WROWS % (n_head / n_kv) == 0) {   // the six-warp kernel (the parity test's reference)
        static std::atomic<bool> raised_w[64];
        const int dev = opt_in_device();
        // (Lapilli, v0.13) the KV pool's strides: their own kernel; both opted in at once
        const bool pool = q8.cs != 0 || far_kv.q8.cs != 0;
        if (!raised_w[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(prompt_wmma_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PromptSmemW)) !=
                    cudaSuccess ||
                cudaFuncSetAttribute(prompt_wmma_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PromptSmemW)) !=
                    cudaSuccess) {
                basalt::log::error("basalt", "gqa_prompt_attn: shared-memory opt-in failed (tensor cores)");
                std::exit(1);
            }
            raised_w[dev].store(true, std::memory_order_release);
        }
        const int pb = WROWS / (n_head / n_kv);
        const dim3 grid((unsigned) ((T + pb - 1) / pb), (unsigned) n_kv);
        (pool ? prompt_wmma_kernel<true> : prompt_wmma_kernel<false>)<<<grid, WNW * 32, sizeof(PromptSmemW), st>>>(
            q, (const __half*) k_cache, (const __half*) v_cache, q8, n_head, n_kv, pos0, T, out, far_kv);
        check("gqa_prompt_attn (tensor cores)");
        return;
    }
    if (q8.k8v5) {
        launch_prompt_k8v5(q, q8, n_head, n_kv, pos0, T, out, st);
    } else if (q8.k) {
        const I8Plan p = plan_prompt_i8(n_head, T, pos0 + T, split_scratch ? split_floats : 0);
        if (p.warps == 4) launch_prompt_i8<4, false>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, 1, nullptr, st, far_kv);
        else if (p.splits == 1) launch_prompt_i8<8, false>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, 1, nullptr, st, far_kv);
        else launch_prompt_i8<8, true>(q, n_head, n_kv, (int) pos0, (int) T, out, q8, p.splits, split_scratch, st, far_kv);
    } else {
        static std::atomic<bool> raised[64];   // the shared-memory opt-in is per device
        const int dev = opt_in_device();
        if (!raised[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(prompt_f16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sizeof(PromptSmem16)) !=
                cudaSuccess) {
                basalt::log::error("basalt", "gqa_prompt_attn: shared-memory opt-in failed");
                std::exit(1);
            }
            raised[dev].store(true, std::memory_order_release);
        }
        const int pb = PROWS / (n_head / n_kv);
        const dim3 grid((unsigned) ((T + pb - 1) / pb), (unsigned) n_kv);
        prompt_f16_kernel<<<grid, PNW * 32, sizeof(PromptSmem16), st>>>(q, (const __half*) k_cache, (const __half*) v_cache,
                                                                         n_head, n_kv, pos0, T, out, far_kv, q8.cs);
    }
    check("gqa_prompt_attn");
}

void kv8_rotate_rows(float* x, int64_t rows, void* stream) {
    rotate_rows(x, rows, (cudaStream_t) stream);
}
void kv8_rotate_rows(uint16_t* x, int64_t rows, void* stream) {
    rotate_rows(reinterpret_cast<__nv_bfloat16*>(x), rows, (cudaStream_t) stream);
}


}  // namespace basalt::kernels
