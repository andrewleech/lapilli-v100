// src/models/inkling2/kernels/attn_mma_split.cuh - the INT8 MMA slice reader of attn.cu: the tile staging and
// expansion, the slice kernel that streams one tile of keys at a time, and the combine of a row's slices.
#pragma once

#include "attn_common.cuh"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::inkling2 {
namespace {

// A split streams one tile of keys at a time. Q and the running numerator stay live across tiles.
constexpr int kMmaRows = 16;
constexpr int kMmaLd = kHeadDim + 8;
constexpr int kMmaPanel = kHeadDim / kWarps;
constexpr float kMmaProbabilityScale = 0x1p15f;

struct MmaVTile {
    __half row[kTile][kMmaLd];
};

struct MmaRawTile {
    uint4 code[2][kTile][kHeadDim / 16];
    uint32_t scale[2][kTile];
};

__device__ __forceinline__ void mma_copy16(void* dst, const void* src, bool valid) {
    basalt::volta::cp_async_cg16(attn_mma::smem_u32(dst), src, valid ? 16 : 0);
}

__device__ __forceinline__ void mma_prefetch(MmaRawTile& raw, const uint8_t* kc, const uint8_t* vc,
                                            int tile, int hi, int g, int64_t cap, int tid) {
    constexpr int pieces = kHeadDim / 16;
    constexpr int keys_per_pass = kWarps * 32 / pieces;
    const int piece = tid % pieces;
    if (tile < hi) {
        const bool whole = tile + kTile <= hi;
        const bool unwrapped = hi <= cap;
#pragma unroll
        for (int j = tid / pieces; j < kTile; j += keys_per_pass) {
            const int key = tile + j;
            const bool valid = whole || key < hi;
            const int64_t cell = !valid ? 0 : unwrapped ? key : key % cap;
            const size_t offset = ((size_t) cell * kKvHeads + g) * kKvInt8RowBytes;
            mma_copy16(&raw.code[0][j][piece], kc + offset + 16 * piece, valid);
            mma_copy16(&raw.code[1][j][piece], vc + offset + 16 * piece, valid);
            if (piece == 0) {
                const auto copy_scale = [valid](uint32_t* dst, const uint8_t* src) {
                    basalt::volta::cp_async_ca<4>(attn_mma::smem_u32(dst), src, valid ? 4 : 0);
                };
                copy_scale(&raw.scale[0][j], kc + offset + kHeadDim);
                copy_scale(&raw.scale[1][j], vc + offset + kHeadDim);
            }
        }
    }
    basalt::volta::cp_async_commit();
}

__device__ __forceinline__ void mma_wait(int outstanding) {
    if (outstanding == 2) basalt::volta::cp_async_wait<2>();
    else if (outstanding == 1) basalt::volta::cp_async_wait<1>();
    else basalt::volta::cp_async_wait<0>();
}

constexpr int kMmaPieces = kHeadDim / 16;
constexpr int kMmaKeysPerPass = kWarps * 32 / kMmaPieces;
constexpr int kMmaPasses = kTile / kMmaKeysPerPass;
static_assert(kTile % kMmaKeysPerPass == 0);

__device__ __forceinline__ void mma_store_halves(__half* dst, const uint32_t (&halves)[8]) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(halves[0], halves[1], halves[2], halves[3]);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(halves[4], halves[5], halves[6], halves[7]);
}

__device__ __forceinline__ void mma_store_key_piece(uint4 code, uint32_t scales, __half* dst, __half2& ksc, int piece) {
    uint32_t halves[8];
    unpack16_int8_h2<false>(code, __half2{}, halves);
    mma_store_halves(dst, halves);
    if (piece == 0) ksc = *reinterpret_cast<const __half2*>(&scales);
}

__device__ __forceinline__ void mma_store_value_piece(uint4 code, unsigned scales, __half* dst, int piece) {
    scales = __shfl_sync(0xffffffffu, scales, 0, kMmaPieces);
    const __half scale = __ushort_as_half((uint16_t) (scales >> (16 * (piece / 4))));
    uint32_t halves[8];
    unpack16_int8_h2(code, __half2half2(scale), halves);
    mma_store_halves(dst, halves);
}

__device__ __forceinline__ void mma_expand(const MmaRawTile& raw, __half (&k)[kTile][kMmaLd], __half2 (&ksc)[kTile],
                                           MmaVTile& v, int tid) {
    const int piece = tid % kMmaPieces;
#pragma unroll
    for (int j = tid / kMmaPieces; j < kTile; j += kMmaKeysPerPass) {
        const uint32_t key_scales = piece == 0 ? raw.scale[0][j] : 0u;
        const uint32_t value_scales = piece == 0 ? raw.scale[1][j] : 0u;
        mma_store_key_piece(raw.code[0][j][piece], key_scales, &k[j][piece * 16], ksc[j], piece);
        mma_store_value_piece(raw.code[1][j][piece], value_scales, &v.row[j][piece * 16], piece);
    }
}

// Each lane holds its own part of the next tile, without a shared raw-copy ring.
struct MmaRegisterTile {
    uint4 code[2][kMmaPasses];
    uint32_t scale[2][kMmaPasses];
};

__device__ __forceinline__ MmaRegisterTile mma_load_register_tile(const uint8_t* kc, const uint8_t* vc,
                                                                 int tile, int hi, int g, int64_t cap, int tid) {
    MmaRegisterTile result{};
    const int piece = tid % kMmaPieces;
    const bool unwrapped = hi <= cap;
#pragma unroll
    for (int pass = 0; pass < kMmaPasses; ++pass) {
        const int key = tile + tid / kMmaPieces + pass * kMmaKeysPerPass;
        if (key < hi) {
            const int64_t cell = unwrapped ? key : key % cap;
            const size_t offset = ((size_t) cell * kKvHeads + g) * kKvInt8RowBytes;
            result.code[0][pass] = *reinterpret_cast<const uint4*>(kc + offset + 16 * piece);
            result.code[1][pass] = *reinterpret_cast<const uint4*>(vc + offset + 16 * piece);
            if (piece == 0) {
                result.scale[0][pass] = *reinterpret_cast<const uint32_t*>(kc + offset + kHeadDim);
                result.scale[1][pass] = *reinterpret_cast<const uint32_t*>(vc + offset + kHeadDim);
            }
        }
    }
    return result;
}

__device__ __forceinline__ void mma_expand(const MmaRegisterTile& raw, __half (&k)[kTile][kMmaLd], __half2 (&ksc)[kTile],
                                           MmaVTile& v, int tid) {
    const int piece = tid % kMmaPieces;
#pragma unroll
    for (int pass = 0; pass < kMmaPasses; ++pass) {
        const int j = tid / kMmaPieces + pass * kMmaKeysPerPass;
        mma_store_key_piece(raw.code[0][pass], raw.scale[0][pass], &k[j][piece * 16], ksc[j], piece);
        mma_store_value_piece(raw.code[1][pass], raw.scale[1][pass], &v.row[j][piece * 16], piece);
    }
}

template <int Slabs>
struct alignas(16) MmaSmem {
    __half k[kTile][kMmaLd];
    MmaVTile v;
    __half2 ksc[kTile];
    float score[Slabs * kMmaRows][kTile + 2];
    __half prob[Slabs * kMmaRows][kTile + 8];
    float m[Slabs * kMmaRows], l[Slabs * kMmaRows], corr[Slabs * kMmaRows];
};

template <int Slabs, bool Direct = false>
__device__ __forceinline__ void attn_mma_slice(const AttnArgs& a, int first, int end, int g, int lo, int hi, int s, int z,
                                               const uint8_t* kc, const uint8_t* vc, MmaSmem<Slabs>& sm,
                                               MmaRawTile* raw, MmaVTile* alternate_v, int stages, bool primed,
                                               float* part_ml, float* part_acc, int tid) {
    using namespace attn_mma;
    constexpr int m_rows = Slabs * kMmaRows;
    constexpr int warps_per_slab = kWarps / Slabs;
    const int active = (end - first) * kGroup;
    const int warp = tid / 32, lane = tid % 32;
    const int lane_row = lane / 4, lane_pair = 2 * (lane % 4);
    if (tid < m_rows) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }
    const int score_m = (warp / warps_per_slab) * kMmaRows;
    constexpr int n_fragments = kTile / (8 * warps_per_slab);
    const int score_n = (warp % warps_per_slab) * n_fragments * 8;
    const int quad = tid / 4, member = tid % 4;
    const int pos = quad < active ? a.pos[first + quad / kGroup] : -1;
    const size_t query_head = (size_t) (first + quad / kGroup) * kHeads + g * kGroup + quad % kGroup;
    const auto query = [&](int m) -> const float* {
        const size_t qh = (size_t) (first + m / kGroup) * kHeads + g * kGroup + m % kGroup;
        return m < active ? a.q + qh * kHeadDim + lane_pair : nullptr;
    };
    const auto pack = [](const float* q, int d) -> unsigned {
        const float2 f = q ? *reinterpret_cast<const float2*>(q + d) : make_float2(0.f, 0.f);
        const __half2 pair = __floats2half2_rn(f.x, f.y);
        return *reinterpret_cast<const unsigned*>(&pair);
    };
    const float* qa = query(score_m + lane_row);
    const float* qb = query(score_m + lane_row + 8);
    MmaRegisterTile next{};
    if constexpr (Direct) {
        next = mma_load_register_tile(kc, vc, lo, hi, g, a.cap, tid);
    } else {
        for (int ahead = primed ? 1 : 0; ahead < stages - 1; ++ahead)
            mma_prefetch(raw[ahead], kc, vc, lo + ahead * kTile, hi, g, a.cap, tid);
    }
    unsigned q_frag[kHeadDim / 16][4];
#pragma unroll
    for (int d = 0; d < kHeadDim / 16; ++d) {
        q_frag[d][0] = pack(qa, d * 16);
        q_frag[d][1] = pack(qb, d * 16);
        q_frag[d][2] = pack(qa, d * 16 + 8);
        q_frag[d][3] = pack(qb, d * 16 + 8);
    }
    float acc[Slabs][kMmaPanel / 8][4] = {};
    int current = 0, future = stages - 1;
    bool odd = false;
    for (int tile = lo; tile < hi; tile += kTile) {
        MmaVTile& v = alternate_v && odd ? *alternate_v : sm.v;
        if constexpr (Direct) {
            const MmaRegisterTile current_tile = next;
            if (tile + kTile < hi) next = mma_load_register_tile(kc, vc, tile + kTile, hi, g, a.cap, tid);
            mma_expand(current_tile, sm.k, sm.ksc, v, tid);
        } else {
            if (!primed || stages > 1 || tile != lo)
                mma_prefetch(raw[future], kc, vc, tile + (stages - 1) * kTile, hi, g, a.cap, tid);
            mma_wait(stages - 1);
            // Each thread consumes its own copies; the value scale's copying lane broadcasts inside its warp.
            mma_expand(raw[current], sm.k, sm.ksc, v, tid);
        }
        __syncthreads();

        // Keep QK partials separate for each key's scale groups; combine them in fp32.
        constexpr int scale_group = kHeadDim / 2;
        float scores[2][n_fragments][4] = {};
#pragma unroll
        for (int d = 0; d < kHeadDim; d += 16) {
            const auto& q = q_frag[d / 16];
#pragma unroll
            for (int n = 0; n < n_fragments; ++n) {
                unsigned b0, b1;
                ldsm_x2(b0, b1, &sm.k[score_n + 8 * n + (lane & 7)][d + ((lane >> 3) & 1) * 8]);
                mma16816(scores[d / scale_group][n], q[0], q[1], q[2], q[3], b0, b1);
            }
        }
#pragma unroll
        for (int n = 0; n < n_fragments; ++n) {
            const int col = score_n + 8 * n + lane_pair;
            const float2 key0 = __half22float2(sm.ksc[col]), key1 = __half22float2(sm.ksc[col + 1]);
            const auto& s0 = scores[0][n];
            const auto& s1 = scores[1][n];
            *reinterpret_cast<float2*>(&sm.score[score_m + lane_row][col]) =
                make_float2(fmaf(s1[0], key0.y, s0[0] * key0.x), fmaf(s1[1], key1.y, s0[1] * key1.x));
            *reinterpret_cast<float2*>(&sm.score[score_m + lane_row + 8][col]) =
                make_float2(fmaf(s1[2], key0.y, s0[2] * key0.x), fmaf(s1[3], key1.y, s0[3] * key1.x));
        }
        __syncthreads();

        // A quad reduces one row. The denominator keeps the full FP32 weights, not the rounded PV operands.
        if (quad < active) {
            const unsigned quad_mask = 0xfu << (lane & ~3);
            float weights[kTile / 4];
            float m = sm.m[quad];
#pragma unroll
            for (int j = 0; j < kTile / 4; ++j) {
                const int key_col = 4 * j + member;
                const int dist = pos - (tile + key_col);
                float score = -INFINITY;
                if (dist >= 0) {
                    float bias = 0.f;
                    if (dist < kExtent) {
#pragma unroll
                        for (int i = 0; i < kRel; ++i)
                            bias = fmaf(a.r[query_head * kRel + i], a.rel_table[i * kExtent + dist], bias);
                    }
                    score = sm.score[quad][key_col] * a.scale + bias;
                }
                weights[j] = score;
                m = fmaxf(m, score);
            }
            m = fmaxf(m, __shfl_xor_sync(quad_mask, m, 1));
            m = fmaxf(m, __shfl_xor_sync(quad_mask, m, 2));
            const float corr = m == -INFINITY ? 1.f : expf(sm.m[quad] - m);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < kTile / 4; ++j) {
                const float p = weights[j] == -INFINITY ? 0.f : expf(weights[j] - m);
                sm.prob[quad][4 * j + member] = __float2half_rn(p * kMmaProbabilityScale);
                sum += p;
            }
            sum += __shfl_xor_sync(quad_mask, sum, 1);
            sum += __shfl_xor_sync(quad_mask, sum, 2);
            // All lanes finish reading the old maximum before the first lane changes it.
            __syncwarp(quad_mask);
            if (member == 0) {
                sm.m[quad] = m;
                sm.l[quad] = sm.l[quad] * corr + sum;
                sm.corr[quad] = corr;
            }
        } else if (quad < m_rows) {
#pragma unroll
            for (int j = 0; j < kTile / 4; ++j) sm.prob[quad][4 * j + member] = __float2half_rn(0.f);
            if (member == 0) sm.corr[quad] = 1.f;
        }
        __syncthreads();

        // PV: each warp keeps its channel panel in registers through the whole slice.
#pragma unroll
        for (int slab = 0; slab < Slabs; ++slab) {
            const int m = slab * kMmaRows;
            const float c0 = sm.corr[m + lane_row], c1 = sm.corr[m + lane_row + 8];
#pragma unroll
            for (int n = 0; n < kMmaPanel / 8; ++n) {
                acc[slab][n][0] *= c0;
                acc[slab][n][1] *= c0;
                acc[slab][n][2] *= c1;
                acc[slab][n][3] *= c1;
            }
#pragma unroll
            for (int j = 0; j < kTile; j += 16) {
                unsigned a0, a1, a2, a3;
                ldsm_x4(a0, a1, a2, a3, &sm.prob[m + (lane & 15)][j + (lane >> 4) * 8]);
#pragma unroll
                for (int n = 0; n < kMmaPanel / 8; n += 2) {
                    const int col = warp * kMmaPanel + n * 8;
                    unsigned b0, b1, b2, b3;
                    ldsm_x4_t(b0, b1, b2, b3, &v.row[j + (lane & 15)][col + (lane >> 4) * 8]);
                    mma16816(acc[slab][n], a0, a1, a2, a3, b0, b1);
                    mma16816(acc[slab][n + 1], a0, a1, a2, a3, b2, b3);
                }
            }
        }
        // K is dead after the score barrier. With alternating V buffers the next iteration can
        // stage K/V before the other warps finish PV; the next score barrier protects P and corr.
        if (!alternate_v) __syncthreads();
        odd = !odd;
        if constexpr (!Direct) {
            if (++current == stages) current = 0;
            if (++future == stages) future = 0;
        }
    }
    if constexpr (!Direct) mma_wait(0);

    // Undo the PV operand's scale before the shared split merge sees the numerator.
    constexpr float inv_prob_scale = 1.f / kMmaProbabilityScale;
#pragma unroll
    for (int slab = 0; slab < Slabs; ++slab)
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int m = slab * kMmaRows + lane_row + pair * 8;
            if (m >= active) continue;
            const size_t qh = (size_t) (first + m / kGroup) * kHeads + g * kGroup + m % kGroup;
            const size_t slot = qh * z + s;
#pragma unroll
            for (int n = 0; n < kMmaPanel / 8; ++n) {
                const int col = warp * kMmaPanel + n * 8 + lane_pair;
                *reinterpret_cast<float2*>(part_acc + slot * kHeadDim + col) =
                    make_float2(acc[slab][n][2 * pair] * inv_prob_scale,
                                acc[slab][n][2 * pair + 1] * inv_prob_scale);
            }
            if (warp == 0 && lane_pair == 0) {
                part_ml[slot * 2] = sm.m[m];
                part_ml[slot * 2 + 1] = sm.l[m];
            }
        }
    __syncthreads();
}

// Registers: a window's tiles go through each thread's registers, as the direct plan's do, instead of a shared raw-copy
// ring, so a block needs only the slice's tiles in shared memory (and three can share a multiprocessor).
template <int MaxSlabs, bool Narrow, bool Direct = false, bool Registers = false>
__global__ void __launch_bounds__(kWarps * 32, Registers ? kRegisterResident : 2) attn_mma_split_kernel(AttnArgs a, int rows, int min_keys, int z,
                                                                       int stages, bool ping_pong, int prime_span,
                                                                       float* part_ml, float* part_acc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto* extra = smem_raw + sizeof(MmaSmem<MaxSlabs>);
    auto* alternate_v = ping_pong ? reinterpret_cast<MmaVTile*>(extra) : nullptr;
    auto* raw = reinterpret_cast<MmaRawTile*>(extra + (ping_pong ? sizeof(MmaVTile) : 0));
    const int seg = blockIdx.x, g = blockIdx.y;
    const bk::WindowSegs& at = seg_table(a.seg);
    const bool batched = at.n > 0;
    if (batched && seg >= at.n) return;
    const int begin = batched ? at.row0[seg] : 0;
    const int end = batched ? at.row0[seg + 1] : rows;
    const auto* kc = static_cast<const uint8_t*>(batched ? a.seg.c[seg].k : a.k_cache);
    const auto* vc = static_cast<const uint8_t*>(batched ? a.seg.c[seg].v : a.v_cache);
    int primed_tile = -1;
    if constexpr (Narrow && !Direct && !Registers) {
        // Only the already committed, unwrapped prefix is safe to touch before the prepare wait.
        const int tile = blockIdx.z * prime_span;
        if (prime_span > 0 && tile + kTile < a.min_full_keys && tile + kTile <= a.cap) {
            mma_prefetch(raw[0], kc, vc, tile, tile + kTile, g, a.cap, threadIdx.x);
            primed_tile = tile;
        }
    }
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    if constexpr (Direct) {
        const int n = a.pos[begin] + 1;
        if (n < min_keys) return;
        const int span = span_of(n, c_slices), splits = (n + span - 1) / span;
        auto& sm = *reinterpret_cast<MmaSmem<1>*>(smem_raw);
        for (int s = blockIdx.z; s < splits; s += gridDim.z) {
            const int lo = s * span, hi = min(n, lo + span);
            attn_mma_slice<1, true>(a, begin, begin + 1, g, lo, hi, s, z, kc, vc, sm, nullptr,
                                    alternate_v, 0, false, part_ml, part_acc, threadIdx.x);
        }
    } else {
    for (int s = blockIdx.z; s < z; s += gridDim.z) {
        // Partition at a span or a tail tile boundary so a row takes the same steps in every window.
        for (int first = begin; first < end;) {
            const int n = a.pos[first] + 1, span = span_of(n, c_slices), lo = s * span;
            if (n < min_keys || lo >= n) {
                ++first;
                continue;
            }
            int hi = min(n, lo + span);
            const int tiles = (hi + kTile - 1) / kTile;
            int last = first + 1;
            for (; last < end && (last - first + 1) * kGroup <= MaxSlabs * kMmaRows; ++last) {
                const int next = a.pos[last] + 1, next_hi = min(next, lo + span);
                if (next < min_keys || next <= lo || span_of(next, c_slices) != span || (next_hi + kTile - 1) / kTile != tiles ||
                    (last - first + 1) * kGroup > MaxSlabs * kMmaRows)
                    break;
                hi = max(hi, next_hi);
            }
            const bool primed = primed_tile == lo && hi >= lo + kTile;
            if (primed_tile >= 0 && !primed) mma_wait(0);
            primed_tile = -1;
            if constexpr (MaxSlabs == 2) {
                if ((last - first) * kGroup > kMmaRows) {
                    attn_mma_slice<2, Registers>(a, first, last, g, lo, hi, s, z, kc, vc,
                                                 *reinterpret_cast<MmaSmem<2>*>(smem_raw), raw, alternate_v, stages, primed,
                                                 part_ml, part_acc, threadIdx.x);
                    first = last;
                    continue;
                }
            }
            attn_mma_slice<1, Registers>(a, first, last, g, lo, hi, s, z, kc, vc, *reinterpret_cast<MmaSmem<1>*>(smem_raw),
                                         raw, alternate_v, stages, primed, part_ml, part_acc, threadIdx.x);
            first = last;
        }
    }
    if (primed_tile >= 0) mma_wait(0);
    }
}

// A 32-thread warp block per (row, head, 32-channel Q8_1 block): merges the row's slices with the sink, gates, and
// writes fp32 and/or q8_1 while keeping 96*rows blocks active across SMs with coalesced part_ml reads and 8-way MLP.
__global__ void __launch_bounds__(32) attn_combine_kernel(AttnArgs a, int z, int mma_z, const float* __restrict__ part_ml,
                                                          const float* __restrict__ part_acc, float* __restrict__ out) {
    __shared__ float sm_f[kMaxSplits], sm_l[kMaxSplits];
    const int r = blockIdx.x, h = blockIdx.y >> 2, wb = blockIdx.y & 3, lane = threadIdx.x;
    const int d = wb * 32 + lane;
    const int c = h * kHeadDim + d;
    int p, lo, n;
    row_keys(a, r, p, lo, n);
    const float gmul = a.gate ? (1.f / (1.f + expf(-a.gate[(size_t) r * a.gate_ld + c]))) : 1.f;
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const size_t base = ((size_t) r * kHeads + h) * z;
    const float t = a.sink[(size_t) r * kHeads + h];
    float mm = t, ll = 0.f, aa = 0.f;
    if (mma_z > 0 && a.window > 0) {
        const int k0 = lo >> 6, k1 = p >> 6, cnt = k1 - k0 + 1;
        float mlane = t;
        for (int i = lane; i < cnt; i += 32) {
            const int s = (k0 + i) & (kWindowMmaSplits - 1);
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            sm_f[i] = ml.x;
            sm_l[i] = ml.y;
            mlane = fmaxf(mlane, ml.x);
        }
        mm = warp_max(mlane);
        __syncwarp();
        for (int i = lane; i < cnt; i += 32) sm_f[i] = expf(sm_f[i] - mm);
        __syncwarp();
        ll = expf(t - mm);
        const float* pa = part_acc + base * kHeadDim + d;
        int i = 0;
        for (; i + 4 <= cnt; i += 4) {
            const float a0 = pa[((k0 + i + 0) & (kWindowMmaSplits - 1)) * kHeadDim];
            const float a1 = pa[((k0 + i + 1) & (kWindowMmaSplits - 1)) * kHeadDim];
            const float a2 = pa[((k0 + i + 2) & (kWindowMmaSplits - 1)) * kHeadDim];
            const float a3 = pa[((k0 + i + 3) & (kWindowMmaSplits - 1)) * kHeadDim];
            ll = fmaf(sm_l[i + 0], sm_f[i + 0], ll); aa = fmaf(a0, sm_f[i + 0], aa);
            ll = fmaf(sm_l[i + 1], sm_f[i + 1], ll); aa = fmaf(a1, sm_f[i + 1], aa);
            ll = fmaf(sm_l[i + 2], sm_f[i + 2], ll); aa = fmaf(a2, sm_f[i + 2], aa);
            ll = fmaf(sm_l[i + 3], sm_f[i + 3], ll); aa = fmaf(a3, sm_f[i + 3], aa);
        }
        for (; i < cnt; ++i) {
            const float a0 = pa[((k0 + i) & (kWindowMmaSplits - 1)) * kHeadDim];
            ll = fmaf(sm_l[i], sm_f[i], ll);
            aa = fmaf(a0, sm_f[i], aa);
        }
    } else {
        const int span = span_of(n, a.int8 ? c_slices : kMaxSplits);
        const int splits = mma_z > 0 ? min(mma_z, (n + 63) / 64) : (n + span - 1) / span;
        float mlane = t;
        for (int s = lane; s < splits; s += 32) {
            const float2 ml = *reinterpret_cast<const float2*>(part_ml + (base + s) * 2);
            sm_f[s] = ml.x;
            sm_l[s] = ml.y;
            mlane = fmaxf(mlane, ml.x);
        }
        mm = warp_max(mlane);
        __syncwarp();
        for (int s = lane; s < splits; s += 32) sm_f[s] = expf(sm_f[s] - mm);
        __syncwarp();
        ll = expf(t - mm);
        const float* pa = part_acc + base * kHeadDim + d;
        int s = 0;
        for (; s + 8 <= splits; s += 8) {
            const float a0 = pa[(s + 0) * kHeadDim];
            const float a1 = pa[(s + 1) * kHeadDim];
            const float a2 = pa[(s + 2) * kHeadDim];
            const float a3 = pa[(s + 3) * kHeadDim];
            const float a4 = pa[(s + 4) * kHeadDim];
            const float a5 = pa[(s + 5) * kHeadDim];
            const float a6 = pa[(s + 6) * kHeadDim];
            const float a7 = pa[(s + 7) * kHeadDim];
            ll = fmaf(sm_l[s + 0], sm_f[s + 0], ll); aa = fmaf(a0, sm_f[s + 0], aa);
            ll = fmaf(sm_l[s + 1], sm_f[s + 1], ll); aa = fmaf(a1, sm_f[s + 1], aa);
            ll = fmaf(sm_l[s + 2], sm_f[s + 2], ll); aa = fmaf(a2, sm_f[s + 2], aa);
            ll = fmaf(sm_l[s + 3], sm_f[s + 3], ll); aa = fmaf(a3, sm_f[s + 3], aa);
            ll = fmaf(sm_l[s + 4], sm_f[s + 4], ll); aa = fmaf(a4, sm_f[s + 4], aa);
            ll = fmaf(sm_l[s + 5], sm_f[s + 5], ll); aa = fmaf(a5, sm_f[s + 5], aa);
            ll = fmaf(sm_l[s + 6], sm_f[s + 6], ll); aa = fmaf(a6, sm_f[s + 6], aa);
            ll = fmaf(sm_l[s + 7], sm_f[s + 7], ll); aa = fmaf(a7, sm_f[s + 7], aa);
        }
        for (; s < splits; ++s) {
            const float a0 = pa[s * kHeadDim];
            ll = fmaf(sm_l[s], sm_f[s], ll);
            aa = fmaf(a0, sm_f[s], aa);
        }
    }
    float o = aa / ll;
    if (a.gate) o *= gmul;
    if (out) out[(size_t) r * kHeads * kHeadDim + c] = o;
    if (a.q8) {
        const float amax = warp_max(fabsf(o));
        const float sum = warp_sum(o);
        const float dq = bk::q8_1_finite(amax / 127.0f);
        Q81& b = reinterpret_cast<Q81*>(a.q8)[(size_t) r * (kHeads * kHeadDim / 32) + c / 32];
        b.qs[lane] = bk::q8_1_quant(o, dq, amax);
        if (lane == 0) b.ds = bk::q8_1_ds(dq, sum);
    }
}

// ---- (Lapilli, V100) a decode window's rows over one key/value head: each key and value read once ----------------------
//
// attn_split_kernel takes a row a block, so a window of T rows reads every key and value of a full visit T times: over a
// long context that is most of a window's time (64K keys: ~0.4 ms a row and a visit, 8 full visits a token). Here a block
// takes up to kRowsBlock rows of one conversation's window, one key/value head and one slice, in rounds of kUnit keys: the
// block's threads load a round's key and value rows once into shared memory (fp16; E4M3 codes are exact in fp16), the next
// round's loads in flight during this round's work, and each row has four warps there, warp v doing what warp v of
// attn_split_kernel does for that row, in the same order: its slices from its own key count, the tile of 32 keys at v x 32
// in each round (a lane a key: scored from the same values in the same order; then the same online softmax, and the values
// summed four channels a lane), then the same merge of the four warps in warp order. A row's keys past its own end are
// treated as attn_split_kernel treats them (scored -inf, their values read as zero), so a row's bits are those it has alone
// (kernels_parity checks it). Rows whose slices differ in size (a window across a multiple of kUnit x kMaxSplits keys) run
// in turn, a class of rows at a time. Full visits of one conversation only: a window ring's rows start their slices at
// different keys, and a batch window's rows read different caches. BASALT_INK_ATTN_ROWS=0: attn_split_kernel for every row.
constexpr int kRowsBlock = 4;
constexpr int kRowsThreads = kRowsBlock * kWarps * 32;   // four warps a row
constexpr int kKStride = kHeadDim / 2 + 4;               // words a key row takes in shared memory (as kVStride)

struct SmemRows {
    union {
        struct {
            uint32_t k[kUnit][kKStride];   // a round's key rows as fp16 pairs
            uint32_t v[kUnit][kVStride];   // and its value rows
        } t;
        struct {   // after a class's rounds: each row's four warps' parts, merged in warp order
            float m[kRowsBlock][kWarps][kGroup], l[kRowsBlock][kWarps][kGroup];
            float acc[kRowsBlock][kWarps][kGroup][kHeadDim];
        } mg;
    };
    float q[kRowsBlock][kGroup][kHeadDim];
    float rs[kRowsBlock][kGroup][kRel];
};

template <bool FP8>
__global__ void __launch_bounds__(kRowsThreads, 1) attn_rows_kernel(AttnArgs a, int rows, int z, float* __restrict__ part_ml,
                                                                     float* __restrict__ part_acc) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemRows& sm = *reinterpret_cast<SmemRows*>(smem_raw);
    const int r0 = blockIdx.x * kRowsBlock, g = blockIdx.y, s = blockIdx.z;
    const int pw = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int v = pw % kWarps, ri = pw / kWarps;   // this warp: warp v of row r0 + ri
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    // the block's rows (a full visit: a row's keys are 0..p) and the size of their slices
    int pp[kRowsBlock], span[kRowsBlock];
    unsigned todo = 0;
#pragma unroll
    for (int i = 0; i < kRowsBlock; ++i) {
        pp[i] = 0;
        span[i] = kUnit;
        if (r0 + i < rows) {
            pp[i] = a.pos[r0 + i];
            span[i] = span_of(pp[i] + 1, kMaxSplits);   // (Lapilli) v0.7's span (upstream's span_of takes the slices)
            if (s * span[i] < pp[i] + 1) todo |= 1u << i;
        }
    }
    if (todo == 0) return;   // past every row's slices (the whole block)
    int my_p = 0;
#pragma unroll
    for (int i = 0; i < kRowsBlock; ++i)
        if (i == ri) my_p = pp[i];
    constexpr int kRowBytes = FP8 ? kHeadDim : kHeadDim * 2;
    constexpr int kChunks = kUnit * kRowBytes / 16;                 // 16-byte pieces of a round's keys (and of its values)
    constexpr int kPer = kChunks / kRowsThreads;                    // a thread's pieces of each
    constexpr int kRowChunks = kRowBytes / 16;
    static_assert(kChunks % kRowsThreads == 0, "a round's pieces split evenly over the threads");
    const uint8_t* kbase = static_cast<const uint8_t*>(a.k_cache) + (size_t) g * kRowBytes;
    const uint8_t* vbase = static_cast<const uint8_t*>(a.v_cache) + (size_t) g * kRowBytes;
    for (int i = threadIdx.x; i < kRowsBlock * kGroup * kHeadDim; i += blockDim.x) {
        const int rr = i / (kGroup * kHeadDim), j = i % (kGroup * kHeadDim);
        if (r0 + rr < rows) sm.q[rr][j / kHeadDim][j % kHeadDim] = a.q[((size_t) (r0 + rr) * kHeads + g * kGroup) * kHeadDim + j];
    }
    for (int i = threadIdx.x; i < kRowsBlock * kGroup * kRel; i += blockDim.x) {
        const int rr = i / (kGroup * kRel), j = i % (kGroup * kRel);
        if (r0 + rr < rows) sm.rs[rr][j / kRel][j % kRel] = a.r[((size_t) (r0 + rr) * kHeads + g * kGroup) * kRel + j];
    }
    while (todo) {
        // a class: the rows left whose slices have the first one's size; each row's slice ends at its own last key
        const int first = __ffs(todo) - 1;
        int cspan = kUnit;
#pragma unroll
        for (int i = 0; i < kRowsBlock; ++i)
            if (i == first) cspan = span[i];
        const int s_lo = s * cspan;
        unsigned cls = 0;
        int hi_max = 0, my_hi = 0;
#pragma unroll
        for (int i = 0; i < kRowsBlock; ++i)
            if ((todo >> i & 1u) && span[i] == cspan) {
                cls |= 1u << i;
                const int h = min(pp[i] + 1, s_lo + cspan);
                hi_max = max(hi_max, h);
                if (i == ri) my_hi = h;
            }
        todo &= ~cls;
        const bool mine = (cls >> ri & 1u) != 0;   // this warp's row is in the class (my_hi is its slice's end)
        // a round's pieces: this thread's of the keys and of the values (zero past the class's last key)
        uint4 pk[kPer], pv[kPer];
        const auto load_round = [&](int b0) {
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int c = threadIdx.x + i * kRowsThreads, key = b0 + c / kRowChunks, part = c % kRowChunks;
                if (key < hi_max) {
                    const size_t off = (size_t) (key % a.cap) * kKvHeads * kRowBytes + (size_t) part * 16;
                    pk[i] = basalt::volta::ld_weight(reinterpret_cast<const uint4*>(kbase + off));
                    pv[i] = basalt::volta::ld_weight(reinterpret_cast<const uint4*>(vbase + off));
                } else {
                    pk[i] = pv[i] = make_uint4(0, 0, 0, 0);
                }
            }
        };
        const auto store_round = [&] {
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                const int c = threadIdx.x + i * kRowsThreads, key = c / kRowChunks, part = c % kRowChunks;
                if constexpr (FP8) {   // 16 codes -> 16 fp16 values (exact)
                    float fk[16], fv[16];
                    unpack16_fp8(pk[i], fk);
                    unpack16_fp8(pv[i], fv);
                    uint32_t wk[8], wv[8];
#pragma unroll
                    for (int d = 0; d < 8; ++d) {
                        const __half2 hk = __floats2half2_rn(fk[2 * d], fk[2 * d + 1]);
                        const __half2 hv = __floats2half2_rn(fv[2 * d], fv[2 * d + 1]);
                        wk[d] = *reinterpret_cast<const uint32_t*>(&hk);
                        wv[d] = *reinterpret_cast<const uint32_t*>(&hv);
                    }
                    *reinterpret_cast<uint4*>(&sm.t.k[key][part * 8]) = make_uint4(wk[0], wk[1], wk[2], wk[3]);
                    *reinterpret_cast<uint4*>(&sm.t.k[key][part * 8 + 4]) = make_uint4(wk[4], wk[5], wk[6], wk[7]);
                    *reinterpret_cast<uint4*>(&sm.t.v[key][part * 8]) = make_uint4(wv[0], wv[1], wv[2], wv[3]);
                    *reinterpret_cast<uint4*>(&sm.t.v[key][part * 8 + 4]) = make_uint4(wv[4], wv[5], wv[6], wv[7]);
                } else {
                    *reinterpret_cast<uint4*>(&sm.t.k[key][part * 4]) = pk[i];
                    *reinterpret_cast<uint4*>(&sm.t.v[key][part * 4]) = pv[i];
                }
            }
        };
        float m[kGroup], l[kGroup], acc[kGroup][4];
#pragma unroll
        for (int h = 0; h < kGroup; ++h) {
            m[h] = -INFINITY;
            l[h] = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) acc[h][u] = 0.f;
        }
        load_round(s_lo);
        for (int b0 = s_lo; b0 < hi_max; b0 += kUnit) {
            __syncthreads();   // the round before is done with the tiles (or the class before with the merge)
            store_round();
            __syncthreads();
            if (b0 + kUnit < hi_max) load_round(b0 + kUnit);   // in flight while this round is worked
            const int t0 = b0 + v * kTile;
            if (!mine || t0 >= my_hi) continue;   // the row's tiles for warp v end here (the whole warp)
            const int key = t0 + lane;
            const bool valid = key < my_hi;
            // the lane's key scored for the row's three heads (attn_split_kernel's arithmetic: channels 0..127 in order)
            float sc[kGroup] = {0.f, 0.f, 0.f};
            const uint32_t* krow = sm.t.k[v * kTile + lane];
#pragma unroll
            for (int i = 0; i < kHeadDim / 8; ++i) {
                float f[8];
                unpack8_f16(*reinterpret_cast<const uint4*>(krow + 4 * i), f);
#pragma unroll
                for (int d = 0; d < 8; ++d)
#pragma unroll
                    for (int h = 0; h < kGroup; ++h) sc[h] = fmaf(sm.q[ri][h][8 * i + d], f[d], sc[h]);
            }
            const int dist = my_p - key;
            float tv[kRel];
#pragma unroll
            for (int k = 0; k < kRel; ++k) tv[k] = valid && dist < kExtent ? a.rel_table[k * kExtent + dist] : 0.f;
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                float b = 0.f;
#pragma unroll
                for (int k = 0; k < kRel; ++k) b = fmaf(sm.rs[ri][h][k], tv[k], b);
                sc[h] = valid ? sc[h] * a.scale + b : -INFINITY;
            }
            // the online softmax over the tile
            float pr[kGroup];
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float mt = warp_max(sc[h]);
                const float mn = fmaxf(m[h], mt);
                const float corr = m[h] == -INFINITY ? 0.f : expf(m[h] - mn);
                pr[h] = sc[h] == -INFINITY ? 0.f : expf(sc[h] - mn);
                l[h] = l[h] * corr + warp_sum(pr[h]);
#pragma unroll
                for (int u = 0; u < 4; ++u) acc[h][u] *= corr;
                m[h] = mn;
            }
            // the tile's values; those past the row's last key read as zero, as attn_split_kernel loads them
            const int nv = my_hi - t0;
            for (int j = 0; j < kTile; ++j) {
                uint2 u = *reinterpret_cast<const uint2*>(&sm.t.v[v * kTile + j][lane * 2]);
                if (j >= nv) u = make_uint2(0u, 0u);
                const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
#pragma unroll
                for (int h = 0; h < kGroup; ++h) {
                    const float pj = __shfl_sync(0xffffffffu, pr[h], j);
                    acc[h][0] = fmaf(pj, v01.x, acc[h][0]);
                    acc[h][1] = fmaf(pj, v01.y, acc[h][1]);
                    acc[h][2] = fmaf(pj, v23.x, acc[h][2]);
                    acc[h][3] = fmaf(pj, v23.y, acc[h][3]);
                }
            }
        }
        // each row of the class: its four warps' parts of this slice, merged in warp order
        __syncthreads();   // the rounds are done with the tiles: the merge takes their place
        if (mine) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                if (lane == 0) {
                    sm.mg.m[ri][v][h] = m[h];
                    sm.mg.l[ri][v][h] = l[h];
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) sm.mg.acc[ri][v][h][lane * 4 + u] = acc[h][u];
            }
        }
        __syncthreads();
        for (int t = threadIdx.x; t < kRowsBlock * kGroup * kHeadDim; t += blockDim.x) {
            const int rr = t / (kGroup * kHeadDim), h = t / kHeadDim % kGroup, d = t % kHeadDim;
            if (!(cls >> rr & 1u)) continue;
            float mm = -INFINITY;
            for (int ww = 0; ww < kWarps; ++ww) mm = fmaxf(mm, sm.mg.m[rr][ww][h]);
            float ll = 0.f, aa = 0.f;
            for (int ww = 0; ww < kWarps; ++ww) {
                if (sm.mg.m[rr][ww][h] == -INFINITY) continue;
                const float f = expf(sm.mg.m[rr][ww][h] - mm);
                ll = fmaf(sm.mg.l[rr][ww][h], f, ll);
                aa = fmaf(sm.mg.acc[rr][ww][h][d], f, aa);
            }
            const size_t slot = ((size_t) (r0 + rr) * kHeads + g * kGroup + h) * z + s;
            part_acc[slot * kHeadDim + d] = aa;
            if (d == 0) {
                part_ml[slot * 2] = mm;
                part_ml[slot * 2 + 1] = ll;
            }
        }
    }
}

}  // namespace
}  // namespace basalt::models::inkling2
