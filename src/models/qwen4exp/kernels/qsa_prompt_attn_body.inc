// qsa_prompt_attn_body.inc - the code of qsa_prompt_attn.cu, included once per shape: Q4_NS names the namespace of the copy and Q4_SHAPE the
// shape its constants come from (include/basalt/models/qwen4exp/shape.hpp).
namespace Q4_NS {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = Q4_SHAPE.heads / 2;             // query heads per KV head
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// m16n8k16 with f16 inputs and FP32 accumulation.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    basalt::volta::mma_16816_f32_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3]);
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

}  // namespace
}  // namespace Q4_NS

// the parts, in order: each is included once per shape, like this file
#include "qsa_prompt_attn_body_gather.inc"
#include "qsa_prompt_attn_body_warp.inc"

namespace Q4_NS {
namespace {

template <int KIND, bool GATE>
bool launch_warp(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
               const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf, uint16_t* o16) {
    if ((reinterpret_cast<uintptr_t>(q) & 15) != 0) return false;   // the kernel reads q in float4s: the caller falls back
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device (a layer split runs this on several)
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3<KIND>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_warp_kernel<KIND, GATE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_warp_kernel<KIND, GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : attn + q0 * s.n_head * HD, (int) cap,
            GATE ? qf + q0 * s.n_head * 2 * HD : nullptr, GATE ? o16 + q0 * s.n_head * HD : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_batch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE>
bool launch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
            const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static std::atomic<bool> attr[64];   // per device, as above
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem<KV_MODE>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_kernel<KV_MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_kernel<KV_MODE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_batch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}


// The following kernel (up to launch70) is extracted from Strata v0.2.13 (https://github.com/Niko1221/Strata),
// src/kernels/cuda/qsa_prompt_attn.cu (sha256 02b3c3a8cc64c267...), Copyright (c) 2026 Niko1221 and the Strata
// contributors, MIT license. Only change: STRATA_PA_VOLTA renamed BASALT_PA_VOLTA.
// ---- sm_70 (Volta): v1's structure on mma.m8n8k4 ------------------------------------------------------------------
// Volta's tensor cores only have m8n8k4 (FP16 in, FP32 accumulate): per warp FOUR independent 8x8x4 products, one per
// quad-pair (QP q = lanes 4q..4q+3 and 4q+16..4q+19; thread j = (lane & 3) + 4 * (lane >> 4) within it). Layout, measured on
// a V100 (tools-free microtest, and equal to turbomind's SM70_MMA_884): the thread holds row j of A (k 0..3 as two
// registers) and column j of B (k 0..3); C register i is row (lane & 1) + 4 * (lane >> 4) + 2 * ((i >> 1) & 1),
// column (lane & 2) + 4 * (i >> 2) + (i & 1) of its QP's 8x8 tile.
//   q.k: warp w owns dims [64w, 64w+64) = int8 scale group w; QP q takes cells 8q..8q+7 of the 32-cell chunk; 16 k-steps
//        of 4 dims, two 8-row blocks (12 heads + 4 zero rows), q as hi + lo halves. The warp's partial (times the
//        cells' K scale) goes to S.part[w]; the softmax adds the four groups in a fixed order (deterministic).
//   p.v: warp w owns dims [64w, 64w+64) again; QP q takes the 16 dims 64w+16q.. (two n-tiles of 8); k = the 32 cells in
//        steps of 4; p carries the V scale (as v1) and is split into hi + lo halves.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
#define BASALT_PA_VOLTA 1
#else
#define BASALT_PA_VOLTA 0
#endif

__device__ __forceinline__ void mma884(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if BASALT_PA_VOLTA
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    __trap();   // m8n8k4 is a Volta instruction; the host only launches this kernel on sm_70
#endif
}

// (Lapilli, V100) the staging below sizes its 16-byte pieces from THESE element types, never from Basalt's
// Smem<KV_MODE> above: since Basalt's Smem serves only the Q4_0 forms (its KElem is int8 and its VElem fp16 for every
// other mode), the int8 KV's V rows were staged as fp16 (twice their bytes, over the next rows) and the fp16 KV's K rows
// as int8 (half of each row): qsa_prompt_attn_parity, int8, error 5.9 at an output scale of 3.3.
// The queries and the probabilities are FP16 operands, as the newer cards' kernels take them, with FP32 sums; until v0.14 each was two
// FP16 halves, twice the products, and the KLD is the same.
template <int KV_MODE>
struct Smem70 {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;
    static constexpr int VROW = KV_MODE == 1 ? HD + 16 : HD + 8;
    __half qh[16][QS];
    KElem k[CH][KROW];
    VElem v[CH][VROW];
    float ks[CH][4];
    float vs[CH][4];
    float part[4][16][CH + 4];   // q.k per dim group (scaled by the cell's K scale)
    float s[16][CH + 4];         // the chunk's probabilities
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[2][CH];        // double-buffered pool rows: the next chunk's lookups hide under p.v
};

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) prompt_attn_v70_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ steps, int n_kv_heads,
                                                                  int page_size, float scale_log2,
                                                                  float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem70<KV_MODE>& S = *reinterpret_cast<Smem70<KV_MODE>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);   // quad-pair, thread within it
    const int crow = (lane & 1) + 4 * (lane >> 4);                        // C row of register 0 (+2 per register pair)
    const int ccol = lane & 2;                                           // C column of register 0 (+4 per half, +1 per reg)

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        S.qh[h][d] = __float2half_rn(x);
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[2][2][8];
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[rb][nt][i] = 0.0f;

    // the pool rows of a chunk: -1 past the selection and for a page the KV streaming left non-resident (the
    // decode kernel masks those, so this kernel does too).  Chunk 0's rows fill one buffer here; every later
    // chunk's lookups fill the other just before the previous p.v, where their global latency hides.
    int rbuf = 0;
    if (t < CH) {
        long long r = -1;
        if (t < min(CH, n)) {
            const int cell = ids[t];
            const long long page = (long long) p.page_table[cell / page_size];
            r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        S.row[0][t] = r;
    }
    for (int c0 = 0; c0 < n; c0 += CH, rbuf ^= 1) {
        const int nh = min(CH, n - c0);
        __syncthreads();   // rows ready; the previous chunk's p.v is done with k, v
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem70<KV_MODE>::KElem) / 16;   // per K row
            constexpr int KPT = (CH * KPIECES + THREADS - 1) / THREADS;
            static_assert((CH * KPIECES) % THREADS == 0, "the staging pieces divide evenly");
            // issue every global load of a thread before any of its stores: they then overlap each other instead
            // of paying the HBM latency one at a time
            uint4 kx[KPT];
            int kc[KPT], kp[KPT];
#pragma unroll
            for (int s = 0; s < KPT; ++s) {
                const int i = t + s * THREADS;
                kc[s] = i / KPIECES; kp[s] = i % KPIECES;
                const long long r = S.row[rbuf][kc[s]];
                kx[s] = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + kp[s]);
                    else   // modes 1 and 3: the K side is INT8
                        kx[s] = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + kp[s]);
                }
            }
#pragma unroll
            for (int s = 0; s < KPT; ++s)
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.k[kc[s]][0]) + kp[s] * 16) = kx[s];
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[rbuf][c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem70<KV_MODE>::VElem) / 16;   // per V row
                constexpr int VPT = (CH * VPIECES + THREADS - 1) / THREADS;
                static_assert((CH * VPIECES) % THREADS == 0, "the staging pieces divide evenly");
                uint4 vx[VPT];
                int vc[VPT], vp[VPT];
#pragma unroll
                for (int s = 0; s < VPT; ++s) {
                    const int i = t + s * THREADS;
                    vc[s] = i / VPIECES; vp[s] = i % VPIECES;
                    const long long r = S.row[rbuf][vc[s]];
                    vx[s] = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + vp[s]);
                        else
                            vx[s] = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + vp[s]);
                    }
                }
#pragma unroll
                for (int s = 0; s < VPT; ++s)
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.v[vc[s]][0]) + vp[s] * 16) = vx[s];
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[rbuf][c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = __half2float(__ushort_as_half(p.v_scale[r * (HD / KV_Q8_GROUP) + g]));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(p.k_scale[r * (HD / KV_Q8_GROUP) + g]));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        __syncthreads();
        // scores: warp w = dim group w (64 dims), QP q = cells 8q..8q+7
        {
            float tg[2][8];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) tg[rb][i] = 0.0f;
            const int cell_b = qp * 8 + jj;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int d0 = warp * 64 + ks * 4;
                uint32_t b0, b1;
                if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes, exact in FP16
                    const uint32_t raw = *reinterpret_cast<const uint32_t*>(&S.k[cell_b][d0]);
                    b0 = i8x2_to_h2(raw & 0xffffu);
                    b1 = i8x2_to_h2(raw >> 16);
                } else {
                    const uint2 raw = *reinterpret_cast<const uint2*>(&S.k[cell_b][d0]);
                    b0 = raw.x;
                    b1 = raw.y;
                }
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const uint2 ah = *reinterpret_cast<const uint2*>(&S.qh[rb * 8 + jj][d0]);
                    mma884(tg[rb], ah.x, ah.y, b0, b1);
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = rb * 8 + crow + 2 * ((i >> 1) & 1);
                    const int cell = qp * 8 + ccol + 4 * (i >> 2) + (i & 1);
                    S.part[warp][row][cell] = tg[rb][i] * S.ks[cell][warp];
                }
        }
        __syncthreads();
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub * PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = c < nh ? sum4 * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        __syncthreads();
        // p.v: warp w owns dims [64w, 64w+64) (int8 scale group w), QP q its 16 dims 64w+16q..; the V scale is folded
        // into p relative to the chunk's largest, times 2^14 (as v1)
        {
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, S.vs[c][warp]);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            float tmp[2][2][8];
#pragma unroll
            for (int rb = 0; rb < 2; ++rb)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) tmp[rb][nt][i] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 4; ++ks) {
                const int c0 = ks * 4;
                float w[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) w[e] = S.vs[c0 + e][warp] * vup;
                uint2 ah[2];
#pragma unroll
                for (int rb = 0; rb < 2; ++rb) {
                    const float4 pv = *reinterpret_cast<const float4*>(&S.s[rb * 8 + jj][c0]);
                    const float p0 = pv.x * w[0], p1 = pv.y * w[1], p2 = pv.z * w[2], p3 = pv.w * w[3];
                    ah[rb].x = pack_h2(p0, p1);
                    ah[rb].y = pack_h2(p2, p3);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int d = warp * 64 + qp * 16 + nt * 8 + jj;
                    uint32_t b0, b1;
                    if constexpr (KV_MODE == 1) {
                        const uint32_t x0 = (uint8_t) S.v[c0][d] | ((uint32_t) (uint8_t) S.v[c0 + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.v[c0 + 2][d] | ((uint32_t) (uint8_t) S.v[c0 + 3][d] << 8);
                        b0 = i8x2_to_h2(x0);
                        b1 = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.v[c0][d], S.v[c0 + 1][d]);
                        const __half2 h1 = __halves2half2(S.v[c0 + 2][d], S.v[c0 + 3][d]);
                        b0 = *reinterpret_cast<const uint32_t*>(&h0);
                        b1 = *reinterpret_cast<const uint32_t*>(&h1);
                    }
#pragma unroll
                    for (int rb = 0; rb < 2; ++rb) mma884(tmp[rb][nt], ah[rb].x, ah[rb].y, b0, b1);
                }
            }
#pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                float a_[2];
                a_[0] = S.alpha[rb * 8 + crow];
                a_[1] = S.alpha[rb * 8 + crow + 2];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[rb][nt][i] = fmaf(acc[rb][nt][i], a_[(i >> 1) & 1], tmp[rb][nt][i] * vdown);
            }
        }
        // the next chunk's pool rows, into the other buffer: the two global lookups per cell hide under p.v
        if (c0 + CH < n && t < CH) {
            long long r = -1;
            const int idx = c0 + CH + t;
            if (idx < n) {
                const int cell = ids[idx];
                const long long page = (long long) p.page_table[cell / page_size];
                r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            S.row[rbuf ^ 1][t] = r;
        }
    }
    __syncthreads();
#pragma unroll
    for (int rb = 0; rb < 2; ++rb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb * 8 + crow + 2 * h;
            if (row >= G) continue;
            const float l = S.lsum[row];
            const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh * 4 + h * 2;               // registers i, i+1: row h, columns ccol + 4 * hh + {0, 1}
                    const int d = warp * 64 + qp * 16 + nt * 8 + ccol + 4 * hh;
                    *reinterpret_cast<float2*>(attn + (size_t) row * HD + d) =
                        make_float2(acc[rb][nt][i] * inv, acc[rb][nt][i + 1] * inv);
                }
        }
}

// launch70: like Basalt's launchers above (the shared-memory opt-in once per card, behind an atomic flag), for the m8n8k4 kernel
// ---- (Lapilli, V100) INT8 K and V: the products of the kernel above, the same of the same FP16
// operands in the same order, so the same bits, arranged so that the memory's latency hides under them. A chunk's K and V rows
// come into registers while the chunk before is computed. The scores take K's place in shared memory once its products are done:
// three blocks a multiprocessor instead of two. V lies by k-step, a dimension's four cells in one word, and the probabilities,
// times each dim group's V scale, become FP16 once, in the softmax. K's 16-byte pieces are turned by their cell's quad pair, so
// the 32 rows a warp reads at once fall in 32 banks.
constexpr int RB = (G + 7) / 8, ROWS = 8 * RB;   // the query heads in blocks of eight rows
struct SmemI8 {
    __half qh[ROWS][QS];
    union {
        uint32_t k[CH][HD / 4 + 4];
        float part[4][ROWS][CH + 4];
    };
    uint32_t v[CH / 4][HD];                 // [k-step][the order v_at gives]: cells 4 s .. 4 s + 3 of a dimension
    __half p[4][ROWS][CH + 4];              // the chunk's probabilities times the dim group's V scales
    float ks[CH][4], vs[CH][4], vup[4], qmax[THREADS / 32], alpha[16], lsum[16], mrow[16];
    long long row[2][CH];
};
static_assert(sizeof(SmemI8) <= 32 * 1024, "three blocks a multiprocessor");

// a chunk's rows as one thread holds them: 16 bytes of K and of V of four cells in a row, and a (cell, dim group)'s scales
struct GatheredI8 {
    uint4 k[4], v[4];
    float ks, vs;
};

__device__ __forceinline__ uint2 i8x4_to_h2(uint32_t x) {   // four int8 codes as two exact half2 (i8x2_to_h2's values)
    const uint32_t y = x ^ 0x80808080u;
    const uint32_t a = __byte_perm(y, 0x64646464u, 0x4140), b = __byte_perm(y, 0x64646464u, 0x4342);
    const __half2 off = __halves2half2(__float2half(1152.f), __float2half(1152.f));
    const __half2 ha = __hsub2(*reinterpret_cast<const __half2*>(&a), off), hb = __hsub2(*reinterpret_cast<const __half2*>(&b), off);
    return {*reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb)};
}

__global__ void __launch_bounds__(THREADS, 3) prompt_attn_v70_i8_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                        const int32_t* __restrict__ ids,
                                                                        const int32_t* __restrict__ steps, int n_kv_heads,
                                                                        int page_size, float scale_log2,
                                                                        float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemI8& S = *reinterpret_cast<SmemI8*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qp = (lane >> 2) & 3, jj = (lane & 3) + 4 * (lane >> 4);
    const int crow = (lane & 1) + 4 * (lane >> 4), ccol = lane & 2;

    float qm = 0.0f;   // q scaled by a power of two that puts its largest value near 2^14
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < ROWS * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        S.qh[h][d] = __float2half_rn(h < G ? q[(size_t) h * HD + d] * qup : 0.0f);
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[RB][2][8];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[rb][nt][i] = 0.0f;

    // the pool row of the selection's cell i: -1 past its end and for a page the KV streaming left non-resident
    const auto find = [&](int i) -> long long {
        if (i >= n) return -1;
        const int cell = ids[i];
        return ((long long) p.page_table[cell / page_size] * n_kv_heads + kvh) * page_size + (cell % page_size);
    };
    const int cs = t >> 4, piece = t & 15;   // this thread's cells 4 cs .. 4 cs + 3, and which 16 bytes of their rows
    const auto gather = [&](const long long* row) -> GatheredI8 {   // every load leaves before any of them is waited for
        GatheredI8 r;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const long long at = row[4 * cs + s];
            r.k[s] = r.v[s] = uint4{0, 0, 0, 0};
            if (at >= 0) {
                r.k[s] = reinterpret_cast<const uint4*>(p.k_q + at * HD)[piece];
                r.v[s] = reinterpret_cast<const uint4*>(p.v_q + at * HD)[piece];
            }
        }
        const long long at = row[t >> 2];
        r.ks = r.vs = 0.0f;
        if (at >= 0) {
            r.ks = __half2float(__ushort_as_half(p.k_scale[at * (HD / KV_Q8_GROUP) + (t & 3)]));
            r.vs = __half2float(__ushort_as_half(p.v_scale[at * (HD / KV_Q8_GROUP) + (t & 3)]));
        }
        return r;
    };
    if (t < CH) {
        S.row[0][t] = find(t);
        S.row[1][t] = find(CH + t);
    }
    __syncthreads();
    GatheredI8 in = gather(S.row[0]);
    int rbuf = 0;
    for (int c0 = 0; c0 < n; c0 += CH, rbuf ^= 1) {
        const int nh = min(CH, n - c0);
        __syncthreads();   // the last chunk's p.v is done with v and p, its softmax with the scores
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int cell = 4 * cs + s, turn = (cell >> 3) & 3;
            const uint4 x = in.k[s];
            uint4 y = turn & 1 ? uint4{x.w, x.x, x.y, x.z} : x;
            if (turn & 2) y = uint4{y.z, y.w, y.x, y.y};   // word w at (w + turn) & 3
            *reinterpret_cast<uint4*>(&S.k[cell][4 * piece]) = y;
        }
        {   // V's four rows, 16 dimensions, as 16 words of four cells: the dimensions of one n-tile of a warp's products together
            const auto word = [&](int s, int j) { return j == 0 ? in.v[s].x : j == 1 ? in.v[s].y : j == 2 ? in.v[s].z : in.v[s].w; };
            uint32_t* const to = &S.v[cs][64 * (piece >> 2) + 8 * (piece & 3)];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t a = word(0, j), b = word(1, j), c = word(2, j), d = word(3, j);
                const uint32_t lo0 = __byte_perm(a, b, 0x5140), hi0 = __byte_perm(a, b, 0x7362);
                const uint32_t lo1 = __byte_perm(c, d, 0x5140), hi1 = __byte_perm(c, d, 0x7362);
                *reinterpret_cast<uint4*>(to + 32 * (j >> 1) + 4 * (j & 1)) = {__byte_perm(lo0, lo1, 0x5410), __byte_perm(lo0, lo1, 0x7632),
                                                                             __byte_perm(hi0, hi1, 0x5410), __byte_perm(hi0, hi1, 0x7632)};
            }
        }
        S.ks[t >> 2][t & 3] = in.ks;
        S.vs[t >> 2][t & 3] = in.vs;
        __syncthreads();
        // q.k: warp w has dims [64 w, 64 w + 64), quad pair q the cells 8 q .. 8 q + 7
        float tg[RB][8];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int i = 0; i < 8; ++i) tg[rb][i] = 0.0f;
        {
            const int cell = qp * 8 + jj;
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                const uint2 b = i8x4_to_h2(S.k[cell][16 * warp + (s & ~3) + ((s + qp) & 3)]);
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
                    const uint2 a = *reinterpret_cast<const uint2*>(&S.qh[rb * 8 + jj][64 * warp + 4 * s]);
                    mma884(tg[rb], a.x, a.y, b.x, b.y);
                }
            }
        }
        float vmax = 0.0f;   // of this warp's dim group
#pragma unroll
        for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, S.vs[c][warp]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
        if (lane == 0) S.vup[warp] = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
        const float vdown = vmax * (1.0f / 16384.0f);
        if (c0 + CH < n) in = gather(S.row[rbuf ^ 1]);   // the next chunk's rows leave now
        __syncthreads();   // K is read: the scores take its place
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int cell = qp * 8 + ccol + 4 * (i >> 2) + (i & 1);
                S.part[warp][rb * 8 + crow + 2 * ((i >> 1) & 1)][cell] = tg[rb][i] * S.ks[cell][warp];
            }
        __syncthreads();
        if ((t >> 3) < ROWS) {   // the online softmax, a row to eight threads, four cells each
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const int c = sub * PER + j;
                const float sum4 = ((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c];
                x[j] = c < nh ? sum4 * qdown : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r], m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                x[j] = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                sum += x[j];
            }
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float up = S.vup[g];
                const auto w = [&](int j) { return x[j] * (S.vs[sub * PER + j][g] * up); };
                *reinterpret_cast<uint2*>(&S.p[g][r][sub * PER]) = {pack_h2(w(0), w(1)), pack_h2(w(2), w(3))};
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        if (c0 + 2 * CH < n && t < CH) S.row[rbuf][t] = find(c0 + 2 * CH + t);   // this chunk's rows were read a chunk ago
        __syncthreads();
        // p.v: warp w has dims [64 w, 64 w + 64), quad pair q its 16 dims 64 w + 16 q .. in two n-tiles; k the cells by four
        float tmp[RB][2][8];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) tmp[rb][nt][i] = 0.0f;
#pragma unroll
        for (int s = 0; s < CH / 4; ++s) {
            uint2 a[RB];
#pragma unroll
            for (int rb = 0; rb < RB; ++rb) a[rb] = *reinterpret_cast<const uint2*>(&S.p[warp][rb * 8 + jj][4 * s]);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint2 b = i8x4_to_h2(S.v[s][64 * warp + 32 * nt + 8 * qp + jj]);
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) mma884(tmp[rb][nt], a[rb].x, a[rb].y, b.x, b.y);
            }
        }
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
            const float al[2] = {S.alpha[rb * 8 + crow], S.alpha[rb * 8 + crow + 2]};
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[rb][nt][i] = fmaf(acc[rb][nt][i], al[(i >> 1) & 1], tmp[rb][nt][i] * vdown);
        }
    }
    __syncthreads();
#pragma unroll
    for (int rb = 0; rb < RB; ++rb)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = rb * 8 + crow + 2 * h;
            if (row >= G) continue;
            const float l = S.lsum[row], inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int hh = 0; hh < 2; ++hh) {
                    const int i = hh * 4 + h * 2, d = warp * 64 + qp * 16 + nt * 8 + ccol + 4 * hh;
                    *reinterpret_cast<float2*>(attn + (size_t) row * HD + d) = make_float2(acc[rb][nt][i] * inv, acc[rb][nt][i + 1] * inv);
                }
        }
}

// `kernel` over the queries, a block to each and KV head; its shared memory is opted in once a card
template <typename Kernel>
bool launch70_with(Kernel kernel, size_t bytes, std::atomic<bool>* opted, const float* q, const QsaAttnPools& pools, const int32_t* ids,
                   const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!opted[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        opted[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        kernel<<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "qsa_prompt_attn_batch (sm_70): %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

template <int KV_MODE>
bool launch70(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
              const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static std::atomic<bool> opted[64];
    if constexpr (KV_MODE == 1) return launch70_with(prompt_attn_v70_i8_kernel, sizeof(SmemI8), opted, q, pools, ids, steps, cap, s, attn, n_q, st);
    else return launch70_with(prompt_attn_v70_kernel<KV_MODE>, sizeof(Smem70<KV_MODE>), opted, q, pools, ids, steps, cap, s, attn, n_q, st);
}

// true when the current card is a Volta (sm_70 to sm_74) and BASALT_PA_V70 is not 0 (BASALT_PA_V70=0 falls back to the
// generic kernel without recompiling); the variable is read once, the compute capability once per card (a layer split can
// mix cards)
bool volta_device() {
    static const bool off = [] {
        const char* e = std::getenv("BASALT_PA_V70");
        return e != nullptr && e[0] == '0';
    }();
    if (off) return false;
    static std::atomic<int> cc[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int c = cc[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        c = 10 * major + minor;
        cc[dev].store(c, std::memory_order_release);
    }
    return c >= 70 && c < 75;
}

}  // namespace

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q80 != nullptr) {   // K8V5: Q8_0 K blocks + Q5_1 V blocks
        if (pools.v_q51 == nullptr) return false;
        return launch<7>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q4 != nullptr) {   // NVFP4: the v3 warp kernel
        if (pools.v_q4 == nullptr || !pools.kv_fp4) return false;
        if (volta_device()) return launch<5>(q, pools, ids, steps, cap, s, attn, n_q, st);   // (Lapilli, V100)
        // NVFP4 rows run on the v3 warp kernel, which decodes the code bytes into its MMA fragments at use.
        return launch_warp<KV3_NVFP4, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
    }
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        if (volta_device()) return launch70<3>(q, pools, ids, steps, cap, s, attn, n_q, st);   // (Lapilli, V100)
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        if (volta_device()) return launch70<1>(q, pools, ids, steps, cap, s, attn, n_q, st);   // (Lapilli, V100)
        return launch_warp<KV3_INT8, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    if (volta_device()) return launch70<0>(q, pools, ids, steps, cap, s, attn, n_q, st);   // (Lapilli, V100)
    return launch_warp<KV3_FP16, false>(q, pools, ids, steps, cap, s, attn, n_q, st, nullptr, nullptr);
}

bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, const float* q_full, uint16_t* out16, int64_t n_q,
                           void* stream) {
    if (n_q <= 0) return true;
    // (Lapilli, V100) a V100 runs launch70 (qsa_prompt_attn_batch) and then gate_attn, as before this entry point
    if (volta_device()) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q80) return false;   // K8V5: no gated kernel for it
    if (pools.k_q4) {   // NVFP4 rotates q in the gated kernel's prologue and the output in its epilogue
        if (pools.v_q4 == nullptr || !pools.kv_fp4) return false;
        return launch_warp<KV3_NVFP4, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
    }
    if (pools.v_q4) return false;   // hybrid K8V4: no gated kernel for it
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        return launch_warp<KV3_INT8, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    return launch_warp<KV3_FP16, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, q_full, out16);
}

}  // namespace Q4_NS
