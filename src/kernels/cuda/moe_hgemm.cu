// src/kernels/cuda/moe_hgemm.cu - (Lapilli, V100) see include/basalt/kernels/moe_hgemm.hpp.
//
// One block computes a 64 x 128 tile of one expert's output: 64 of its grouped rows times 128 rows of its NVFP4 matrix,
// along the whole row, a step of 64 values (one NVFP4 block) at a time.  Each step, the block's 256 threads put the
// step's activations (FP16, as gather_f16 or swiglu_f16 left them) and the 128 weight rows' block, decoded to FP16
// (dense_decode.cuh's fp4_frags: code x scale, exact), into shared memory, then its eight warps multiply them with
// WMMA (16 x 16 x 16, FP32 accumulators), each warp a 32 x 32 of the tile.  The next step's bytes are loaded into
// registers while the tensor cores work.  Each output value is accumulated over the steps and their 16-value slices in
// one fixed order, the same for every row: its bits do not depend on the tile it lands in or its expert's row count.
// Tried and removed: 64 x 256 tiles, each warp a 32 x 64, the steps in two buffers (one barrier a step, the next
// step decoded while the tensor cores multiply), a thread a weight row: 158 registers and 92 160 bytes of shared memory, one
// block an SM; the same bits, but slower: a chunk of the A3B's experts 8.29 ms against 7.46 (nvprof: this kernel 31.6 TFLOPS
// on gate/up, 30.8 on down), the A3B's prompts 5 to 10 % slower (4 096 tokens 4 722 against 5 045 tok/s, 64 tokens 822
// against 914): two blocks an SM hide the decoding and the loads better than one double-buffered block.
#include "basalt/kernels/moe_hgemm.hpp"

#include "basalt/kernels/dense_decode.cuh"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdlib>

namespace basalt::kernels::moe_hgemm {
namespace {

using namespace nvcuda;

constexpr int kThreads = 256;
constexpr int kLd = kStep + 8;     // a shared row: 72 halves (144 bytes), so consecutive rows start on other banks
constexpr int kStageLd = 20;       // the epilogue's 16 x 16 staging, rows of 20 floats (80 bytes)
constexpr float kFp16Max = 65504.0f;

static_assert(kTileRows == 64 && kTileCols == 128 && kStep == 64 && kThreads == 256, "the thread maps of product_kernel");

struct Tiles {
    __half a[kTileRows][kLd];   // the step's activations: tile row r, values k .. k + 63
    __half b[kTileCols][kLd];   // the step's weights: matrix row c0 + n, values k .. k + 63 (the B operand, column-major)
};
static_assert(sizeof(Tiles) >= 8 * 16 * kStageLd * sizeof(float), "the epilogue's staging fits in the tiles");

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) { return __ldg(reinterpret_cast<const uint32_t*>(p)); }

// an FP32 as FP16 bits as elementwise.cu's to_f16_sat_kernel does (f16_bits.hpp, saturated to the finite range): a NaN goes
// through as a NaN, never laundered into a finite value
__device__ __forceinline__ uint32_t h16(float v) {
    if (v == v) v = fminf(fmaxf(v, -kFp16Max), kFp16Max);
    return f16_from_f32(v);
}
__device__ __forceinline__ uint32_t h16x2(float lo, float hi) { return h16(lo) | (h16(hi) << 16); }

__global__ void __launch_bounds__(kThreads, 2) product_kernel(const Product p) {
    __shared__ __align__(128) unsigned char raw[sizeof(Tiles)];   // WMMA's pointers: 32-byte aligned (rows of 16 x 144 bytes)
    Tiles& sm = *reinterpret_cast<Tiles*>(raw);
    // the tile of rows (blockIdx.x, the tile of columns, runs fastest: neighbours share rows)
    const int4 tile = __ldg(reinterpret_cast<const int4*>(p.tiles) + blockIdx.y);
    const int e = tile.x, r0 = tile.y, rows = tile.z;
    if (rows == 0) return;
    const int c0 = blockIdx.x * kTileCols;
    const size_t row_bytes = (size_t) (p.w_cols / 64) * 36;
    const uint8_t* expert = p.blobs != nullptr ? reinterpret_cast<const uint8_t*>(__ldg(p.blobs + e)) : p.base + (size_t) e * p.expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;   // the warp's 32 x 32: rows 32 wm, columns 32 wn
    const int live = rows > 32 * wm + 16 ? 2 : rows > 32 * wm ? 1 : 0;   // its 16-row pieces that hold a row (most tiles of an expert's last rows are part empty)

    // a step's loads: A two 16-byte words (rows ar and ar + 32, values ac .. ac + 7), B half a weight row's block
    // (row br, groups 2 bh and 2 bh + 1: their scale word and 16 code bytes)
    const int ar = tid >> 3, ac = (tid & 7) * 8;
    const int br = tid >> 1, bh = tid & 1;
    const bool ok0 = ar < rows, ok1 = ar + 32 < rows;
    // the two activation rows a thread loads: grouped rows r0 + ar and r0 + ar + 32, or the rows a_rows names for them
    const int64_t ia0 = !ok0 ? 0 : p.a_rows != nullptr ? __ldg(p.a_rows + r0 + ar) : r0 + ar;
    const int64_t ia1 = !ok1 ? 0 : p.a_rows != nullptr ? __ldg(p.a_rows + r0 + ar + 32) : r0 + ar + 32;
    const __half* a0 = reinterpret_cast<const __half*>(p.a16) + (size_t) ia0 * p.lda + ac;
    const __half* a1 = reinterpret_cast<const __half*>(p.a16) + (size_t) ia1 * p.lda + ac;
    const uint8_t* wrow = expert + p.w_off + (size_t) (c0 + br) * row_bytes;
    uint4 ra0 = make_uint4(0, 0, 0, 0), ra1 = make_uint4(0, 0, 0, 0);
    uint32_t rs = 0, rc[4];

    auto load = [&](int k) {
        if (ok0) ra0 = __ldg(reinterpret_cast<const uint4*>(a0 + k));
        if (ok1) ra1 = __ldg(reinterpret_cast<const uint4*>(a1 + k));
        const uint8_t* blk = wrow + (size_t) (k / 64) * 36;
        rs = ld_u32(blk);
#pragma unroll
        for (int i = 0; i < 4; ++i) rc[i] = ld_u32(blk + 4 + 16 * bh + 4 * i);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sm.a[ar][ac]) = ra0;
        *reinterpret_cast<uint4*>(&sm.a[ar + 32][ac]) = ra1;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int grp = 2 * bh + g;
            const unsigned s2 = nvfp4_scale_h2((rs >> (8 * grp)) & 0xFFu);
            unsigned lo0[2], hi0[2], lo1[2], hi1[2];
            fp4_frags(rc[2 * g], s2, lo0, hi0);       // the group's bytes 0-3: values 0-3 and 8-11
            fp4_frags(rc[2 * g + 1], s2, lo1, hi1);   // its bytes 4-7: values 4-7 and 12-15
            *reinterpret_cast<uint4*>(&sm.b[br][16 * grp]) = make_uint4(lo0[0], lo0[1], lo1[0], lo1[1]);
            *reinterpret_cast<uint4*>(&sm.b[br][16 * grp + 8]) = make_uint4(hi0[0], hi0[1], hi1[0], hi1[1]);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    const int steps = p.w_cols / kStep;
    load(0);
    for (int s = 0; s < steps; ++s) {
        __syncthreads();   // the last step's fragments are read
        store();
        __syncthreads();
        if (s + 1 < steps) load((s + 1) * kStep);
#pragma unroll
        for (int kk = 0; kk < kStep; kk += 16) {
            if (live == 0) break;
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (i < live) wmma::load_matrix_sync(fa[i], &sm.a[32 * wm + 16 * i][kk], kLd);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(fb[j], &sm.b[32 * wn + 16 * j][kk], kLd);
#pragma unroll
            for (int i = 0; i < 2; ++i)
                if (i < live) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
                }
        }
    }
    __syncthreads();   // the tiles are free: each warp stages its 16 x 16 pieces there

    const float scale = p.tail_m >= 0 ? *reinterpret_cast<const float*>(expert + p.tail_off + 4 * (size_t) p.tail_m) : 1.0f;
    float* stage = reinterpret_cast<float*>(raw) + warp * 16 * kStageLd;
    // every store of a warp writes whole 32-byte sectors: FP32 rows two at a time (8 apart), four values a lane; FP16 ones eight
    const int lane = tid & 31;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (i >= live) continue;
            wmma::store_matrix_sync(stage, acc[i][j], kStageLd, wmma::mem_row_major);
            __syncwarp();
            if (p.y16 != nullptr) {
                const int lr = lane >> 1, lc = (lane & 1) * 8, rr = 32 * wm + 16 * i + lr;
                if (rr < rows) {
                    const int gi = r0 + rr, yr = p.ids != nullptr ? __ldg(p.ids + gi) : gi;
                    const float4 v0 = *reinterpret_cast<const float4*>(stage + lr * kStageLd + lc);
                    const float4 v1 = *reinterpret_cast<const float4*>(stage + lr * kStageLd + lc + 4);
                    *reinterpret_cast<uint4*>(p.y16 + (size_t) yr * p.ldy + c0 + 32 * wn + 16 * j + lc) =
                        make_uint4(h16x2(v0.x * scale, v0.y * scale), h16x2(v0.z * scale, v0.w * scale), h16x2(v1.x * scale, v1.y * scale),
                                   h16x2(v1.z * scale, v1.w * scale));
                }
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int lr = (lane >> 2) + 8 * h, lc = (lane & 3) * 4, rr = 32 * wm + 16 * i + lr;
                    if (rr < rows) {
                        const int gi = r0 + rr, yr = p.ids != nullptr ? __ldg(p.ids + gi) : gi;
                        float4 v = *reinterpret_cast<const float4*>(stage + lr * kStageLd + lc);
                        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
                        *reinterpret_cast<float4*>(p.y + (size_t) yr * p.ldy + c0 + 32 * wn + 16 * j + lc) = v;
                    }
                }
            }
            __syncwarp();
        }
}

__global__ void __launch_bounds__(1024) plan_kernel(const int32_t* __restrict__ bounds, int n, Tile* __restrict__ tiles, int max_tiles) {
    __shared__ int32_t s[1024];
    const int e = threadIdx.x;
    int lo = 0, hi = 0;
    if (e < n) {
        lo = bounds[e];
        hi = bounds[e + 1];
    }
    s[e] = (hi - lo + kTileRows - 1) / kTileRows;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {   // inclusive scan
        const int32_t v = e >= o ? s[e - o] : 0;
        __syncthreads();
        s[e] += v;
        __syncthreads();
    }
    const int first = e > 0 ? s[e - 1] : 0, total = s[blockDim.x - 1];
    for (int t = first, r = lo; r < hi; ++t, r += kTileRows) tiles[t] = Tile{e, r, min(kTileRows, hi - r), 0};
    for (int t = total + e; t < max_tiles; t += blockDim.x) tiles[t] = Tile{0, 0, 0, 0};
}

__global__ void gather_kernel(const float* __restrict__ x, int64_t ldx, const int32_t* __restrict__ tok, int64_t cols,
                              uint16_t* __restrict__ a16) {
    const int64_t i = blockIdx.x;
    const float* src = x + (size_t) (tok != nullptr ? __ldg(tok + i) : i) * ldx;
    uint16_t* dst = a16 + (size_t) i * cols;
    for (int64_t c = 8 * (int64_t) threadIdx.x; c < cols; c += 8 * (int64_t) blockDim.x) {
        const float4 v0 = *reinterpret_cast<const float4*>(src + c), v1 = *reinterpret_cast<const float4*>(src + c + 4);
        *reinterpret_cast<uint4*>(dst + c) = make_uint4(h16x2(v0.x, v0.y), h16x2(v0.z, v0.w), h16x2(v1.x, v1.y), h16x2(v1.z, v1.w));
    }
}

// the softcapped SwiGLU of one value: moe_mmq.cu's swiglu_kernel<true> (the native kernels' expression), without s_down
__device__ __forceinline__ float swiglu_capped(float g, float u, float cg, float cu) {
    const float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
    const float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
    return __fmul_rn(__fmul_rn(gc, 1.0f / (1.0f + expf(-g))), uc);
}

// GELU's tanh form times up, as iq_kernels.cu's gelu_q8_1_entries_kernel
__device__ __forceinline__ float gelu_gate(float g, float u) {
    return __fmul_rn(0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g))), u);
}

enum class Form { Silu, Capped, Gelu };
template <Form FORM>
__global__ void swiglu_kernel(const float* __restrict__ gu, int64_t rows, int ff, const int32_t* __restrict__ row_expert,
                              const uint8_t* __restrict__ base, size_t expert_bytes, size_t tail_off, uint32_t* __restrict__ h,
                              float cg, float cu, const int32_t* __restrict__ live, const unsigned long long* __restrict__ blobs) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // a pair of values
    const int64_t pairs = ff / 2;
    if (i >= rows * pairs) return;
    const int64_t r = i / pairs, k = 2 * (i % pairs);
    if (live != nullptr && r >= __ldg(live)) return;   // a pair the sort left out (another card's): nothing to read
    const float* row = gu + (size_t) r * 2 * ff;
    const float2 g = *reinterpret_cast<const float2*>(row + k), u = *reinterpret_cast<const float2*>(row + ff + k);
    const int e = __ldg(row_expert + r);
    const uint8_t* expert = blobs != nullptr ? reinterpret_cast<const uint8_t*>(__ldg(blobs + e)) : base + (size_t) e * expert_bytes;
    const float* tail = reinterpret_cast<const float*>(expert + tail_off);
    const float sg = __ldg(tail), su = __ldg(tail + 1);
    const float g0 = g.x * sg, g1 = g.y * sg;   // as moe_mmq.cu's swiglu_kernel, without its s_down
    if constexpr (FORM == Form::Capped) {
        h[i] = h16x2(swiglu_capped(g0, u.x * su, cg, cu), swiglu_capped(g1, u.y * su, cg, cu));
    } else if constexpr (FORM == Form::Gelu) {
        h[i] = h16x2(gelu_gate(g0, u.x * su), gelu_gate(g1, u.y * su));
    } else {
        const float h0 = g0 / (1.0f + __expf(-g0)) * (u.x * su), h1 = g1 / (1.0f + __expf(-g1)) * (u.y * su);
        h[i] = h16x2(h0, h1);
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "moe_hgemm %s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

void refuse(const char* what) {
    basalt::log::error("basalt", "moe_hgemm: %s", what);
    std::abort();
}

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == 0) return fallback;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    return end != nullptr && *end == 0 && n >= 0 && n <= (1 << 20) ? (int) n : fallback;
}

}  // namespace

void plan(const int32_t* bounds, int n_expert, Tile* tiles, int max_tiles, void* stream) {
    if (n_expert <= 0 || n_expert > 1024) refuse("plan: 1 to 1024 experts");
    int threads = 32;
    while (threads < n_expert) threads *= 2;
    plan_kernel<<<1, threads, 0, (cudaStream_t) stream>>>(bounds, n_expert, tiles, max_tiles);
    check("plan");
}

void gather_f16(const float* x, int64_t ldx, const int32_t* tok, int64_t rows, int64_t cols, uint16_t* a16, void* stream) {
    if (rows <= 0) return;
    if (cols % 8 != 0 || ldx % 4 != 0 || (uintptr_t) x % 16 != 0 || (uintptr_t) a16 % 16 != 0) refuse("gather_f16: alignment");
    gather_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, ldx, tok, cols, a16);
    check("gather_f16");
}

void run(const Product& p, void* stream) {
    if (p.max_tiles <= 0) return;
    if (p.w_rows % kTileCols != 0 || p.w_cols % kStep != 0 || p.lda % 8 != 0 || p.ldy % 4 != 0 || p.tiles == nullptr || (uintptr_t) p.tiles % 16 != 0 ||
        (uintptr_t) p.a16 % 16 != 0 || (uintptr_t) p.y % 16 != 0 || (uintptr_t) p.y16 % 16 != 0 || (p.y16 != nullptr && p.ldy % 8 != 0) || (uintptr_t) p.base % 4 != 0 || p.expert_bytes % 4 != 0 ||
        p.w_off % 4 != 0 || (p.tail_m >= 0 && (p.tail_off % 4 != 0 || p.tail_m > 3)))
        refuse("run: shapes or alignment");
    product_kernel<<<dim3((unsigned) (p.w_rows / kTileCols), (unsigned) p.max_tiles), kThreads, 0, (cudaStream_t) stream>>>(p);
    check("run");
}

void swiglu_f16(const float* gu, int64_t rows, int ff, const int32_t* row_expert, const uint8_t* base, size_t expert_bytes,
                size_t tail_off, uint16_t* h16, void* stream, const SwigluCaps& caps, const int32_t* live,
                const unsigned long long* blobs) {
    if (rows <= 0) return;
    if (ff % 2 != 0 || (uintptr_t) gu % 8 != 0 || (uintptr_t) h16 % 4 != 0 || tail_off % 4 != 0) refuse("swiglu_f16: shapes");
    const int64_t n = rows * (ff / 2);
    const unsigned grid = (unsigned) ((n + 255) / 256);
    uint32_t* h = reinterpret_cast<uint32_t*>(h16);
    const cudaStream_t s = (cudaStream_t) stream;
    const bool capped = caps.gate_softcap > 0.0f || caps.up_softcap > 0.0f;
    if (caps.gelu && capped) refuse("swiglu_f16: GELU has no caps");
    if (caps.gelu)
        swiglu_kernel<Form::Gelu><<<grid, 256, 0, s>>>(gu, rows, ff, row_expert, base, expert_bytes, tail_off, h, 0.0f, 0.0f, live, blobs);
    else if (capped)
        swiglu_kernel<Form::Capped><<<grid, 256, 0, s>>>(gu, rows, ff, row_expert, base, expert_bytes, tail_off, h, caps.gate_softcap,
                                                         caps.up_softcap, live, blobs);
    else
        swiglu_kernel<Form::Silu><<<grid, 256, 0, s>>>(gu, rows, ff, row_expert, base, expert_bytes, tail_off, h, 0.0f, 0.0f, live, blobs);
    check("swiglu_f16");
}

bool enabled() {
    static const bool on = env_int("BASALT_MOE_HGEMM", 1) != 0;
    return on;
}

int min_rows() {
    static const int rows = env_int("BASALT_MOE_HGEMM_ROWS", kDefaultRows);
    return rows;
}

}  // namespace basalt::kernels::moe_hgemm
