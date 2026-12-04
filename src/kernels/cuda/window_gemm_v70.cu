// src/kernels/cuda/window_gemm_v70.cu - (Lapilli, V100) window_gemm.hpp's Format::Q8Cols: a decode window's products on a card
// without bf16 multiplies nor int8 tensor cores.  One launch takes every matrix of the call: a block its rows of one matrix, a
// lane a chain of a row (CH of them), a whole K block of 32 values a step (two 16-byte loads of codes, an fp16 scale, dp4a: the
// integer dot is exact, and needs no shuffle), four steps' weights on their way at any time.  A block rounds the window's bf16
// rows to int8 itself, each 32 values by their own scale, into its shared memory, while its first weights are on their way (a
// kernel of its own for it took five microseconds before every product).  A row's sums are its own, in an order that depends on
// the call's matrices only: the bits of a row in a window are those of the row alone.
#include "window_gemm_v70.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <utility>

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/weight_load.cuh"
#include "basalt/log.hpp"

namespace basalt::kernels::wgemm::v70 {
namespace {

constexpr int kCols = 8;                  // the columns of a launch, if its block's shared memory holds them
constexpr int kAhead = 4;                 // the steps whose weights are loaded ahead
constexpr size_t kSmemMost = 96 * 1024;   // a block's shared memory, opted in

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "window gemm (V100): %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
[[noreturn]] void refuse(const char* what, const Call& c) {
    basalt::log::error("basalt", "window gemm (V100): %s (%lld x %lld)", what, (long long) c.m[0].rows, (long long) c.K);
    std::exit(1);
}

__device__ __forceinline__ float bf16_of(uint32_t low16) { return __uint_as_float(low16 << 16); }

struct Seg {
    const uint8_t* w;          // int8 codes [rows][K]
    const __half* sc;          // their scales [K / 32][ld_sc]
    const float* scale;        // the matrix's scalar, or a row's
    const float* row_scales;
    float* y;
    uint16_t* y16;
    int64_t ld_y;
    int rows, ld_sc, end;      // end: the blocks of the matrices up to this one
};
struct Args {
    Seg seg[kMaxMatrices];
    const uint16_t* act;       // the group's rows [NC][K], bf16
    int K, epi;
};
template <class T>
__device__ __forceinline__ T of(const Args& a, int s, T Seg::*m) {
    return s == 0 ? a.seg[0].*m : s == 1 ? a.seg[1].*m : a.seg[2].*m;
}

template <int NC, int WARPS, int CH>
__global__ void __launch_bounds__(WARPS * 32) q8_cols_kernel(const Args a) {
    extern __shared__ __align__(16) char smem[];
    constexpr int kRowsPerWarp = 32 / CH;
    const int tid = (int) threadIdx.x, lane = tid & 31, ch = lane & (CH - 1), bx = (int) blockIdx.x;
    const int K = a.K, nb = K / 32, steps = (nb + CH - 1) / CH, mine = (nb - 1 - ch) / CH + 1;   // the chain's blocks
    int4* const xs = reinterpret_cast<int4*>(smem);                                      // [steps][NC][CH chains] 32 codes
    float* const xd = reinterpret_cast<float*>(smem + (size_t) NC * steps * CH * 32);    // [steps][NC][CH chains]
    const int s = bx < a.seg[0].end ? 0 : bx < a.seg[1].end ? 1 : 2;
    const int first = s == 0 ? 0 : s == 1 ? a.seg[0].end : a.seg[1].end;
    const int rows = of(a, s, &Seg::rows), ld_sc = of(a, s, &Seg::ld_sc);
    const int row = (bx - first) * (WARPS * kRowsPerWarp) + (tid >> 5) * kRowsPerWarp + lane / CH;
    const bool valid = row < rows;
    const int r = valid ? row : rows - 1;
    const int4* wc = reinterpret_cast<const int4*>(of(a, s, &Seg::w) + (size_t) r * K) + 2 * ch;   // a step: 2 CH of them
    const __half* ws = of(a, s, &Seg::sc) + (size_t) ch * ld_sc + r;                                // a step: CH ld_sc
    const size_t sstep = (size_t) CH * ld_sc;
    int4 q0[kAhead], q1[kAhead];
    __half qd[kAhead];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
        const int tj = min(j, mine - 1);
        q0[j] = basalt::volta::ldg_weight(wc + 2 * CH * tj);
        q1[j] = basalt::volta::ldg_weight(wc + 2 * CH * tj + 1);
        qd[j] = __ldg(ws + sstep * tj);
    }
    {   // the activations: 8 values of a K block a lane, four lanes a block, four blocks' loads at a time.  d = the largest / 127,
        // codes rounded to nearest (in the low bits of the value plus 1.5 2^23)
        const int q = lane & 3, blocks = NC * (K / 32);
        const unsigned four = 0xfu << (lane & ~3);
        constexpr int kStride = WARPS * 8, kAtOnce = 4;
        for (int g0 = tid >> 2; g0 < blocks; g0 += kAtOnce * kStride) {
            uint4 u[kAtOnce];
#pragma unroll
            for (int j = 0; j < kAtOnce; ++j) {
                const int g = min(g0 + j * kStride, blocks - 1);
                u[j] = __ldg(reinterpret_cast<const uint4*>(a.act + (size_t) (g % NC) * K + (size_t) (g / NC) * 32) + q);
            }
#pragma unroll
            for (int j = 0; j < kAtOnce; ++j) {
                const int g = g0 + j * kStride;
                if (g >= blocks) break;
                const float x0 = bf16_of(u[j].x & 0xffffu), x1 = bf16_of(u[j].x >> 16), x2 = bf16_of(u[j].y & 0xffffu), x3 = bf16_of(u[j].y >> 16);
                const float x4 = bf16_of(u[j].z & 0xffffu), x5 = bf16_of(u[j].z >> 16), x6 = bf16_of(u[j].w & 0xffffu), x7 = bf16_of(u[j].w >> 16);
                float amax = fmaxf(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
                                   fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
                amax = fmaxf(amax, __shfl_xor_sync(four, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(four, amax, 2));
                const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                const auto code = [&](float x) { return __float_as_uint(fmaf(x, id, 12582912.0f)); };
                const uint32_t lo = __byte_perm(__byte_perm(code(x0), code(x1), 0x0040), __byte_perm(code(x2), code(x3), 0x0040), 0x5410);
                const uint32_t hi = __byte_perm(__byte_perm(code(x4), code(x5), 0x0040), __byte_perm(code(x6), code(x7), 0x0040), 0x5410);
                const int b = g / NC, at = (b / CH * NC + g % NC) * CH + b % CH;
                reinterpret_cast<int2*>(xs + 2 * at)[q] = make_int2((int) lo, (int) hi);
                if (q == 0) xd[at] = amax * (1.0f / 127.0f);
            }
        }
    }
    __syncthreads();
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
#pragma unroll 1
    for (int t0 = 0; t0 < steps; t0 += kAhead) {
#pragma unroll
        for (int j = 0; j < kAhead; ++j) {
            const int t = t0 + j;
            if (t >= mine) break;
            const int4 w0 = q0[j], w1 = q1[j];
            const float dw = __half2float(qd[j]);
            const int tn = min(t + kAhead, mine - 1);   // the last steps load the last one again: no branch
            q0[j] = basalt::volta::ldg_weight(wc + 2 * CH * tn);
            q1[j] = basalt::volta::ldg_weight(wc + 2 * CH * tn + 1);
            qd[j] = __ldg(ws + sstep * tn);
            const int4* xl = xs + (size_t) (t * NC * CH + ch) * 2;
            const float* dl = xd + t * NC * CH + ch;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int4 x0 = xl[2 * CH * c], x1 = xl[2 * CH * c + 1];
                int v = DP4A(w0.x, x0.x, 0);
                v = DP4A(w0.y, x0.y, v);
                v = DP4A(w0.z, x0.z, v);
                v = DP4A(w0.w, x0.w, v);
                v = DP4A(w1.x, x1.x, v);
                v = DP4A(w1.y, x1.y, v);
                v = DP4A(w1.z, x1.z, v);
                v = DP4A(w1.w, x1.w, v);
                acc[c] = fmaf(__fmul_rn(dw, dl[CH * c]), (float) v, acc[c]);
            }
        }
    }
    const float* row_scales = of(a, s, &Seg::row_scales);
    const float* scale = of(a, s, &Seg::scale);
    const float f = row_scales ? row_scales[r] : scale ? *scale : 1.0f;
    const int64_t ld_y = of(a, s, &Seg::ld_y);
    float* const y = of(a, s, &Seg::y);
    uint16_t* const y16 = of(a, s, &Seg::y16);
#pragma unroll
    for (int c = 0; c < NC; ++c) {   // the chains by pairs, the pairs by pairs, at the row's lane 0
        float sum = acc[c];
#pragma unroll
        for (int o = 1; o < CH; o <<= 1) sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, o));
        if (!valid || ch != 0) continue;
        const float v = __fmul_rn(f, sum);
        const size_t o = (size_t) c * (size_t) ld_y + (size_t) row;
        if (a.epi == (int) Epilogue::Store) y[o] = v;
        else if (a.epi == (int) Epilogue::Add) y[o] += v;
        else y16[o] = __bfloat16_as_ushort(__float2bfloat16_rn(bf16_of(y16[o]) + v));   // AddBf16: the add in fp32, rounded once
    }
}

// The plan of a call, by its rows and nothing else (the chains are the order of its sums): 64 rows a block, whose warps share the
// block's activations, four chains a row; a product of few rows, whose blocks are too few for the card, in blocks of 16 rows
// of eight chains, half as many steps a row.  On a V100, us, one column and seven, the first / the second: [2048 + 2048 + 4096 x
// 2816] 37 / 37 and 43 / 58, [2816 x 2176] 13 / 12 and 18 / 22, [1024 x 4096] 17 / 11 and 25 / 20, [1024 x 5632] 25 / 16 and
// 35 / 27.
struct Plan {
    int warps, chains;
};
constexpr int kFewRows = 2048;
constexpr Plan kMany{8, 4}, kFew{4, 8};

using Fn = void (*)(const Args);
template <int W, int CH, int... N>
Fn pick(int nc, std::integer_sequence<int, N...>) {
    static const Fn t[] = {q8_cols_kernel<N + 1, W, CH>...};
    return t[nc - 1];
}
Fn kernel_for(int nc, bool few) {
    using Cols = std::make_integer_sequence<int, kCols>;
    return few ? pick<kFew.warps, kFew.chains>(nc, Cols{}) : pick<kMany.warps, kMany.chains>(nc, Cols{});
}

// the kernels' shared-memory opt-in, once a device
void raise_smem(const Call& c) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (raised[dev & 63].load(std::memory_order_acquire)) return;
    for (int n = 1; n <= kCols; ++n)
        for (bool few : {false, true})
            if (cudaFuncSetAttribute((const void*) kernel_for(n, few), cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemMost) != cudaSuccess)
                refuse("the shared-memory opt-in", c);
    raised[dev & 63].store(true, std::memory_order_release);
}
std::atomic<int> forced{0};

}  // namespace

void force_plan(int plan) { forced.store(plan, std::memory_order_relaxed); }

void gemm(const Call& c, const void* act, int T, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    if (c.n < 1 || c.n > kMaxMatrices) refuse("matrices", c);
    if (c.epi == Epilogue::SwiGLU || c.act_out) refuse("a SwiGLU product", c);
    if (c.K % kQ8ColsK != 0 || c.K > (1 << 20)) refuse("K is not a multiple of 128", c);
    if (((uintptr_t) act & 15) != 0) refuse("unaligned activations", c);
    const int K = (int) c.K;
    Args a{};
    a.K = K;
    a.epi = (int) c.epi;
    int rows_all = 0;
    for (int i = 0; i < c.n; ++i) {
        const Matrix& m = c.m[i];
        if (m.rows < 1 || m.rows > (1 << 30) || !m.w || m.scales || ((uintptr_t) m.w & 15) != 0) refuse("a matrix", c);
        if (c.epi == Epilogue::AddBf16 ? !m.y16 : !m.y) refuse("no output", c);
        rows_all += (int) m.rows;
    }
    bool few = rows_all < kFewRows;
    if (const int f = forced.load(std::memory_order_relaxed)) few = f == 2;
    const Plan p = few ? kFew : kMany;
    const int wide = (K + 32 * p.chains - 1) / (32 * p.chains) * (32 * p.chains);
    const size_t row_bytes = (size_t) (wide + wide / 8);   // of a block's shared memory
    const int cols = (int) std::min<size_t>(kCols, kSmemMost / row_bytes);
    if (cols < 1) refuse("a row past a block's shared memory", c);
    raise_smem(c);
    for (int t0 = 0; t0 < T; t0 += cols) {
        const int nc = std::min(cols, T - t0);
        const size_t smem = (size_t) nc * row_bytes;
        const int per = p.warps * (32 / p.chains);
        int end = 0;
        for (int i = 0; i < kMaxMatrices; ++i) {
            const Matrix& m = c.m[std::min(i, c.n - 1)];
            if (i < c.n) end += (int) ((m.rows + per - 1) / per);
            Seg& s = a.seg[i];
            s.w = m.w;
            s.ld_sc = (int) q8_cols_ld(m.rows);
            s.sc = reinterpret_cast<const __half*>(m.w + m.rows * c.K);
            s.scale = m.scale;
            s.row_scales = m.row_scales;
            s.ld_y = m.ld_y;
            s.y = m.y ? m.y + (size_t) t0 * (size_t) m.ld_y : nullptr;
            s.y16 = m.y16 ? m.y16 + (size_t) t0 * (size_t) m.ld_y : nullptr;
            s.rows = (int) m.rows;
            s.end = end;
        }
        a.act = static_cast<const uint16_t*>(act) + (size_t) t0 * (size_t) K;
        const Fn fn = kernel_for(nc, few);
        fn<<<(unsigned) end, (unsigned) (p.warps * 32), smem, st>>>(a);
    }
    check("the products");
}

}  // namespace basalt::kernels::wgemm::v70
