// src/kernels/cuda/iq_kernels_launch.cuh - the launch helpers of iq_kernels.cu: the format predicates, the mmvq
// and gate/up launches (with the tensor-core gate and the grid size) and the down launches.
#pragma once

#include "iq_kernels_down.cuh"
#include "iq_kernels_mma.cuh"
#include "iq_kernels_quant.cuh"

#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace basalt::kernels {
namespace {

// the types dq_dispatch dequantizes; every host entry point accepts them for every role, and a down-only format
// (e.g. IQ4_NL, Q5_1) is refused as gate/up by native_expert_supported's gu_qk, not here
bool is_iq(int t) {
    return t == 16 || t == 17 || t == 18 || t == 20 || t == 21 || t == 19 || t == 22 || t == 23 || t == 29 || t == 42 || t == 10 || t == 11 ||
           t == 12 || t == 13 || t == 14 || t == 7 || t == 6 || t == 8 || t == 39 || t == 40 || t == 46;
}
// values per block of the types the grouped expert kernels take (0 = none)
int gu_qk(int t) {
    switch (t) {
#define QK_CASE(T) case T: return Fmt<T>::qk;
        GU_FMTS(QK_CASE)
#undef QK_CASE
        default: return 0;
    }
}
int d_qk(int t) {
    switch (t) {
#define QK_CASE(T) case T: return Fmt<T>::qk;
        D_FMTS(QK_CASE)
#undef QK_CASE
        default: return 0;
    }
}

// The per-column kernels instead of the ones that decode a weight part once for every column (the same bits; tests)
bool g_old_kernels = false;
// native_expert_grouped's launches before the group stride and the fused SwiGLU (native_grouped_set_v1; tests): also
// the warp-a-row down kernel instead of native_down_sub8_kernel (the same bits)
bool g_grouped_v1 = false;
// 64-bit i-quant codebook tables staged into shared memory
constexpr bool g_stage_grid = true;
// five or six columns in one pass of six rather than of eight (the same bits)
constexpr bool g_nc6 = true;
// the grouped gate/up kernel reads the group's activations from global memory (the same bits as staging them)
constexpr bool g_gu_stage = false;
// the grid formats' gate/up rows two a warp (native_gu2_kernel), and the SwiGLU pass inside the down kernel
// (native_down2_kernel); native_grouped_set_gu2 sets it for tests.  The same bits.
int g_gu2 = 2;
// This thread's grouped calls may launch SwiGLU/down as programmatic dependents (see native_grouped_set_dependents)
inline thread_local bool t_dependents = true;
// the most block rows a grouped call launches when its caller leaves grid_groups to it (more groups take the stride;
// the same bits)
constexpr int g_dec_gy = 24;
// Whether the current device and the stream kernel's compiled image both support sm_90+ programmatic dependent
// launches and TMA/mbarrier stream stages; an sm_89 (-DPEER_ADA=ON) or sm_86/sm_80 (-DPEER_AMPERE=ON) peer card
// takes plain launches and the tile kernels.
bool sm90_usable(const void* func) {
    static std::atomic<int> ok[64];   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = ok[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       major >= 9 && cudaFuncGetAttributes(&fa, func) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        v = q && fa.ptxVersion >= 90 && fa.binaryVersion >= 90 ? 1 : 2;
        ok[dev].store(v, std::memory_order_release);
    }
    return v == 1;
}
// IQ3_XXS gate/up on int8 tensor cores (1), or only for the calls whose caller asks (2): off (0)
constexpr int g_gu_mma = 0;
thread_local int t_gu_mma_hint = 0;
// Whether native_gu_mma_kernel runs on the current device at L's shapes: int8 MMA with device code for it in this
// build, n_embd in whole chunks (rows 4-byte aligned), the shared memory without opt-in
bool gu_mma_usable(const NativeExpertLayout& L) {
    if (L.n_embd <= 0 || L.n_embd % 512 != 0 || L.n_ff % kGmRows != 0 || gu_mma_smem(L.n_embd) > 48 * 1024)
        return false;
    static std::atomic<int> ok[64];   // per device: 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = ok[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool q1 = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        const bool q2 = q1 && cudaFuncGetAttributes(&fa, native_gu_mma_kernel) == cudaSuccess;
        if (!q1 || !q2) (void) cudaGetLastError();
        v = q2 && major >= 8 && fa.ptxVersion >= 80 ? 1 : 2;
        ok[dev].store(v, std::memory_order_release);
    }
    return v == 1;
}
// iq_mmvq's IQ3_S calls of 2..8 columns with n_in % 512 == 0 on mmvq_iq3s_mma_kernel where the device runs it (the
// same bits); iq_set_mmvq_mma turns it on for tests.
bool g_mmvq_mma = false;
// the fewest columns that take it
int g_mmvq_mma_min_t = 4;
std::atomic<long> g_mmvq_mma_launches{0};
// The current device's SM count if it runs mmvq_iq3s_mma_kernel (int8 MMA with device code for it in this build),
// else 0; per device
int mmvq_mma_sms() {
    static std::atomic<int> known[64];   // 0 unknown, -1 no, else the SM count
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int major = 0, sms = 0;
        cudaFuncAttributes f1{}, f2{};
        const bool q = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                       cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                       cudaFuncGetAttributes(&f1, mmvq_iq3s_mma_kernel<1>) == cudaSuccess &&
                       cudaFuncGetAttributes(&f2, mmvq_iq3s_mma_kernel<2>) == cudaSuccess;
        if (!q) (void) cudaGetLastError();
        v = q && major >= 8 && f1.ptxVersion >= 80 && f2.ptxVersion >= 80 && sms > 0
                ? sms : -1;
        known[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}
// The single-matrix mmvq (128-thread blocks, one per 4 rows) does not stage the tables: the 2-8 KB per block cost
// more than it saved there, while the grouped expert kernels gain (bitwise the same either way).
constexpr bool g_stage_grid_mmvq = false;

template<int TY>
void launch_mmvq(const uint8_t* W, size_t rb, const block_q8_1* X, float* y, int n_in, int n_out, int ncols,
                 cudaStream_t s) {
    if constexpr (TY == 21) {
        if (g_mmvq_mma && !g_old_kernels && ncols >= std::max(2, g_mmvq_mma_min_t + (n_in > n_out ? 1 : 0)) && ncols <= kGmCols &&
            n_in % 512 == 0) {
            if (const int sms = mmvq_mma_sms()) {   // 32 rows per block while that gives every SM one, else 16
                if ((n_out + 31) / 32 >= sms)
                    launch_pdl(mmvq_iq3s_mma_kernel<2>, dim3((unsigned) ((n_out + 31) / 32)), dim3(256), 0, s, W, rb, X,
                               y, n_in, n_out, ncols);
                else
                    launch_pdl(mmvq_iq3s_mma_kernel<1>, dim3((unsigned) ((n_out + 15) / 16)), dim3(256), 0, s, W, rb, X,
                               y, n_in, n_out, ncols);
                g_mmvq_mma_launches.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }
    const dim3 grid((unsigned) ((n_out + 3) / 4)), block(32, 4);
    auto go = [&](auto kernel) { launch_pdl(kernel, grid, block, 0, s, W, rb, X, y, n_in, n_out, ncols); };
    if constexpr (!kSplit<TY>) go(mmvq_kernel<TY>);
    else if (g_old_kernels) go(mmvq_kernel<TY>);
    else if constexpr (kStageIqGrid<TY>) {
        if (!g_stage_grid_mmvq) {
            if (ncols <= 1) go(mmvq_multi_kernel<TY, 1, false>);
            else if (ncols == 2) go(mmvq_multi_kernel<TY, 2, false>);
            else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4, false>);
            else if (ncols <= 6 && g_nc6) go(mmvq_multi_kernel<TY, 6, false>);
            else go(mmvq_multi_kernel<TY, 8, false>);
            return;
        }
        if (ncols <= 1) go(mmvq_multi_kernel<TY, 1>);
        else if (ncols == 2) go(mmvq_multi_kernel<TY, 2>);
        else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4>);
        else if (ncols <= 6 && g_nc6) go(mmvq_multi_kernel<TY, 6>);
        else go(mmvq_multi_kernel<TY, 8>);
    } else {
        if (ncols <= 1) go(mmvq_multi_kernel<TY, 1>);
        else if (ncols == 2) go(mmvq_multi_kernel<TY, 2>);
        else if (ncols <= 4) go(mmvq_multi_kernel<TY, 4>);
        else if (ncols <= 6 && g_nc6) go(mmvq_multi_kernel<TY, 6>);
        else go(mmvq_multi_kernel<TY, 8>);   // 8 at a time past 8
    }
}

#include "gu2.cuh"
#include "basalt/kernels/volta_compat.cuh"

// BASALT_EXP_LB (read once): 0 the upstream kernels, 1 the down kernel at 3 blocks per SM, 2 also the gate/up kernel at 4,
// 3 the down kernel at 4 blocks per SM, the gate/up kernel unchanged
int exp_lb_level() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("BASALT_EXP_LB");
        v = (e != nullptr && *e != 0) ? std::atoi(e) : 3;   // 3 by default
        if (v < 0 || v > 3) v = 0;   // any other value: 0
    }
    return v;
}

// BASALT_GU2_MINB=1, 2, 3 or 4 (read once; Lapilli, V100): native_gu2_kernel on 5120-value rows at that many blocks
// an SM at least. Unset (or anything else): 2 on compute capability 7.x, where the 128 registers a thread then has keep
// more loads in flight (V100, a 192-expert model: +8 to +10 % in decode), kGu2MinBlocks' 3 elsewhere. The same
// arithmetic in the same order: only the register allocation changes.
int gu2_minb() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("BASALT_GU2_MINB");
        const int n = (e != nullptr && *e != 0) ? std::atoi(e) : 0;
        if (n >= 1 && n <= 4) {
            v = n;
        } else {
            int dev = 0, major = 0;
            const bool ok = cudaGetDevice(&dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
            if (!ok) (void) cudaGetLastError();
            v = ok && major == 7 ? 2 : 3;
        }
    }
    return v;
}

// BASALT_GU2_NC=6 (read once; with BASALT_GU2_MINB 1 or 2): those launches take up to 6 entries a pass instead of 3
int gu2_nc() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("BASALT_GU2_NC");
        v = (e != nullptr && e[0] == '6' && e[1] == 0) ? 6 : 3;
    }
    return v;
}

// BASALT_GU_U5=1 (3 blocks per SM) or 2 (2 blocks): the gate/up kernel with U5, read once; 0: as upstream
int gu_u5() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("BASALT_GU_U5");
        const int n = (e != nullptr && *e != 0) ? std::atoi(e) : 1;   // on by default
        v = (n == 1 || n == 2) ? n : 0;
    }
    return v;
}
template<int TG>
bool gu_u5_launch(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
                  float* gate, float* up) {
    if constexpr (TG == 12 || TG == 13) {
        const int u = gu_u5();
        if (u == 0 || (int) (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb != 160) return false;
        if (u == 2) native_gu_multi_kernel<TG, kStageIqGrid<TG>, 0, 2, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else native_gu_multi_kernel<TG, kStageIqGrid<TG>, 0, 3, true><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        return true;
    } else {
        (void) grid; (void) s; (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok; (void) X; (void) L;
        (void) gate; (void) up;
        return false;
    }
}

template<int TG>
void launch_gu(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
               const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X, const NativeExpertLayout& L,
               float* gate, float* up, bool allow_mma, bool rows2 = false, bool mxfp4_cpasync = false) {
    if constexpr (TG == 18) {
        if (allow_mma && (g_gu_mma == 1 || (g_gu_mma == 2 && t_gu_mma_hint)) && !g_old_kernels && gu_mma_usable(L)) {
            const dim3 gm((unsigned) (2 * L.n_ff / kGmRows), grid.y);
            native_gu_mma_kernel<<<gm, 256, gu_mma_smem(L.n_embd), s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L,
                                                                         gate, up);
            return;
        }
    }
    if constexpr (kGu2Q2<TG>) {
        if (allow_mma && g_gu2 && !g_old_kernels && (gu2_usable(L) || gu2_usable(L, 160))) {
            const dim3 g2((unsigned) ((2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS), grid.y);
            if (gu2_usable(L)) native_gu2_kernel<TG><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else if (gu2_minb() == 4) native_gu2_kernel<TG, TG, 160, 4><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else if (gu2_minb() == 2 && gu2_nc() == 6) native_gu2_kernel<TG, TG, 160, 2, 6><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else if (gu2_minb() == 2) native_gu2_kernel<TG, TG, 160, 2><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else if (gu2_minb() == 1 && gu2_nc() == 6) native_gu2_kernel<TG, TG, 160, 1, 6><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else if (gu2_minb() == 1) native_gu2_kernel<TG, TG, 160, 1><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else native_gu2_kernel<TG, TG, 160><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    if constexpr (TG == 40 || TG == 8) {   // (Lapilli) n_embd 1536 (NVFP4 rows of 96 calls, Q8_0 of 192): the unrolled row
        constexpr int kc6 = TG == 40 ? 96 : 192;
        if (!g_old_kernels && L.n_embd == 1536 && (int) (L.n_embd / Fmt<TG>::qk) * Fmt<TG>::ipb == kc6 && unroll1536_on()) {
            switch (experts_minb(false, TG)) {
            case 2: native_gu_multi_kernel<TG, false, kc6, 2><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 3: native_gu_multi_kernel<TG, false, kc6, 3><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            case 4: native_gu_multi_kernel<TG, false, kc6, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            default: native_gu_multi_kernel<TG, false, kc6><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            }
            return;
        }
    }
    if constexpr (TG == 40 || TG == 8 || TG == 46) {   // n_embd 2304 (NVFP4 rows of 144 calls, Q8_0 of 288): the unrolled row
        constexpr int kc = TG == 40 ? 144 : 288;
        if (!g_old_kernels && L.n_embd == 2304) {
            if constexpr (TG == 40 || TG == 8) {
                switch (experts_minb(false, TG)) {   // (Lapilli) the blocks per SM compiled for: the same bits
                case 2: native_gu_multi_kernel<TG, false, kc, 2><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 3: native_gu_multi_kernel<TG, false, kc, 3><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 4: native_gu_multi_kernel<TG, false, kc, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                default: native_gu_multi_kernel<TG, false, kc><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                }
            } else {
                native_gu_multi_kernel<TG, false, kc><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            }
            return;
        }
    }
    if constexpr (TG == 40) {   // NVFP4 n_embd 2048 (32 blocks * 4 calls = 128): the unrolled row
        if (!g_old_kernels && L.n_embd == 2048) {
            if (rows2 && L.n_ff % 2 == 0) {
                const dim3 g2((unsigned) ((L.n_ff + GU_ROWS - 1) / GU_ROWS), grid.y);
                native_gu_rows2_kernel<40, 128><<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                return;
            }
            native_gu_multi_kernel<40, false, 128><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    if constexpr (TG == 39) {
        if (allow_mma && !g_old_kernels && mxfp4_cpasync && mxfp4_gu_cpasync_usable(L)) {
            const dim3 g2((unsigned) ((2 * L.n_ff + 2 * GU_ROWS - 1) / (2 * GU_ROWS)), grid.y);
            native_gu_mxfp4_cpasync_kernel<<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        if (!g_old_kernels && L.n_embd == 2048) {
            native_gu_multi_kernel<39, false, 128><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        if (allow_mma && !g_old_kernels && mxfp4_gu_staged_usable(L)) {
            const dim3 g4((unsigned) ((2 * L.n_ff + 31) / 32), grid.y);
            native_gu_staged_kernel<<<g4, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        if (allow_mma && !g_old_kernels && mxfp4_gu_pair24_usable(L)) {   // n_embd 768: two rows a warp
            const dim3 g2((unsigned) ((2 * L.n_ff + 2 * GU_ROWS - 1) / (2 * GU_ROWS)), grid.y);
            native_gu_mxfp4_pair24_kernel<<<g2, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
    }
    const size_t sx_bytes = (size_t) kGuStageT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
    if constexpr (!kSplit<TG>) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_old_kernels) native_gu_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (g_gu_stage && sx_bytes <= 40 * 1024) {
        if constexpr (kStageIqGrid<TG>) {
            if (!g_stage_grid) {
                native_gu_multi_sx_kernel<TG, false><<<grid, 256, sx_bytes, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
                return;
            }
        }
        native_gu_multi_sx_kernel<TG><<<grid, 256, sx_bytes, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    }
    else if constexpr (kStageIqGrid<TG>) {
        if (!g_stage_grid) {
            if (exp_lb_level() == 2)   // the gate/up kernel at 4 blocks per SM
                native_gu_multi_kernel<TG, false, 0, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else
                native_gu_multi_kernel<TG, false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            return;
        }
        if (exp_lb_level() == 2)
            native_gu_multi_kernel<TG, kStageIqGrid<TG>, 0, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
        else
            native_gu_multi_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    } else if (exp_lb_level() == 2)
        native_gu_multi_kernel<TG, kStageIqGrid<TG>, 0, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
    else if (gu_u5_launch<TG>(grid, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up)) {}   // BASALT_GU_U5
    else native_gu_multi_kernel<TG><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
}

// The rows native_down_sub8_kernel takes: kDownSub8Calls calls of a split format that native_down_multi_kernel runs
// through its generic path (not the n_ff 640 paths): n_ff 2304 of 256-value blocks, or NVFP4 at n_ff 1152 or 512.
template<int TD>
bool down_sub8(const NativeExpertLayout& L) {
    if constexpr (TD == 40) return L.n_ff == 1152 || L.n_ff == 512;
    else if constexpr (TD == 8 || TD == 46) return L.n_ff == 1152 && L.n_embd == 2304;   // Q8_0 at 1152 x 2304: 144 calls
    else if constexpr (kDown40<TD> || TD == 42) return false;
    else return L.n_ff % Fmt<TD>::qk == 0 && (L.n_ff / Fmt<TD>::qk) * Fmt<TD>::ipb == kDownSub8Calls;
}

// (Lapilli) the down rows at n_ff 1536 on the unrolled row (NVFP4 96 calls, Q8_0 192), as the gate/up rows at n_embd 1536
template<int TD> bool down_u1536_ok(const NativeExpertLayout& L) {
    if constexpr (TD == 40 || TD == 8) {
        constexpr int kc6 = TD == 40 ? 96 : 192;
        return !g_grouped_v1 && L.n_ff == 1536 && (int) (L.n_ff / Fmt<TD>::qk) * Fmt<TD>::ipb == kc6 && unroll1536_on();
    } else {
        return false;
    }
}

template<int TD>
void launch_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out, bool dep = false, bool mxfp4_cpasync = false) {
    if constexpr (!kSplit<TD>) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (g_old_kernels) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (!g_grouped_v1 && down_sub8<TD>(L)) {
        const dim3 g8((unsigned) ((L.n_embd + kDownSub8Rows - 1) / kDownSub8Rows), grid.y);
        if constexpr (TD == 40) {
            if (L.n_ff == 512) {   // 32 calls a row
                if (dep) launch_dependent(native_down_sub8_kernel<40, true, 32>, g8, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_sub8_kernel<40, false, 32><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                return;
            }
        }
        // (Lapilli) the blocks per SM compiled for, at NVFP4 and Q8_0 (the same bits), measured at n_ff 1152 (512: above, as upstream)
        const int mb = (TD == 40 || TD == 8) ? experts_minb(true, TD) : 0;
#define DOWN_MB(M) \
        if (dep) launch_dependent(native_down_sub8_mb_kernel<TD, true, M>, g8, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
        else native_down_sub8_mb_kernel<TD, false, M><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        bool done = false;
        if constexpr (TD == 40 || TD == 8) {
            done = mb >= 1 && mb <= 4;
            if (mb == 1) { DOWN_MB(1) }
            else if (mb == 2) { DOWN_MB(2) }
            else if (mb == 3) { DOWN_MB(3) }
            else if (mb == 4) { DOWN_MB(4) }
        }
#undef DOWN_MB
        if (!done) {   // the original launch bounds
            if (dep) launch_dependent(native_down_sub8_kernel<TD, true>, g8, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else native_down_sub8_kernel<TD><<<g8, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
    }
    else if (down_u1536_ok<TD>(L)) {   // (Lapilli) n_ff 1536: the unrolled row, at the bounds below (the same bits)
        if constexpr (TD == 40 || TD == 8) {
            constexpr int kc6 = TD == 40 ? 96 : 192;
            const int lb = exp_lb_level();
            if (dep) {
                if (lb == 3) launch_dependent(native_down_multi_kernel<TD, true, 4, kc6>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else if (lb >= 1) launch_dependent(native_down_multi_kernel<TD, true, 3, kc6>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else launch_dependent(native_down_multi_kernel<TD, true, 1, kc6>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            } else if (lb == 3) {
                native_down_multi_kernel<TD, false, 4, kc6><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            } else if (lb >= 1) {
                native_down_multi_kernel<TD, false, 3, kc6><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            } else {
                native_down_multi_kernel<TD, false, 1, kc6><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            }
        }
    }
    else if constexpr (TD == 39) {   // upstream: MXFP4 rows at n_ff 2048 unrolled (KC 128; MINB 1, Lapilli's parameter order)
        if (!g_grouped_v1 && mxfp4_cpasync && mxfp4_down_cpasync_usable(L)) {
            const dim3 gd16((unsigned) ((L.n_embd + 15) / 16), grid.y);
            if (L.n_ff == 2304) {
                if (dep) launch_dependent(native_down_mxfp4_cpasync_kernel<72, true>, gd16, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_mxfp4_cpasync_kernel<72, false><<<gd16, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            } else {
                if (dep) launch_dependent(native_down_mxfp4_cpasync_kernel<64, true>, gd16, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                else native_down_mxfp4_cpasync_kernel<64, false><<<gd16, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            }
            return;
        }
        if (!g_grouped_v1 && L.n_ff == 2048) {
            if (dep) launch_dependent(native_down_multi_kernel<39, true, 1, 128>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else native_down_multi_kernel<39, false, 1, 128><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return;
        }
        if (mxfp4_down_staged_usable(L)) {
            if (dep) launch_dependent(native_down_staged_kernel<true>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            else native_down_staged_kernel<false><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            return;
        }
        if (dep) launch_dependent(native_down_multi_kernel<39, true>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else native_down_multi_kernel<39><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if (dep) {   // BASALT_EXP_LB >= 1: the down kernel at 3 blocks per SM (at 4 for level 3)
        if (exp_lb_level() == 3)
            launch_dependent(native_down_multi_kernel<TD, true, 4>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else if (exp_lb_level() >= 1)
            launch_dependent(native_down_multi_kernel<TD, true, 3>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else
            launch_dependent(native_down_multi_kernel<TD, true>, grid, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if (exp_lb_level() == 3)
        native_down_multi_kernel<TD, false, 4><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (exp_lb_level() >= 1)
        native_down_multi_kernel<TD, false, 3><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else native_down_multi_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace
}  // namespace basalt::kernels
