// src/kernels/cuda/iq_kernels_v100.hpp - (Lapilli) what the grouped experts' kernels run with on a V100: the blocks an SM they are
// compiled for, the unrolled rows, the V100's own NVFP4 kernel.  Host code, one copy for iq_kernels.cu (the gate/up rows) and
// iq_grouped_down.cu (the down rows).  Every choice gives the same bits.
#pragma once

#include "basalt/core/diag.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/volta_card.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels::iq_files {

// BASALT_EXP_LB (read once): 0 the upstream kernels, 1 the down kernel at 3 blocks per SM, 2 also the gate/up kernel at 4,
// 3 the down kernel at 4 blocks per SM, the gate/up kernel unchanged
inline int exp_lb_level() {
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
inline int gu2_minb() {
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
inline int gu2_nc() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("BASALT_GU2_NC");
        v = (e != nullptr && e[0] == '6' && e[1] == 0) ? 6 : 3;
    }
    return v;
}

// BASALT_GU_U5=1 (3 blocks per SM) or 2 (2 blocks): the gate/up kernel with U5, read once; 0: as upstream
inline int gu_u5() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("BASALT_GU_U5");
        const int n = (e != nullptr && *e != 0) ? std::atoi(e) : 1;   // on by default
        v = (n == 1 || n == 2) ? n : 0;
    }
    return v;
}

// (Lapilli, V100) The blocks per SM the experts' kernels at n_embd 2304 / n_ff 1152 are compiled for (their launch bounds),
// gate/up and down: on a V100 the gate/up rows of Q8_0 take 166 registers a thread (one block an SM), NVFP4's 80 (three).
// The bound changes the registers and the schedule only: the same arithmetic, so the same bits. Measured on a V100
// (a model's kernels parity test, gate/up + SwiGLU + down, 8 experts a row, against the original bounds): NVFP4 at 1 / 4
// rows 85.4 / 215.3 us, gate/up at 4 blocks 82.6 / 205.3, down at 2 80.9 / 204.2; Q8_0 145.4 / 351.0, gate/up at 2
// 123.4 / 297.2, down at 1 136.9 / 334.5. The defaults by format: gate/up 4 (NVFP4) or 2 (Q8_0), down 2 or 1. BASALT_EXPERTS_MINB="g,d" sets both formats: g 1 to 4 (1: gate/up's original bounds), d 0 to 4 (0: down's
// original bounds, none); "1,0" is the code before. native_grouped_set_minb chooses for tests.
inline int g_minb_gu = 0, g_minb_down = 0;   // 0: as the environment says
// (Lapilli, V100) gate/up at n_embd 1536 (a model's latent width) on the unrolled row, as at 2304: NVFP4 rows of 96 calls, Q8_0 of
// 192, every weight load of a lane issued before its first dot (the same calls in the same order: the same bits).
// BASALT_EXPERTS_U1536=0 keeps the generic row; native_grouped_set_unroll1536: 0 as the environment says, 1 off, 2 on (tests)
inline int g_u1536 = 0;
inline bool unroll1536_on() {
    static const bool env_on = [] { const char* e = std::getenv("BASALT_EXPERTS_U1536"); return !(e && e[0] == '0' && e[1] == 0); }();
    return g_u1536 == 0 ? env_on : g_u1536 == 2;
}
inline int experts_minb(bool down, int type) {
    static int env[2] = {-1, -1};
    if (env[0] < 0) {
        env[0] = env[1] = 0;
        const char* e = std::getenv("BASALT_EXPERTS_MINB");
        if (e != nullptr && e[0] >= '1' && e[0] <= '4' && e[1] == ',' && e[2] >= '0' && e[2] <= '4' && e[3] == 0) {
            env[0] = e[0] - '0';
            env[1] = e[2] - '0' + 10;   // + 10: set (down 0 is a value)
        }
    }
    const int t = down ? g_minb_down : g_minb_gu;   // tests: > 0 the bound (down: 10 + bound)
    if (t > 0) return down ? t - 10 : t;
    if (down ? env[1] > 0 : env[0] > 0) return down ? env[1] - 10 : env[0];
    return down ? (type == 40 ? 2 : 1) : (type == 8 ? 2 : 4);
}

// (Lapilli) --exp gu_rows2=1 or 0: two rows a warp for the small windows (native_gu_rows2_kernel). Not by default on a V100 until it is
// measured there
inline bool gu_rows2_on() {
    static const bool on = basalt::core::exp_flag("gu_rows2", basalt::volta::card() ? 0 : 1) != 0;
    return on;
}

// Whether native_experts_v70_kernel (iq_kernels_down.cuh) takes a call's NVFP4 experts: a V100's, of 2304 values a gate row and 1152 a down row (or 2816 and 704:
// a MoE of 26B with 128 experts a layer), from
// kEv70Entries entries (three rows of eight experts; in a decode window, a layer's gate and up then down, us, before it / with it: 3 rows
// 86 + 55 / 83 + 49, 4: 107 + 68 / 99 + 59, 6: 147 + 92 / 133 + 80; at 1 and 2 rows 39 + 25 / 43 + 25 and 62 + 37 / 64 + 37).
// BASALT_EXPERTS_V70=0 (read once): never; native_grouped_set_experts_v70 (tests): 1 never, 2 always, 0 as the environment says
inline constexpr int kEv70Entries = 24;
inline constexpr int kEv70EntriesNarrow = 8;   // 2816 and 704: from one row (us, the gate, up and down rows, before it / with it: 66 / 62 at 1
                                        // row, 110 / 100 at 2, 163 / 143 at 3, 271 / 235 at 7, 487 / 373 at 16)
inline int g_experts_v70 = 0;
inline bool ev70_takes(const NativeExpertLayout& L, int64_t cap_entries) {
    static const bool env_on = [] { const char* e = std::getenv("BASALT_EXPERTS_V70"); return !(e && e[0] == '0' && e[1] == 0); }();
    if (L.gu_type != 40 || L.up_type != 40 || L.d_type != 40) return false;
    if (!(L.n_embd == 2304 && L.n_ff == 1152) && !(L.n_embd == 2816 && L.n_ff == 704)) return false;
    if (g_experts_v70 != 0) return g_experts_v70 == 2;
    if (!env_on || cap_entries < (L.n_ff == 704 ? kEv70EntriesNarrow : kEv70Entries)) return false;
    static std::atomic<int> major[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int m = major[dev].load(std::memory_order_relaxed);
    if (m == 0) {
        if (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || m <= 0) {
            (void) cudaGetLastError();
            m = -1;
        }
        major[dev].store(m, std::memory_order_relaxed);
    }
    return m == 7;
}

}  // namespace basalt::kernels::iq_files
