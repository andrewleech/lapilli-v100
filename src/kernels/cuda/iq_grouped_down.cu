// src/kernels/cuda/iq_grouped_down.cu - the grouped experts' down rows (iq_kernels_files.hpp).
#include "iq_kernels_files.hpp"
#include "iq_kernels_v100.hpp"

#include "gu2.cuh"   // the dependent launch
#include "iq_kernels_down.cuh"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

// a down kernel as a programmatic dependent (its DEP form), or plain
template<typename... KArgs, typename... Args>
void launch_down_kernel(void (*dependent)(KArgs...), void (*plain)(KArgs...), dim3 grid, cudaStream_t s, bool dep, Args... args) {
    if (dep) launch_dependent(dependent, grid, s, args...);
    else plain<<<grid, 256, 0, s>>>(args...);
}

// (Lapilli) native_down_multi_kernel's rows of KC calls (0: any), at the blocks an SM BASALT_EXP_LB says: 4 by default, the same bits
template<int TD, int KC, typename... Args>
void launch_down_rows(dim3 grid, cudaStream_t s, bool dep, Args... args) {
    const int lb = iq_files::exp_lb_level();
    if (lb == 3) launch_down_kernel(native_down_multi_kernel<TD, true, 4, KC>, native_down_multi_kernel<TD, false, 4, KC>, grid, s, dep, args...);
    else if (lb >= 1) launch_down_kernel(native_down_multi_kernel<TD, true, 3, KC>, native_down_multi_kernel<TD, false, 3, KC>, grid, s, dep, args...);
    else launch_down_kernel(native_down_multi_kernel<TD, true, 1, KC>, native_down_multi_kernel<TD, false, 1, KC>, grid, s, dep, args...);
}

template<int TD>
void launch_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                 const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq, const NativeExpertLayout& L,
                 float* out, bool dep, bool old_kernels, bool v1) {
    if constexpr (!kSplit<TD>) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (old_kernels) native_down_kernel<TD><<<grid, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if (!v1 && down_sub8<TD>(L)) {
        const dim3 g8((unsigned) ((L.n_embd + kDownSub8Rows - 1) / kDownSub8Rows), grid.y);
        if constexpr (TD == 40) {
            if (L.n_ff == 512) {   // 32 calls a row
                launch_down_kernel(native_down_sub8_kernel<40, true, 32>, native_down_sub8_kernel<40, false, 32>, g8, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
                return;
            }
        }
        // (Lapilli) the blocks per SM compiled for, at NVFP4 and Q8_0 (the same bits), measured at n_ff 1152 (512: above, as upstream)
        if constexpr (TD == 40 || TD == 8) {
            const auto bounded = [&](auto dependent, auto plain) {
                launch_down_kernel(dependent, plain, g8, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
            };
            switch (iq_files::experts_minb(true, TD)) {
            case 1: bounded(native_down_sub8_mb_kernel<TD, true, 1>, native_down_sub8_mb_kernel<TD, false, 1>); return;
            case 2: bounded(native_down_sub8_mb_kernel<TD, true, 2>, native_down_sub8_mb_kernel<TD, false, 2>); return;
            case 3: bounded(native_down_sub8_mb_kernel<TD, true, 3>, native_down_sub8_mb_kernel<TD, false, 3>); return;
            case 4: bounded(native_down_sub8_mb_kernel<TD, true, 4>, native_down_sub8_mb_kernel<TD, false, 4>); return;
            default: break;   // the original launch bounds
            }
        }
        launch_down_kernel(native_down_sub8_kernel<TD, true>, native_down_sub8_kernel<TD>, g8, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else if (!v1 && down_u1536_ok<TD>(L)) launch_down_rows<TD, down_u1536_calls<TD>>(grid, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    else if constexpr (TD == 39) {   // the MXFP4 kernels of iq_kernels.cu come first (launch_down_mxfp4)
        if (!v1 && L.n_ff == 2048)
            launch_down_kernel(native_down_multi_kernel<39, true, 1, 128>, native_down_multi_kernel<39, false, 1, 128>, grid, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        else
            launch_down_kernel(native_down_multi_kernel<39, true>, native_down_multi_kernel<39>, grid, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    else launch_down_rows<TD, 0>(grid, s, dep, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
}

}  // namespace

namespace iq_files {

void grouped_down(dim3 grid, cudaStream_t s, const unsigned long long* grp_ptr, const int32_t* grp_start,
                  const int32_t* n_groups, const int32_t* ent_dst, const void* hq, const NativeExpertLayout& L, float* out,
                  bool dep, bool old_kernels, bool v1) {
    switch (L.d_type) {
#define DOWN_CASE(T)                                                                                                     \
    case T:                                                                                                             \
        launch_down<T>(grid, s, grp_ptr, grp_start, n_groups, ent_dst, (const block_q8_1*) hq, L, out, dep, old_kernels, v1); \
        break;
        D_FMTS(DOWN_CASE)
#undef DOWN_CASE
        default: basalt::log::error("basalt", "native_expert_grouped: down type %d", L.d_type); std::exit(1);
    }
}

void load_grouped_down() { cuda_launch::load_module<native_down_multi_kernel<GGML_TYPE_IQ4_XS>>(); }

}  // namespace iq_files
}  // namespace basalt::kernels
