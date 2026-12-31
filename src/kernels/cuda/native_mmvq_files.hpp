// src/kernels/cuda/native_mmvq_files.hpp - what native_mmvq.cu and native_mmvq_kquant.cu (its calls of 2 to 8 columns for
// Q4_K, Q5_K and Q6_K) share.
#pragma once

#include "basalt/kernels/cuda_launch.hpp"

#include <cstdlib>

namespace basalt::kernels::mmvq_files {

/// native_mmvq's launch for ggml_type 12, 13 or 14 and 2 to 8 columns, the arguments checked by the caller.
void launch_kquant_columns(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           void* stream);

/// (Lapilli) BASALT_MULTI_V70 (native_mmvq.hpp): 1, 2 or 4 rows a warp, -1: the device decides, 0: off (the default).
inline int multi_v70 = [] {
    const char* e = std::getenv("BASALT_MULTI_V70");
    if (e == nullptr || *e == 0) return 0;
    if (e[0] == 'a' && e[1] == 'u' && e[2] == 't' && e[3] == 'o' && e[4] == 0) return -1;
    const int r = std::atoi(e);
    return (r == 1 || r == 2 || r == 4) ? r : 0;
}();

void load_mmvq();
void load_kquant_columns();
/// Every entry point that launches passes through this.
inline void load_modules() { cuda_launch::load_together<load_mmvq, load_kquant_columns>(); }

}  // namespace basalt::kernels::mmvq_files
