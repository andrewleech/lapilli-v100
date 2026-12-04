// src/kernels/cuda/window_gemm_v70.hpp - (Lapilli, V100) window_gemm.hpp's Format::Q8Cols (window_gemm_v70.cu).
#pragma once

#include "basalt/kernels/window_gemm.hpp"

namespace basalt::kernels::wgemm::v70 {

/// gemm() of a Format::Q8Cols call.
void gemm(const Call& c, const void* act, int T, void* stream);

/// For q8_cols_window_test: the plan of many rows (1) or of few (2) whatever the call's; 0: the call's.
void force_plan(int plan);

}  // namespace basalt::kernels::wgemm::v70
