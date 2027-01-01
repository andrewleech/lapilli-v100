// src/kernels/cuda/gdn_prompt_v70.hpp - (Lapilli, V100) a prompt chunk's gated delta net on Volta's own tensor cores
// (gdn_prompt_v70.cu), for gdn_prompt.cu.
#pragma once

#include "basalt/kernels/gdn_prompt.hpp"

#include <cstdint>

namespace basalt::kernels {

/// What gdn_work_bytes gives on a V100: a packet of every block of 16 tokens and key head, all of the chunk's at once (upstream's
/// kernels go through a chunk in slices of 2,048 tokens, and need a slice's).
uint64_t gdn_work_bytes_v70(int64_t T, int v_heads);

/// gdn_recurrence (gdn_prompt.hpp) on a V100: the convolution, the recurrence, the closing norm and the convolution's history after the
/// chunk.  y: the output before the norm in FP32, [T][v_heads][128]; work: gdn_work_bytes(T) bytes; conv_w aligned to 16 bytes.
void gdn_recurrence_v70(float* state, float* history, const float* qkv, const float* conv_w, const float* gate, const float* beta,
                        const float* z, const float* gamma, float eps, void* work, float* y, uint16_t* y16, int64_t T, void* stream,
                        GdnGate act, float* yn, int v_heads);

}  // namespace basalt::kernels
