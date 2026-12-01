// include/basalt/models/deepseek41/prefill_attn.hpp - tensor-core sparse MQA for prompt chunks.
#pragma once

#include "basalt/models/deepseek41/attn.hpp"

namespace basalt::models::deepseek41 {

/// sparse_mqa with the scores and the weighted sum on fp16 tensor cores (fp32 accumulate, fp32 softmax). Same
/// arguments, workspace and result layout as sparse_mqa; the latents are the caches' (Fp8 window and Fp4 compressed,
/// whose values are exact in fp16, or F16 both). Queries and the softmax weights are rounded to fp16.
void sparse_mqa_tc(const MqaArgs& a, float* workspace, void* stream);

/// (Lapilli) The V100's sparse_mqa_tc: Basalt's earlier kernels on Volta's tensor cores (WMMA), each chunk of keys a partial
/// in the workspace (sparse_mqa's layout), then merged with the sink; sparse_mqa_tc sends a V100 here
/// (prefill_attn_v70.cu). attn_batch.cpp gives it 64 tokens a call, as before, and their partials' workspace.
void sparse_mqa_tc_v70(const MqaArgs& a, float* workspace, void* stream);
/// (Lapilli) Whether the current card takes sparse_mqa_tc_v70: a Volta card (compute capability 7.x), read once per card.
bool mqa_v70_card();

}  // namespace basalt::models::deepseek41
