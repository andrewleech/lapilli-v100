// src/models/qwen4exp/kernels/dec_moe_peer_mix_q2.cu - (Lapilli) the same with Q2_0 gate/up rows (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_mix_q2() { return (const void*) dm_peer_kernel<true, true>; }
}  // namespace basalt::kernels
