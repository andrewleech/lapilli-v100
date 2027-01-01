// src/models/qwen4exp/kernels/dec_moe_peer_mix.cu - the peer window kernel with the GDN mixer split's item (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_mix(bool q2) { return q2 ? dm_peer_fn_mix_q2() : (const void*) dm_peer_kernel<false, true>; }
}  // namespace basalt::kernels
