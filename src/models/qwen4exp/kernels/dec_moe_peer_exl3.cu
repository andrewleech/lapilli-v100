// src/models/qwen4exp/kernels/dec_moe_peer_exl3.cu - the peer window kernel for packs with EXL3/STQ experts (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "basalt/core/cuda_cc.hpp"
#include "dec_moe_peer.hpp"

#if BASALT_CUDA_CC == 70
namespace basalt::kernels {
const void* dm_peer_fn_exl3() { return nullptr; }   // (Lapilli) the peer's EXL3 rows are staged by cp.async: not on a V100
}  // namespace basalt::kernels
#else
#define DM_PEER_EXL3 1
#include "dec_moe_peer_exl3.cuh"
#include "dec_moe_peer.cuh"

namespace basalt::kernels {
const void* dm_peer_fn_exl3() { return (const void*) dm_peer_kernel<true, true, false, true>; }
}  // namespace basalt::kernels
#endif
