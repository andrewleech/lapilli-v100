// src/models/qwen4exp/kernels/dec_moe_peer.hpp - the peer window kernel's builds: each returns its kernel's address for dec_moe.cu
// to launch.  A build differs from another in the blocks a multiprocessor holds, in the architecture, or (Lapilli) in the Q2_0
// gate/up rows, which a pack without them does not pay for.
#pragma once

namespace basalt::kernels {
/// The experts over q8_1 rows, nothing else.  (Lapilli) `q2`: Q2_0 gate/up rows two a warp as well.
const void* dm_peer_fn_rings(bool q2);
/// The same with the GDN mixer split's item.
const void* dm_peer_fn_mix(bool q2);
const void* dm_peer_fn_rings_q2();
const void* dm_peer_fn_mix_q2();
/// The EXL3/STQ experts over float rows as well, for a pack that has them: two blocks a multiprocessor.
/// (Lapilli) null on a V100, whose peer card takes no such experts (its cp.async staging).
const void* dm_peer_fn_exl3();
/// The experts on the tensor-core tiles (the a-variant architecture; no Q2_0), without and with the mixer split's item.
const void* dm_peer_fn_tile(bool mix);
/// Dynamic shared memory the tile builds' items take.
int dm_peer_tile_smem();
}  // namespace basalt::kernels
