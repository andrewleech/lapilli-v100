// include/basalt/kernels/decode_f16.hpp - (Lapilli, V100) a matrix's NVFP4 or Q8_0 blocks as FP16 values, for the prompt
// products on the FP16 tensor cores (src/dense/hgemm.hpp).
//
// The values are iq_dequant_f16's (without a scale): an NVFP4 value (a doubled E2M1 code times half its UE4M3 group scale) is
// exact in FP16; a Q8_0 value is the int8 times its block's FP16 scale, rounded once to the nearest.  iq_dequant_f16 gives a
// block of 32 threads to each 256 values and reads the codes a byte at a time: 216 GB/s of values on a V100, 6 % of a long
// prompt.  Here a thread decodes a whole group (16 NVFP4 values, 8 Q8_0 ones) with half2 arithmetic, and a block 64 of them.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// dst[0 .. n) = the FP16 values of the blocks at src, of ggml type 40 (NVFP4: 64 values in 36 bytes, src 4-byte aligned, n a
/// multiple of 64) or 8 (Q8_0: 32 in 34, 2-byte aligned, a multiple of 32).  dst 16-byte aligned.
void decode_f16(int ggml_type, const void* src, int64_t n, uint16_t* dst, void* stream);

}  // namespace basalt::kernels
