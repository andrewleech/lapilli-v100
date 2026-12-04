// include/basalt/kernels/head_index_build.hpp - (Lapilli, V100) building the index of a drafter's head (head_index.hpp), on the host
// and through cuBLAS.
#pragma once

#include "basalt/kernels/head_index.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels {

/// Whether a Q8_0 head of `rows` x `cols` can have an index, and the device bytes of one (the most its tiles can take).
bool head_index_fits(int64_t rows, int64_t cols);
size_t head_index_bytes(int64_t rows, int64_t cols);

/// Builds the index of the Q8_0 head `head` (device) in `mem` (head_index_bytes, device): spherical k-means on the FP16
/// tensor cores (cuBLAS), the tiles, their centres.  About a second for 248,320 rows of 2,048; its scratch (about 130 MiB
/// there) is freed at the end.  The same head gives the same index.  `recent`: of the rows a pick always scores, the ones kept for
/// the latest tokens (kHeadRecent, or 0).  False with `why` set when it could not (no room, a cuBLAS error), `ix` untouched.
bool build_head_index(const void* head, int64_t rows, int64_t cols, void* mem, HeadIndex& ix, std::string& why, int recent = 0);

}  // namespace basalt::kernels
