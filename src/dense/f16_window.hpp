// src/dense/f16_window.hpp - (Lapilli, V100) --fp16-weights: the Q8_0 matrices' products on resident FP16 copies, cuBLAS
// on the FP16 tensor cores instead of dense_mmvq's int8 dp4a.  The two give different last bits, so a model uses one of
// them for every window, chosen at start and never by slot count or window size.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>

namespace basalt::dense {

class Model;
struct Linear;

struct F16Window;
struct F16WindowDeleter {
    void operator()(F16Window* p) const;
};
using F16WindowPtr = std::unique_ptr<F16Window, F16WindowDeleter>;

/// The FP16 copies of the Q8_0 matrices of `m`'s layers and head (not the drafters'), with their cuBLAS handles: sets
/// Model::f16 and those matrices' Linear::f16.  Once the weights have landed, before any window.  False, with `err`, when
/// they cannot be made: more than `room` bytes of the card, layers split between cards, or a card with FP4 tensor cores.
bool f16_window_load(Model& m, uint64_t room, std::string& err);

/// Whether a window of T rows runs its products on FP16 (those of the matrices with a copy, Linear::f16).
bool f16_window_rows(const Model& m, int T);

/// y [T][l.rows] (ld = l.rows) = l.scale * W . x for the FP16 rows x16 [T][l.cols]; l.f16 not null.  Capturable, and may run
/// on m.ffn_side beside another on the window's stream.
void f16_product(Model& m, const Linear& l, const uint16_t* x16, float* y, int T, cudaStream_t s);

}  // namespace basalt::dense
