// include/basalt/kernels/moe_hgemm.hpp - (Lapilli, V100) a prompt chunk's routed-expert products on the FP16 tensor cores.
//
// A V100 has no FP4 or INT8 tensor cores; its strength is FP16 with FP32 accumulation.  An NVFP4 weight is a doubled
// E2M1 code (|k| <= 12, two significant bits) times half its UE4M3 group scale (four significant bits, 2^-10 to 240): the
// product has at most six significant bits and lies within FP16's normal range, so the weight becomes an FP16 value
// EXACTLY (the expert's FP32 tensor scale is applied to the output, as the MMQ path does).  The activations are rounded to
// FP16 once (saturated to its finite range).  So the products run as plain FP16 matrix products accumulated in FP32 over
// the whole row, without the q8_1 rounding of the activations and without reading the accumulators every 16 values.
//
// The weights are decoded tile by tile into shared memory, so each expert's NVFP4 bytes are read from memory as they are
// (no FP16 copy of the experts).  Every output value is the same sequence of tensor-core steps along its row, in the same
// order, whatever the other rows of its tile and however many rows its expert has in the chunk: a row's bits do not
// depend on its chunk (choice "C"; moe_hgemm_parity checks it).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::moe_hgemm {

/// Rows of an output tile (one expert's rows), output columns of a tile, and values of a step along the row (one NVFP4
/// block of 64 values).
constexpr int kTileRows = 64;
constexpr int kTileCols = 128;
constexpr int kStep = 64;

/// The most tiles a chunk of `rows` grouped rows over `n_expert` experts can take (each expert's last tile may be part
/// full): the grid of `run`.
inline int max_tiles(int64_t rows, int n_expert) { return (int) (rows / kTileRows) + n_expert; }

/// A tile's rows: the grouped rows row .. row + rows - 1, all of one expert (rows 0: no tile).
struct Tile {
    int32_t expert, row, rows, pad;
};
/// tiles [max_tiles]: each expert's rows kTileRows at a time, the experts in order, then tiles of no rows, from bounds
/// [n_expert + 1] (the first grouped row of each expert, moe::group's).  Both on the device; n_expert at most 1024.
void plan(const int32_t* bounds, int n_expert, Tile* tiles, int max_tiles, void* stream);

/// a16[i][c] = x[tok[i]][c] as FP16 (round to nearest, saturated to +-65504), for i < rows and c < cols; `x` rows `ldx`
/// floats apart, a16 rows `cols` values apart.  cols a multiple of 8.  tok null: x[i][c] (the chunk's token rows as they
/// are, once each, for products that read them through Product::a_rows).
void gather_f16(const float* x, int64_t ldx, const int32_t* tok, int64_t rows, int64_t cols, uint16_t* a16, void* stream);

/// One launch over the experts of a chunk: for the grouped rows i of expert e (those of its tiles),
/// y[ids[i]][c] = scale_e * sum_k a16[i][k] w_e[c][k] for c < w_rows, k < w_cols, where w_e is the NVFP4 matrix
/// [w_rows][w_cols] at base + e * expert_bytes + w_off (rows of w_cols / 64 blocks of 36 bytes: four UE4M3 group scales,
/// then 32 code bytes, group s keeping value j in the low nibble of byte 8 s + j and value j + 8 in the high one), and
/// scale_e is 1 or, with tail_m >= 0, the expert's FP32 tail value tail_m (the tail at base + e * expert_bytes + tail_off).
/// ids null: y row i.  w_rows a multiple of kTileCols, w_cols of kStep; a16 rows `lda` values apart, y rows `ldy` values.
/// a_rows [rows] (device): grouped row i reads a16 row a_rows[i] in place of row i (the pairs of a token share its row).
/// blobs [n_expert] (device): expert e's bytes are at blobs[e] in place of base + e * expert_bytes (experts anywhere on the card).
struct Product {
    const uint16_t* a16 = nullptr;
    int64_t lda = 0;
    const int32_t* a_rows = nullptr;
    const uint8_t* base = nullptr;
    size_t expert_bytes = 0;
    const unsigned long long* blobs = nullptr;
    size_t w_off = 0;
    int w_rows = 0, w_cols = 0;
    const Tile* tiles = nullptr;   // [max_tiles], device (plan)
    int max_tiles = 0;             // max_tiles(rows, n_expert)
    const int32_t* ids = nullptr;
    float* y = nullptr;
    uint16_t* y16 = nullptr;   // in place of y: the rows as FP16 (round to nearest, saturated), ldy values apart
    int64_t ldy = 0;
    size_t tail_off = 0;
    int tail_m = -1;
};
void run(const Product& p, void* stream);

/// h16[i][k] = silu(g s_gate) (u s_up) as FP16 (saturated), with g = gu[i][k], u = gu[i][ff + k] and {s_gate, s_up} the
/// FP32 tail of row i's expert (row_expert[i], its tail at base + e * expert_bytes + tail_off): the SwiGLU of the MMQ path
/// without the down matrix's scale, which `run` applies to the down product's output instead (an FP16 row must not carry
/// a small tensor scale into FP16's subnormal range).  gu FP32 [rows][2 ff]; ff a multiple of 2.
/// `caps`: the softcapped SwiGLU when either cap is > 0, h = gate_softcap tanh(g / gate_softcap) sigmoid(g)
/// up_softcap tanh(u / up_softcap) of the tail-scaled g and u (a cap of 0 leaves its factor as it is): moe_mmq.hpp's
/// SwigluForm, the native kernels' expression, again without s_down; `gelu`: the gate is GELU in its tanh form instead (the
/// native kernels' expression, without s_down; no caps).  `live` (device): the rows from *live on are left alone (a sort that
/// leaves out the pairs another card computes counts the rest in its last bound).  `blobs`: Product::blobs.
struct SwigluCaps {
    float gate_softcap = 0.0f, up_softcap = 0.0f;
    bool gelu = false;
};
void swiglu_f16(const float* gu, int64_t rows, int ff, const int32_t* row_expert, const uint8_t* base, size_t expert_bytes,
                size_t tail_off, uint16_t* h16, void* stream, const SwigluCaps& caps = {}, const int32_t* live = nullptr,
                const unsigned long long* blobs = nullptr);

/// BASALT_MOE_HGEMM=0 turns the FP16 expert products off (the grouped MMQ products run, as before); read once.
bool enabled();
/// The fewest rows of a chunk that run the FP16 expert products (BASALT_MOE_HGEMM_ROWS, default kDefaultRows); read once.
constexpr int kDefaultRows = 64;
int min_rows();

}  // namespace basalt::kernels::moe_hgemm
