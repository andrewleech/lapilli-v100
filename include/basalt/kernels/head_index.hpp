// include/basalt/kernels/head_index.hpp - (Lapilli, V100) a drafter's pick from the rows of the head that can hold it.
//
// A drafting step needs one token: the best of the head's rows for one hidden row.  Reading them all took two thirds of a
// step on a V100 (the A3B's 248,320 rows as an NVFP4 copy of 286 MiB: 389 of about 600 us).  The pick is a proposal the
// whole head verifies, so the output does not depend on it, and the rows that can hold it come from an inverted file index
// (maximum inner product search over clusters):
//   built once, at load, from the Q8_0 head (head_index_build.hpp): spherical k-means, about a cluster per 64 rows; each
//       cluster's rows cut into tiles of up to kHeadTile; a tile's centre the mean of its rows, kept as NVFP4 blocks; the
//       tiles dealt to blocks of kHeadSlots in cluster order, so that a cluster's tiles go to different blocks;
//   a pick, one launch: each block scores its tiles' centres, takes its best head_index_top and scores their rows in the Q8_0
//       head (the bits dense_mmvq gives those rows) with kHeadHot of the head's first rows, a BPE vocabulary's most frequent
//       tokens (a few of them, far from any other row, made most of the misses of an index alone), or of the tokens its
//       conversation used last (head_recent.hpp); the last block to finish merges the blocks' best rows (ties to the lower
//       id) and their sums.
// On 8,000 recorded steps of the A3B's drafter (code, JSON, prose, five languages) the pick is the Q8_0 head's best row
// 99.4 % of the time (99.7 % weighted by its chance, always at a chance above 0.995), where the NVFP4 copy's was 97.1 %; it
// takes 48 us, the Q8_0 head's product alone 640 (dense_head_index_parity).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

constexpr int kHeadTile = 32;        // rows a tile
constexpr int kHeadSlots = 128;      // tiles a block
constexpr int kHeadHot = 32;         // rows a block always scores (the head's first: a BPE vocabulary's most frequent tokens)
constexpr int kHeadRecent = 512;     // of those, the last ones: a conversation's latest tokens, with an index that has them
constexpr int kHeadMaxBlocks = 128;
/// The tiles a block scores the rows of.  A narrow head keeps its tokens' directions less apart, and its rows cost little: with
/// three tiles the pick of a head of 262,144 x 1,024 was its best row 93.6 % of the time, with six 96.9 %.
inline constexpr int head_index_top(int64_t cols) { return cols <= 1024 ? 6 : 3; }

struct HeadIndex {
    const void* head = nullptr;      // the Q8_0 rows ([rows][cols] as ggml blocks)
    const void* centres = nullptr;   // [blocks * kHeadSlots][cols] as ggml NVFP4 blocks (without a tensor scale: one for all)
    const int32_t* ids = nullptr;    // [blocks * kHeadSlots][kHeadTile]: a tile's rows, -1 past them
    float* part = nullptr;           // [blocks][4]: the blocks' best rows and sums
    uint32_t* ticket = nullptr;      // zero between picks
    int blocks = 0;                  // 0: no index
    int cols = 0;
    int hot = 0;                     // the head's rows below it are in no tile: block b scores its kHeadHot from b kHeadHot on
    // a conversation's latest tokens (head_recent.hpp), scored after the first `hot` rows: [kHeadRecent] (-1: none), and a bit a row
    // of the head, set for them: a tile leaves them out (null: the index has none)
    const int32_t* recent = nullptr;
    const uint32_t* recent_bits = nullptr;
};

/// What changes in HeadIndex::recent: entry i of `slot` takes `now` (-1: none), `old` (-1: none) leaves the bits.
constexpr int kHeadRecentBatch = 64;
struct HeadRecentBatch {
    int n = 0;
    int32_t slot[kHeadRecentBatch], old[kHeadRecentBatch], now[kHeadRecentBatch];   // slot -1: only `old` leaves
};
/// Applies it on `stream`: every `old` first, then every `now`.
void head_recent_apply(int32_t* recent, uint32_t* bits, const HeadRecentBatch& u, void* stream);

/// Whether a head of `cols` columns can have an index (the widths the pick is compiled for).
inline constexpr bool head_index_cols(int64_t cols) {
    return cols == 1024 || cols == 2048 || cols == 2560 || cols == 4096 || cols == 5120;
}

/// The pick of one row: `xq` its activations (dense_quantize_q8 or dense_norm_quantize of ONE row).  Writes what
/// row_logprobs writes for a row's likeliest token, the sums over the rows scored: out[0] its log probability, out[1] the
/// logsumexp, out[2] its id (int bits), out[3] its log probability; the same four to `host` (mapped host memory; null: not).
/// One launch on `stream`; capturable.
void head_index_pick(const HeadIndex& ix, const void* xq, float* out, float* host, void* stream);

// ---------------------------------------------------------------- the build (device pointers; rows as Q8_0 blocks)
/// inv[r] = 1 / |row r|.
void head_inv_norms(const void* head, int64_t rows, int64_t cols, float* inv, void* stream);
/// best[r] = the column of row r's largest value in y [n][k] (ties to the lower column).
void head_argmax(const float* y, int n, int k, int32_t* best, void* stream);
/// Row c of `dst` ([k][cols] fp16): the sum of the rows order[off[c] .. off[c + 1]) times their inv, scaled to length 1.
void head_unit_means(const void* head, int64_t cols, const float* inv, const int32_t* order, const int32_t* off, int k,
                     uint16_t* dst, void* stream);
/// Row c of `dst` ([k] rows of Q8_0 blocks): the mean of the rows order[off[c] .. off[c + 1]) (none: zeros).
void head_means_q8(const void* head, int64_t cols, const int32_t* order, const int32_t* off, int k, void* dst, void* stream);

}  // namespace basalt::kernels
