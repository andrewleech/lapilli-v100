// include/basalt/kernels/window_segs.hpp - a batch window's segments as kernels see them: which rows of one call belong to
// which conversation (docs/architecture/batching.md). Header-only; a model's kernels take it by value in their arguments, beside
// each segment's cache addresses.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define BASALT_SEGS_HD __host__ __device__
#else
#define BASALT_SEGS_HD
#endif

namespace basalt::kernels {

#if defined(BASALT_SMALL_KERNEL_ARGS)
// (Lapilli, V100: CMakeLists.txt) 16 segments a call, as before upstream's 64: the kernels that take a call's segments by value
// (gqa_attn's DecSegs, 3,152 bytes here against 12,560) keep their arguments under the 4 KB the V100's driver needs in a
// captured stream
constexpr int kWindowSegsMax = 16;   ///< segments one call holds at most
#else
constexpr int kWindowSegsMax = 64;   ///< segments one call holds at most
#endif
/// Segments of a batch window in device-resident and host-side tables, which are not kernel arguments.
constexpr int kBatchSegsMax = 64;

/// Segment i is rows row0[i] .. row0[i + 1] - 1 of the call, at consecutive positions of one conversation. n = 0: the call
/// is one conversation's (row0 unused), as before batching.
struct WindowSegs {
    int32_t n = 0;
    int32_t row0[kWindowSegsMax + 1] = {};
};

/// The segment row r is in (0 when n is 0).
BASALT_SEGS_HD inline int seg_of(const WindowSegs& s, int r) {
    if (s.n <= 1) return 0;
    if (s.n <= 8) {
        int k = 0;
        while (k + 1 < s.n && r >= s.row0[k + 1]) ++k;
        return k;
    }
    int lo = 0, hi = s.n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (r >= s.row0[mid]) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// The first row of row r's segment: the rows before it in the call that its convolutions may read start there (0 when n
/// is 0).
BASALT_SEGS_HD inline int seg_first(const WindowSegs& s, int r) { return s.n > 0 ? s.row0[seg_of(s, r)] : 0; }

}  // namespace basalt::kernels

#undef BASALT_SEGS_HD
