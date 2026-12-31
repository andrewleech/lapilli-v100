// tests/kernels/mx8_v70_parity.cpp - (Lapilli, V100) MXFP8 matrices on a V100 (mx8_v70.hpp).  Synthetic blocks, no model.
//
//     build/mx8_v70_parity            the checks (a ctest; needs a V100)
//     build/mx8_v70_parity --bench    the checks, then the time of a product at a 3072-wide model's shapes, beside iq_mmvq's
//
// (1) arrange: every code and scale where the header says, a scratch of any size, and a NaN code refused.
// (2) mmvq within float rounding of a double reference made from ggml's blocks and the q8_1 rows native_quantize_q8_1 writes, at 1 to 33
//     columns; nothing written past a column's rows.
// (3) a column's bits the same whatever the columns beside it, the warps of a block and the steps held in shared memory.
// (4) a draft head in this order: listed rows' logits the bits of the whole product, rows copied from one matrix to another, the 2-bit copy
// (mx_screen.hpp) the bytes ggml's blocks give it, and its pick the whole product's.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mx8_v70.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;
namespace mx = basalt::kernels::mx8_v70;

namespace {

int g_fail = 0;
cudaStream_t g_stream = nullptr;   // native_quantize_q8_1 takes no default stream
constexpr int kBlock = 132;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    return p;
}
void judge(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

// Blocks as packs have them, their edges a little more often: scales of 2^-15 to 2^-7, sometimes 2^-71, the least one and NaN (zeros); codes of
// every kind but NaN.
std::vector<uint8_t> blocks(int64_t rows, int64_t K, unsigned seed, bool edges) {
    std::mt19937_64 rng(seed);
    std::vector<uint8_t> v((size_t) (rows * (K / 128)) * kBlock);
    for (size_t at = 0; at < v.size(); at += kBlock) {
        const uint64_t s = rng();
        for (int q = 0; q < 4; ++q) {
            const unsigned t = (unsigned) (s >> (16 * q)) & 0xFFFF;
            v[at + (size_t) q] = (uint8_t) (!edges || t > 900 ? 112 + t % 9 : t < 300 ? 255 : t < 600 ? 0 : 56);
        }
        for (int i = 0; i < 128; i += 8) {
            uint64_t c = rng();
            for (int b = 0; b < 8; ++b) {
                uint8_t x = (uint8_t) (c >> (8 * b));
                if ((x & 0x7F) == 0x7F) x ^= 1;                               // not a NaN
                if (edges && (x & 0x70) == 0x50) x = (uint8_t) (x & 0x87);   // zeros and subnormals, both signs
                v[at + 4 + (size_t) (i + b)] = x;
            }
        }
    }
    return v;
}
double value(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e ? std::ldexp(8.0 + m, e - 10) : std::ldexp((double) m, -9);
    return (c & 0x80) ? -v : v;
}

void shape(int rows, int K) {
    std::printf("%d x %d\n", rows, K);
    constexpr int kMost = 33;
    const std::vector<uint8_t> raw = blocks(rows, K, (unsigned) (rows * 7 + K), true);
    const size_t gb = (size_t) mx::group_bytes(K);
    uint8_t *w = dalloc<uint8_t>(raw.size()), *old = dalloc<uint8_t>(raw.size());
    ck(cudaMemcpy(w, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload");
    ck(cudaMemcpy(old, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload");

    // (1)
    std::string err;
    const size_t big = raw.size() + 128, least = mx::arrange_bytes(K);
    uint8_t* scratch = dalloc<uint8_t>(big);
    int top = 0, largest = 1;
    bool ok = mx::arrange(w, rows, K, scratch, big, err, &top);
    if (!ok) std::printf("    %s\n", err.c_str());
    std::vector<uint8_t> got(raw.size()), again(raw.size());
    ck(cudaMemcpy(got.data(), w, raw.size(), cudaMemcpyDeviceToHost), "download");
    for (int r = 0; r < rows && ok; ++r)
        for (int i = 0; i < K; ++i) {
            const uint8_t* const g = got.data() + (size_t) (r / 8) * gb;
            const uint8_t* const b = raw.data() + ((size_t) r * (size_t) (K / 128) + (size_t) (i / 128)) * kBlock;
            const uint8_t d = b[(i % 128) / 32];
            if (g[mx::codes_at(r % 8, i & ~15) + i % 16] != b[4 + i % 128] || g[mx::scale_at(K, r % 8, i)] != (d == 255 ? 0 : d + 1)) {
                ok = false;
                break;
            }
            largest = std::max(largest, d == 255 ? 0 : d + 1);
        }
    judge(ok, "every code and scale where the header says");
    judge(top == largest, "the largest scale's byte");
    ck(cudaMemcpy(w, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload");
    ok = mx::arrange(w, rows, K, scratch, least, err);
    ck(cudaMemcpy(again.data(), w, raw.size(), cudaMemcpyDeviceToHost), "download");
    judge(ok && again == got, "the same from the smallest scratch");
    {
        uint8_t nan = 0xFF;
        uint8_t* bad = dalloc<uint8_t>(raw.size());
        ck(cudaMemcpy(bad, raw.data(), raw.size(), cudaMemcpyHostToDevice), "upload");
        ck(cudaMemcpy(bad + raw.size() - 3, &nan, 1, cudaMemcpyHostToDevice), "a NaN");
        judge(!mx::arrange(bad, rows, K, scratch, big, err) && !err.empty(), "a NaN code refused");
        cudaFree(bad);
    }

    // (2) the activations as the engine rounds them
    std::mt19937 rng((unsigned) (rows + K));
    std::normal_distribution<float> n01;
    std::vector<float> x((size_t) kMost * (size_t) K);
    for (int c = 0; c < kMost; ++c)
        for (int i = 0; i < K; ++i) x[(size_t) c * (size_t) K + (size_t) i] = n01(rng) * (float) std::pow(2.0, c % 7 - 3);
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "upload");
    const size_t xqb = (size_t) kMost * (size_t) (K / 32) * 36;
    uint8_t* xq = dalloc<uint8_t>(xqb);
    k::native_quantize_q8_1(dx, xq, K, kMost, g_stream);
    ck(cudaStreamSynchronize(g_stream), "quantize");
    std::vector<uint8_t> hq(xqb);
    ck(cudaMemcpy(hq.data(), xq, xqb, cudaMemcpyDeviceToHost), "download");
    constexpr int kRef = 3;   // columns of the reference
    std::vector<double> ref((size_t) kRef * (size_t) rows), size(ref.size());
    for (int c = 0; c < kRef; ++c)
        for (int r = 0; r < rows; ++r) {
            double y = 0, a = 0;
            for (int b = 0; b < K / 32; ++b) {
                const uint8_t* const p = raw.data() + ((size_t) r * (size_t) (K / 128) + (size_t) (b / 4)) * kBlock;
                const uint8_t* const q = hq.data() + ((size_t) c * (size_t) (K / 32) + (size_t) b) * 36;
                uint16_t dh;
                std::memcpy(&dh, q, 2);
                const uint8_t d = p[b % 4];
                const double s = (d == 255 ? 0.0 : std::ldexp(1.0, (int) d - 127)) * (double) k::f32_from_f16(dh);
                double v = 0, m = 0;
                for (int i = 0; i < 32; ++i) {
                    const double t = value(p[4 + 32 * (b % 4) + i]) * (double) (int8_t) q[4 + i];
                    v += t;
                    m += std::fabs(t);
                }
                y += s * v;
                a += s * m;
            }
            ref[(size_t) c * (size_t) rows + (size_t) r] = y;
            size[(size_t) c * (size_t) rows + (size_t) r] = a;
        }
    const int ld = rows + 9;
    std::vector<float> y((size_t) kMost * (size_t) ld);
    float* dy = dalloc<float>(y.size());
    const auto run = [&](int ncols) {
        std::fill(y.begin(), y.end(), 7.5f);
        ck(cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice), "upload");
        mx::mmvq(w, xq, dy, K, rows, ld, ncols, nullptr);
        ck(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost), "download");
    };
    const auto worst = [&](const float* v, int64_t stride) {
        double e = 0;
        for (int c = 0; c < kRef; ++c)
            for (int r = 0; r < rows; ++r) {
                const size_t at = (size_t) c * (size_t) rows + (size_t) r;
                const double d = std::fabs((double) v[(size_t) c * (size_t) stride + (size_t) r] - ref[at]) / std::max(size[at], 1e-30);
                e = d <= e ? e : d;   // a NaN stays
            }
        return e;
    };
    run(kMost);
    const std::vector<float> all = y;
    const double mine = worst(all.data(), ld);
    k::iq_mmvq(46, old, xq, dy, K, rows, kRef, nullptr);
    std::vector<float> yo((size_t) kRef * (size_t) rows);
    ck(cudaMemcpy(yo.data(), dy, yo.size() * 4, cudaMemcpyDeviceToHost), "download");
    char line[160];
    std::snprintf(line, sizeof line, "off the double reference by %.1e of the products' size at most (iq_mmvq: %.1e)", mine, worst(yo.data(), rows));
    judge(mine < 1e-6, line);

    // (3)
    bool same = true, clean = true;
    const auto held_to = [&](int ncols) {
        for (int c = 0; c < kMost; ++c)
            for (int r = 0; r < ld; ++r) {
                const float v = y[(size_t) c * (size_t) ld + (size_t) r];
                if (c < ncols && r < rows) same &= std::memcmp(&v, &all[(size_t) c * (size_t) ld + (size_t) r], 4) == 0;
                else clean &= v == 7.5f;
            }
    };
    for (int n : {1, 2, 5, 7, 8, 9, 12, 15, 16, 17, 24, 25, 32}) { run(n); held_to(n); }
    judge(same, "the same bits at 1 to 33 columns");
    same = true;
    for (int warps : {4, 8})
        for (int held : {4, 8, 20, 40})
            for (int n : {1, 11}) {
                mx::force_plan(warps, held);
                run(n);
                held_to(n);
            }
    mx::force_plan(0, 0);
    judge(same, "the same bits whatever the block and the steps held");
    judge(clean, "nothing written past the rows");
    for (void* p : {(void*) w, (void*) old, (void*) scratch, (void*) dx, (void*) xq, (void*) dy}) cudaFree(p);
}

template <typename T>
T* up(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <typename T>
std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

// (4)
void draft_head() {
    constexpr int K = 3072, N = 4096, kCap = 64, kCount = 41;
    constexpr size_t kRow = K / 128 * kBlock;
    std::printf("a draft head of %d x %d\n", N, K);
    std::vector<uint8_t> raw = blocks(N, K, 21, true);
    const std::vector<uint8_t> whole = blocks(1032, K, 22, true);
    const size_t big = raw.size() + 128, copy = k::mx_screen_bytes(K, N);
    uint8_t *w = up(raw), *full = up(whole), *scratch = dalloc<uint8_t>(big), *a = dalloc<uint8_t>(copy), *b = dalloc<uint8_t>(copy);
    std::string err;
    k::mx_screen_pack(w, K, N, a, nullptr);   // from ggml's blocks, as a start does before it arranges the head
    ck(cudaMemcpy(b, a, copy, cudaMemcpyDeviceToDevice), "copy");
    judge(mx::arrange(w, N, K, scratch, big, err) && mx::arrange(full, 1032, K, scratch, big, err), "arranged");

    // rows of the whole head over some of its rows, then the 2-bit copy of those
    std::mt19937 rng(23);
    constexpr int kAt = 4001, kNew = 77;
    std::vector<int32_t> ids(kNew);
    for (int i = 0; i < kNew; ++i) {
        ids[(size_t) i] = (int32_t) (rng() % 1032);
        std::memcpy(&raw[(size_t) (kAt + i) * kRow], &whole[(size_t) ids[(size_t) i] * kRow], kRow);
    }
    int32_t* di = up(ids);
    mx::gather_rows(full, di, kNew, w, kAt, K, nullptr);
    k::mx_screen_pack_rows(w, K, N, kAt, kNew, b, nullptr, true);
    uint8_t* fresh = up(raw);
    k::mx_screen_pack(fresh, K, N, a, nullptr);
    judge(down(a, copy) == down(b, copy), "the 2-bit copy of rows rewritten in place: the bytes of a whole one");
    judge(mx::arrange(fresh, N, K, scratch, big, err) && down(fresh, raw.size()) == down(w, raw.size()), "rows copied as if arranged after");

    std::vector<int32_t> map(N);
    for (int r = 0; r < N; ++r) map[(size_t) r] = 200000 - 3 * r;
    int32_t* dmap = up(map);
    uint8_t *xq = dalloc<uint8_t>((size_t) K / 32 * 36), *room = dalloc<uint8_t>(k::mx_screen_scratch_bytes(N));
    float *y = dalloc<float>(N), *few = dalloc<float>(kCap), *p = dalloc<float>(2);
    int *id = dalloc<int>(2), *count = up(std::vector<int>{kCount});
    std::normal_distribution<float> n01;
    bool listed = true, clean = true, pick = true, mapped = true;
    int found = 0, trials = 0;
    double off = 0;
    for (int t = 0; t < 24; ++t) {   // an activation near one of the rows, or every fourth a random one
        const uint8_t* const row = raw.data() + (rng() % N) * kRow;
        std::vector<float> x((size_t) K);
        double square = 0;
        for (int i = 0; i < K; ++i) {
            const uint8_t* const v = row + (size_t) (i / 128) * kBlock;
            const uint8_t d = v[(i % 128) / 32];
            x[(size_t) i] = d == 255 ? 0.0f : (float) std::ldexp(value(v[4 + i % 128]), (int) d - 127);
            square += (double) x[(size_t) i] * x[(size_t) i];
        }
        // noise worth 0.3 in that row's score: 0.3 a value is worth 3 to 8 there, and the best of 4096 such draws comes near the winner's 25
        const float noise = (float) (0.3 / std::sqrt(square));
        for (float& v : x) v = noise * n01(rng) + (t % 4 ? (float) (25.0 / square) * v : 0.0f);
        float* dx = up(x);
        k::native_quantize_q8_1(dx, xq, K, 1, g_stream);
        ck(cudaStreamSynchronize(g_stream), "quantize");
        mx::mmvq(w, xq, y, K, N, N, 1, nullptr);
        const std::vector<float> all = down(y, N);
        std::vector<int> list(kCap);
        for (int i = 0; i < kCap; ++i) list[(size_t) i] = i < kCount ? (int) (rng() % N) : list[0];
        int* dl = up(list);
        ck(cudaMemset(few, 0x55, kCap * 4), "memset");
        mx::mmvq_rows(w, xq, K, dl, count, kCap, few, nullptr);
        const std::vector<float> some = down(few, kCap);
        for (int i = 0; i < kCap; ++i) {
            const float v = some[(size_t) i];
            uint32_t bits;
            std::memcpy(&bits, &v, 4);
            if (i < kCount) listed &= std::memcmp(&v, &all[(size_t) list[(size_t) i]], 4) == 0;
            else clean &= bits == 0x55555555u;
        }
        k::mx_screen_top1(b, w, xq, K, N, nullptr, room, id, nullptr, p, nullptr, true);
        k::mx_screen_top1(b, w, xq, K, N, dmap, room, id + 1, p + 1, nullptr, nullptr, true);
        const std::vector<int> got = down(id, 2);
        const std::vector<float> prob = down(p, 2);
        const int best = (int) (std::max_element(all.begin(), all.end()) - all.begin());
        double sum = 0;
        for (const float v : all) sum += std::exp((double) v - all[(size_t) best]);
        ++trials;
        found += got[0] == best;
        if (t % 4) {
            pick &= got[0] == best;
            off = std::max(off, std::fabs((double) prob[1] - 1.0 / sum));
        }
        mapped &= got[1] == map[(size_t) got[0]] && std::fabs(std::log(prob[1]) - prob[0]) < 1e-5f;
        cudaFree(dx), cudaFree(dl);
    }
    judge(listed, "listed rows: the bits of the whole product");
    judge(clean, "nothing written past the count");
    char line[160];
    std::snprintf(line, sizeof line, "the pick of a clear winner (%d of %d in all, its probability within %.1e)", found, trials, off);
    judge(pick && off < 0.05, line);
    judge(mapped, "the same through a map");
    for (void* q : {(void*) w, (void*) full, (void*) scratch, (void*) a, (void*) b, (void*) di, (void*) fresh, (void*) dmap, (void*) xq, (void*) room,
                    (void*) y, (void*) few, (void*) p, (void*) id, (void*) count})
        cudaFree(q);
}

// The time of a product at one shape: over copies that fill 192 MiB, so that each comes from the memory as in a model.
struct Dense {
    const char* name;
    int rows, K, count;   // count: of them in a model whose tables the total below stands for
};
constexpr Dense kDense[] = {{"mixer in", 18432, 3072, 32}, {"mixer out", 3072, 1536, 32}, {"shared up", 4096, 3072, 28}, {"shared down", 3072, 4096, 28},
                            {"mlp up", 12288, 3072, 4},    {"mlp down", 3072, 12288, 4},  {"attention in", 4608, 3072, 8}, {"attention out", 3072, 4096, 8},
                            {"index", 512, 3072, 8},       {"head", 262144, 3072, 1}};

void bench(bool plans) {
    using clock = std::chrono::steady_clock;
    const size_t room = (size_t) 832 << 20;
    uint8_t *w = dalloc<uint8_t>(room), *scratch = dalloc<uint8_t>((size_t) 64 << 20), *xq = dalloc<uint8_t>((size_t) 16 * 384 * 36);
    float* y = dalloc<float>((size_t) 16 * 262144);
    std::vector<uint8_t> hx((size_t) 16 * 384 * 36);
    std::mt19937 rng(3);
    for (size_t b = 0; b < hx.size(); b += 36) {
        const uint16_t d = 0x2000;
        std::memcpy(&hx[b], &d, 2);
        std::memcpy(&hx[b + 2], &d, 2);
        for (int i = 0; i < 32; ++i) hx[b + 4 + (size_t) i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    ck(cudaMemcpy(xq, hx.data(), hx.size(), cudaMemcpyHostToDevice), "upload");
    std::printf("us a product (GB/s of weights), iq_mmvq then this one; copies over 192 MiB\n");
    double sum[2][3] = {};
    for (const Dense& d : kDense) {
        const size_t one = (size_t) d.rows * (size_t) (d.K / 128) * kBlock;
        const int copies = (int) std::max<size_t>(1, ((size_t) 192 << 20) / one);
        const std::vector<uint8_t> raw = blocks(std::min(d.rows, 4096), d.K, 5, false);
        for (size_t at = 0; at < one * (size_t) copies; at += raw.size())
            ck(cudaMemcpy(w + at, raw.data(), std::min(raw.size(), one * (size_t) copies - at), cudaMemcpyHostToDevice), "upload");
        const auto time = [&](auto&& product) {
            const int turns = std::max(1, 64 / copies) * copies;
            for (int i = 0; i < copies; ++i) product(w + one * (size_t) i);
            ck(cudaDeviceSynchronize(), "sync");
            double best = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = clock::now();
                for (int i = 0; i < turns; ++i) product(w + one * (size_t) (i % copies));
                ck(cudaDeviceSynchronize(), "sync");
                best = std::min(best, std::chrono::duration<double, std::micro>(clock::now() - t0).count() / turns);
            }
            return best;
        };
        const int widths[3] = {1, 8, 16};
        double t[2][3];
        for (int i = 0; i < 3; ++i) t[0][i] = time([&](const uint8_t* m) { k::iq_mmvq(46, m, xq, y, d.K, d.rows, widths[i], nullptr); });
        std::string err;
        for (int i = 0; i < copies; ++i)
            if (!mx::arrange(w + one * (size_t) i, d.rows, d.K, scratch, (size_t) 64 << 20, err)) {
                std::printf("%s\n", err.c_str());
                std::exit(1);
            }
        for (int i = 0; i < 3; ++i) t[1][i] = time([&](const uint8_t* m) { mx::mmvq(m, xq, y, d.K, d.rows, d.rows, widths[i], nullptr); });
        std::printf("  %-14s %6d x %-5d", d.name, d.rows, d.K);
        for (int i = 0; i < 3; ++i) {
            std::printf("  | %2d col: %7.1f -> %6.1f (%3.0f)", widths[i], t[0][i], t[1][i], (double) one / t[1][i] * 1e-3);
            for (int s = 0; s < 2; ++s) sum[s][i] += t[s][i] * d.count;
        }
        std::printf("\n");
        if (plans)
            for (int warps : {4, 8})
                for (int held : {8, 16, 24, 32, 48, 80}) {
                    mx::force_plan(warps, held);
                    std::printf("      warps %d, %2d steps held:", warps, held);
                    for (int i = 0; i < 3; ++i)
                        std::printf("  %6.1f", time([&](const uint8_t* m) { mx::mmvq(m, xq, y, d.K, d.rows, d.rows, widths[i], nullptr); }));
                    std::printf("\n");
                    mx::force_plan(0, 0);
                }
    }
    {   // a draft: the shipped list's rows and the spare ones
        constexpr int kDraft = 33280, kWidth = 3072;
        uint8_t *copy = dalloc<uint8_t>(k::mx_screen_bytes(kWidth, kDraft)), *room2 = dalloc<uint8_t>(k::mx_screen_scratch_bytes(kDraft));
        int* id = dalloc<int>(1);
        float* p = dalloc<float>(1);
        ck(cudaMemset(copy, 0, k::mx_screen_bytes(kWidth, kDraft)), "memset");
        k::mx_screen_pack_rows(w, kWidth, kDraft, 0, kDraft, copy, nullptr, true);
        const auto time = [&](auto&& run) {
            double best = 1e30;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = clock::now();
                for (int i = 0; i < 50; ++i) run();
                ck(cudaDeviceSynchronize(), "sync");
                if (rep) best = std::min(best, std::chrono::duration<double, std::micro>(clock::now() - t0).count() / 50);
            }
            return best;
        };
        const double one = time([&] { mx::mmvq(w, xq, y, kWidth, kDraft, kDraft, 1, nullptr); });
        const double pick = time([&] { k::mx_screen_top1(copy, w, xq, kWidth, kDraft, nullptr, room2, id, nullptr, p, nullptr, true); });
        std::printf("a draft's pick among %d rows: %.0f us through the 2-bit copy, %.0f us for the whole product alone\n", kDraft, pick, one);
        for (void* q : {(void*) copy, (void*) room2, (void*) id, (void*) p}) cudaFree(q);
    }
    std::printf("a window's dense products: 1 row %.2f -> %.2f ms, 8 rows %.2f -> %.2f ms, 16 rows %.2f -> %.2f ms\n", sum[0][0] * 1e-3, sum[1][0] * 1e-3,
                sum[0][1] * 1e-3, sum[1][1] * 1e-3, sum[0][2] * 1e-3, sum[1][2] * 1e-3);
    for (void* p : {(void*) w, (void*) scratch, (void*) xq, (void*) y}) cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0, major = 0, minor = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (major != 7 || minor >= 5) {
        std::printf("not a V100: skipped\n");
        return 77;
    }
    ck(cudaStreamCreate(&g_stream), "stream");
    shape(8, 128);
    shape(24, 640);
    shape(3072, 1536);
    shape(512, 3072);
    shape(4104, 3072);
    shape(18432, 3072);
    shape(3072, 4096);
    shape(1024, 6144);
    shape(3072, 12288);
    draft_head();
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) bench(argc > 2);
    return g_fail ? 1 : 0;
}
