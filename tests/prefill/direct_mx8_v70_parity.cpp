// tests/prefill/direct_mx8_v70_parity.cpp - (Lapilli, V100) a prompt chunk's products by MXFP8 matrices in a V100's order
// (direct_product_v70.hpp, kernels/mx8_v70.hpp).  Synthetic blocks, no model.
//
//     build/direct_mx8_v70_parity            the checks (a ctest; needs a V100)
//     build/direct_mx8_v70_parity --bench    only the times, at the shapes of a 3072-wide model and 128 to 8,192 rows (under a minute): each
//                                            tile, and cuBLAS on the matrix's fp16 image, made beforehand
//
// (1) As close to a double reference made from ggml's blocks as cuBLAS's product by the matrix's exact fp16 image, on the same tensor cores.  A
//     quarter of the rows have scales up to 2^45 under the others': the reference leaves out, as the product does, the weights under 2^-20 of
//     the matrix's largest scale.
// (2) A row's bits the same in both tiles, at 1 to 1,025 rows (one shape: 8,192), from any row of the chunk, the matrix whole or cut in three; a
//     scale of the caller's multiplies the sums; nothing written past the rows nor between them.
// (3) An MLP's hidden rows: relu2 of those sums, in fp16, with (2)'s same bits; the product that takes them for its X, held to (1).
// (4) How many values differ from that product of cuBLAS's: printed, not judged, the order of its sums being its own.
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/mx8_v70.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/prefill/direct_product_v70.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace mx = basalt::kernels::mx8_v70;
namespace v70 = basalt::prefill::v70;
using v70::Blocks;

namespace {

int g_fail = 0;
constexpr int64_t kBlock = 132, kMost = 1025;   // a block of 128 values; the rows of X
constexpr int kTop = 119;                       // the largest scale's code: 2^-8
constexpr float kCap = 16.0f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { ck(cudaMalloc((void**) &p, n * sizeof(T) + 256), "cudaMalloc"); }
    explicit Buffer(const std::vector<T>& h) : Buffer(h.size()) {
        ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
uint16_t half(float v) {
    const __half h = __float2half(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof u);
    return u;
}
void judge(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    if (!ok) ++g_fail;
}

// ggml's blocks: scales as a pack's, within 2^7 of each other, but in one row of four; one in 200 a block of zeros; every code but NaN, the
// smallest ones more often.
std::vector<uint8_t> blocks(int64_t N, int64_t K) {
    std::mt19937_64 rng((uint64_t) (N * 7 + K));
    std::vector<uint8_t> v((size_t) (N * (K / 128) * kBlock));
    for (size_t at = 0; at < v.size(); at += (size_t) kBlock) {
        const uint64_t s = rng();
        const unsigned wide = (int64_t) at / (K / 128 * kBlock) % 4 == 3 ? 46 : 8;
        for (int q = 0; q < 4; ++q) {
            const unsigned t = (unsigned) (s >> (16 * q)) & 0xFFFF;
            v[at + (size_t) q] = (uint8_t) (t < 330 ? 255 : kTop - t % wide);
        }
        for (int i = 0; i < 128; i += 8) {
            const uint64_t c = rng();
            for (int b = 0; b < 8; ++b) {
                uint8_t x = (uint8_t) (c >> (8 * b));
                if ((x & 0x7F) == 0x7F) x ^= 1;
                if ((x & 0x70) == 0x50) x = (uint8_t) (x & 0x87);
                v[at + 4 + (size_t) (i + b)] = x;
            }
        }
    }
    v[0] = kTop;
    return v;
}
// A row's values as the product takes them, times 2^(6 - (kTop - 127)): 28,672 at most, and exact in fp16.
constexpr double kBack = 1.0 / 16384;
void values(const uint8_t* row, int64_t K, double* w) {
    static const std::vector<double> code = [] {
        std::vector<double> t(256);
        for (int c = 0; c < 256; ++c) {
            const int e = (c >> 3) & 15, m = c & 7;
            t[(size_t) c] = (e ? std::ldexp(8.0 + m, e - 10) : std::ldexp((double) m, -9)) * (c & 0x80 ? -1 : 1);
        }
        return t;
    }();
    for (int64_t k = 0; k < K; ++k) {
        const uint8_t* const b = row + k / 128 * kBlock;
        const int d = b[k % 128 / 32];
        w[k] = d == 255 ? 0.0 : std::ldexp(code[b[4 + k % 128]], d - kTop + 6);
        if (std::fabs(w[k]) < 1.0 / 16384) w[k] = 0.0;   // 2^-20 of the largest scale, 2^6 here
    }
}

struct Shape {
    const char* name;
    int64_t N, K;
    int count;   // of them in a model without drafts
};
constexpr Shape kShapes[] = {{"mixer in", 18432, 3072, 32}, {"mixer out", 3072, 1536, 32}, {"shared up", 4096, 3072, 28},
                             {"shared down", 3072, 4096, 28}, {"mlp up", 12288, 3072, 4},    {"mlp down", 3072, 12288, 4},
                             {"attention in", 4608, 3072, 8}, {"attention out", 3072, 6144, 8}, {"index", 512, 3072, 8}};

struct Matrix {   // in a V100's order
    int64_t N, K;
    std::vector<uint8_t> raw;
    Buffer<uint8_t> w;
    int top = 0;
    Matrix(int64_t N_, int64_t K_) : N(N_), K(K_), raw(blocks(N_, K_)), w(raw) {
        const Buffer<uint8_t> scratch(raw.size() + 128);
        std::string err;
        if (!mx::arrange(w.p, N, K, scratch.p, raw.size() + 128, err, &top)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            std::exit(2);
        }
    }
    const uint8_t* row(int64_t r) const { return raw.data() + r * (K / 128) * kBlock; }
};
std::vector<uint16_t> rows_of(int64_t T, int64_t K) {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 0.7f);
    std::vector<uint16_t> table(1 << 16), x((size_t) (T * K));
    for (uint16_t& v : table) {
        const float f = nd(rng);
        v = half(std::fabs(f) < 6.2e-5f ? 0.0f : f);   // none below fp16's normal numbers: the callers' rows hold none
    }
    for (uint16_t& v : x) v = table[rng() & 0xFFFF];
    return x;
}
void cublas(cublasHandle_t h, const uint16_t* X, const uint16_t* image, float* Y, int64_t T, int64_t N, int64_t K) {
    const float back = (float) kBack, zero = 0.0f;
    const cublasStatus_t s = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &back, image, CUDA_R_16F, (int) K, X, CUDA_R_16F,
                                          (int) K, &zero, Y, CUDA_R_32F, (int) N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasGemmEx: status %d\n", (int) s);
        std::exit(2);
    }
}
template <typename T> std::vector<T> download(const T* p, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

// The rows of a launch by tile `tile`, the matrix cut in `parts` of whole tiles; what lies between and after them checked and left out.  E: float
// for the sums, uint16_t for hidden rows.
template <typename E>
std::vector<E> run(const Matrix& m, int tile, const uint16_t* X, int64_t T, int64_t ldy, int parts, float scale, E* y, size_t& stray) {
    constexpr bool hidden = sizeof(E) == 2;
    ck(cudaMemset(y, 0xFF, (size_t) ((T + 2) * ldy) * sizeof(E)), "memset");
    v70::DirectMatrix part[v70::kDirectMatrices];
    const int64_t each = m.N / parts / 128 * 128;
    for (int i = 0; i < parts; ++i)
        part[i] = {m.w.p + i * each / mx::kRows * mx::group_bytes(m.K), y + i * each, i + 1 < parts ? each : m.N - i * each, ldy, scale, m.top,
                   hidden ? kCap : 0.0f};
    if (!v70::direct_takes(tile, X, part, parts, m.K)) {
        std::printf("  %s does not take it\n", v70::direct_tile_name(tile));
        std::exit(1);
    }
    v70::direct_product(tile, X, part, parts, T, m.K, nullptr);
    const std::vector<E> all = download(y, (size_t) ((T + 2) * ldy));
    std::vector<E> out((size_t) (T * m.N));
    const E none = [] {
        E e;
        std::memset(&e, 0xFF, sizeof e);
        return e;
    }();
    for (int64_t t = 0; t < T + 2; ++t) {
        const E* const r = all.data() + t * ldy;
        if (t < T) std::memcpy(out.data() + t * m.N, r, (size_t) m.N * sizeof(E));
        for (int64_t f = t < T ? m.N : 0; f < ldy; ++f) stray += std::memcmp(r + f, &none, sizeof(E)) != 0;
    }
    return out;
}
// The largest distance from a double reference, in units of the products' size, of a few rows of Y = scale x sums.
double off_reference(const Matrix& m, const uint16_t* X, const float* Y, std::initializer_list<int64_t> rows, double scale) {
    std::vector<double> w((size_t) m.K);
    double worst = 0;
    for (int64_t r = 0; r < m.N; ++r) {
        values(m.row(r), m.K, w.data());
        for (const int64_t t : rows) {
            double s = 0, size = 0;
            for (int64_t k = 0; k < m.K; ++k) {
                const double p = w[(size_t) k] * (double) basalt::kernels::f32_from_f16(X[t * m.K + k]);
                s += p;
                size += std::fabs(p);
            }
            const double off = std::fabs((double) Y[t * m.N + r] - s * kBack * scale) / (size * kBack * scale + 1e-30);
            worst = off <= worst ? worst : off;   // a NaN stays
        }
    }
    return worst;
}
// The tensor cores add up in an order and with a rounding of their own (PTX leaves both open for `mma` in fp16): on a V100, sums of 1,536 products
// were 2.8e-6 of the products' size off the exact ones, every bit of them cuBLAS's too.  So its distance is the measure of ours; a NaN fails.
bool as_close(double ours, double cublas_off) { return ours < 1e-5 && ours <= 1.5 * cublas_off + 1e-6; }
std::vector<uint16_t> image_of(const Matrix& m) {
    std::vector<uint16_t> h((size_t) (m.N * m.K));
    std::vector<double> v((size_t) m.K);
    for (int64_t r = 0; r < m.N; ++r) {
        values(m.row(r), m.K, v.data());
        for (int64_t k = 0; k < m.K; ++k) h[(size_t) (r * m.K + k)] = half((float) v[(size_t) k]);
    }
    return h;
}
std::vector<int> tiles_of(int64_t N) {
    std::vector<int> tiles;
    for (int t = 0; t < v70::direct_tiles(); ++t)
        if (v70::direct_tile_blocks(t) == Blocks::MXFP8 && N % v70::direct_tile_rows(t) == 0) tiles.push_back(t);
    return tiles;
}

void shape(cublasHandle_t blas, const char* name, int64_t N, int64_t K) {
    std::printf("%s, %lld x %lld\n", name, (long long) N, (long long) K);
    const Matrix m(N, K);
    judge(m.top == kTop + 1, "arrange gives the largest scale");
    const std::vector<uint16_t> hx = rows_of(kMost, K);
    const Buffer<uint16_t> x(hx);
    const int64_t gap = 64;
    const Buffer<float> y((size_t) ((kMost + 2) * (N + gap)));
    const std::vector<int> tiles = tiles_of(N);
    std::mt19937 rng((unsigned) (N + K));
    size_t stray = 0;
    char line[240];

    // (1)
    const std::vector<float> ref = run<float>(m, tiles.front(), x.p, kMost, N, 1, 1.0f, y.p, stray);
    const Buffer<uint16_t> image(image_of(m));
    cublas(blas, x.p, image.p, y.p, kMost, N, K);
    const std::vector<float> by_image = download(y.p, (size_t) (kMost * N));
    const double worst = off_reference(m, hx.data(), ref.data(), {0, 130, kMost - 1}, 1.0),
                 theirs = off_reference(m, hx.data(), by_image.data(), {0, 130, kMost - 1}, 1.0);
    std::snprintf(line, sizeof line, "off the double reference by %.1e of the products' size at most, cuBLAS on the fp16 image by %.1e", worst, theirs);
    judge(as_close(worst, theirs), line);

    // (2)
    size_t other = 0, scaled = 0, n = 0;
    for (const int tile : tiles)
        for (const int64_t T : {(int64_t) 1, (int64_t) 2, (int64_t) 7, (int64_t) 31, (int64_t) 33, (int64_t) 64, (int64_t) 100, (int64_t) 128,
                                (int64_t) 129, (int64_t) 300, (int64_t) 511, kMost})
            for (const int64_t ldy : {N, N + gap}) {
                const int64_t r0 = T == kMost ? 0 : (int64_t) (rng() % (uint32_t) (kMost - T));
                const int parts = N >= 3 * 128 && T % 3 == 1 ? 3 : 1;
                const float scale = T == 64 ? 0.37f : 1.0f;
                const std::vector<float> got = run<float>(m, tile, x.p + r0 * K, T, ldy, parts, scale, y.p, stray);
                for (size_t i = 0; i < got.size(); ++i) {
                    const float want = scale * ref[(size_t) (r0 * N) + i];
                    (scale == 1.0f ? other : scaled) += std::memcmp(&got[i], &want, 4) != 0;
                }
                n += got.size();
            }
    std::snprintf(line, sizeof line, "the same bits in %zu tile(s) at 1 to %lld rows: %zu and %zu (scaled) of %zu values differ", tiles.size(),
                  (long long) kMost, other, scaled, n);
    judge(scaled == 0 && other == 0, line);
    judge(stray == 0, "nothing written past the rows nor between them");

    // (4)
    size_t differ = 0;
    double far = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        differ += std::memcmp(&ref[i], &by_image[i], 4) != 0;
        far = std::max(far, (double) std::fabs(ref[i] - by_image[i]));
    }
    std::printf("       cuBLAS on the fp16 image: %zu of %zu values differ, by %.1e at most (not judged)\n", differ, ref.size(), far);
}

// The longest chunk: a prompt's 1,025 rows again and again.
void longest() {
    constexpr int64_t N = 4096, K = 3072, T = 8192;
    std::printf("%lld rows, %lld x %lld\n", (long long) T, (long long) N, (long long) K);
    const Matrix m(N, K);
    const std::vector<uint16_t> some = rows_of(kMost, K);
    std::vector<uint16_t> hx;
    while ((int64_t) hx.size() < T * K) hx.insert(hx.end(), some.begin(), some.end());
    const Buffer<uint16_t> x(hx);
    const Buffer<float> y((size_t) ((T + 2) * N));
    size_t stray = 0, differ = 0;
    const std::vector<float> ref = run<float>(m, tiles_of(N).back(), x.p, kMost, N, 1, 1.0f, y.p, stray);
    for (const int tile : tiles_of(N)) {
        const std::vector<float> got = run<float>(m, tile, x.p, T, N, 1, 1.0f, y.p, stray);
        for (int64_t t = 0; t < T; ++t) differ += std::memcmp(got.data() + t * N, ref.data() + t % kMost * N, (size_t) N * 4) != 0;
    }
    judge(differ == 0 && stray == 0, "each row the bits it has among 1,025");
}

// (3) an MLP: up, hidden rows, down
void mlp(cublasHandle_t blas, int64_t ff, int64_t K) {
    std::printf("an MLP, %lld x %lld and back\n", (long long) ff, (long long) K);
    const Matrix up(ff, K), down(K, ff);
    const std::vector<uint16_t> hx = rows_of(kMost, K);
    const Buffer<uint16_t> x(hx);
    const Buffer<float> y((size_t) ((kMost + 2) * std::max(ff, K)));
    const Buffer<uint16_t> h((size_t) ((kMost + 2) * (ff + 64)));
    const std::vector<int> tiles = tiles_of(ff);
    size_t stray = 0, differ = 0, wrong = 0, zeros = 0, small = 0, full = 0;
    char line[240];
    const float scale = 4.0f;   // sums on both sides of the cap
    const std::vector<float> u = run<float>(up, tiles.front(), x.p, kMost, ff, 1, scale, y.p, stray);
    const std::vector<uint16_t> ref = run<uint16_t>(up, tiles.front(), x.p, kMost, ff, 1, scale, h.p, stray);
    for (size_t i = 0; i < ref.size(); ++i) {   // the card's tanhf is within 2 units in the last place: h within 2^-20 before it is rounded to fp16
        const double c = u[i] > 0 ? (double) kCap * std::tanh((double) u[i] / kCap) : 0.0, v = c * c * v70::kRelu2Times;
        const auto rounded = [](double a) { return a < std::ldexp(1.0, -14) ? 0.0f : basalt::kernels::f32_from_f16(half((float) a)); };
        const float got = basalt::kernels::f32_from_f16(ref[i]);
        wrong += !(got >= rounded(v * (1 - 1e-6)) && got <= rounded(v * (1 + 1e-6)));
        zeros += got == 0.0f;
        small += got == 0.0f && u[i] > 0;
        full += u[i] > 2 * kCap;
    }
    std::snprintf(line, sizeof line, "relu2 of the sums: %zu of %zu values wrong; %zu are 0 (%zu of them too small for fp16), %zu past twice the cap",
                  wrong, ref.size(), zeros, small, full);
    judge(wrong == 0 && zeros > 0 && full > 0, line);
    std::mt19937 rng((unsigned) ff);
    for (const int tile : tiles)
        for (const int64_t T : {(int64_t) 1, (int64_t) 5, (int64_t) 64, (int64_t) 127, (int64_t) 300, kMost})
            for (const int64_t ldy : {ff, ff + 64}) {
                const int64_t r0 = T == kMost ? 0 : (int64_t) (rng() % (uint32_t) (kMost - T));
                const std::vector<uint16_t> got = run<uint16_t>(up, tile, x.p + r0 * K, T, ldy, T % 3 == 1 ? 3 : 1, scale, h.p, stray);
                differ += std::memcmp(got.data(), ref.data() + r0 * ff, got.size() * 2) != 0;
            }
    judge(differ == 0 && stray == 0, "hidden rows: the same bits in each tile at 1 to 1,025 rows, nothing written beside them");

    // as the engine calls them: both products, whatever tiles suit them
    const v70::DirectMatrix a{up.w.p, h.p, ff, ff, scale, up.top, kCap}, b{down.w.p, y.p, K, K, 1.0f / v70::kRelu2Times, down.top};
    v70::direct_products(Blocks::MXFP8, x.p, &a, 1, kMost, K, nullptr);
    v70::direct_products(Blocks::MXFP8, h.p, &b, 1, kMost, ff, nullptr);
    const std::vector<uint16_t> again = download(h.p, ref.size());
    const std::vector<float> out = download(y.p, (size_t) (kMost * K));
    const Buffer<uint16_t> image(image_of(down));
    cublas(blas, h.p, image.p, y.p, kMost, K, ff);
    const std::vector<float> by_image = download(y.p, (size_t) (kMost * K));
    const double worst = off_reference(down, ref.data(), out.data(), {0, 77, kMost - 1}, 1.0 / v70::kRelu2Times),
                 theirs = off_reference(down, ref.data(), by_image.data(), {0, 77, kMost - 1}, 1.0);
    std::snprintf(line, sizeof line,
                  "the way back, from the hidden rows: off the double reference by %.1e of the products' size at most, cuBLAS on the fp16 image by %.1e",
                  worst, theirs);
    judge(std::memcmp(again.data(), ref.data(), ref.size() * 2) == 0 && as_close(worst, theirs), line);
}

void bench(cublasHandle_t blas) {
    using clock = std::chrono::steady_clock;
    constexpr int64_t kRows[] = {128, 512, 2048, 8192};
    constexpr int kSizes = 4;
    std::printf("ms a product: 128 weight rows a block, 64, cuBLAS on the fp16 image; * is direct_tile's choice, h the same for hidden rows\n");
    double chosen[kSizes] = {}, best[kSizes] = {}, image[kSizes] = {};
    for (const Shape& s : kShapes) {
        const Matrix m(s.N, s.K);
        const std::vector<uint16_t> some = rows_of(512, s.K);
        std::vector<uint16_t> hx, hw;
        while ((int64_t) hx.size() < kRows[kSizes - 1] * s.K) hx.insert(hx.end(), some.begin(), some.end());
        while ((int64_t) hw.size() < s.N * s.K) hw.insert(hw.end(), some.begin(), some.end());   // (any values will do)
        const Buffer<uint16_t> x(hx), w(hw);
        const Buffer<float> y((size_t) (kRows[kSizes - 1] * s.N));
        std::printf("  %-13s %5lld x %-5lld", s.name, (long long) s.N, (long long) s.K);
        for (int i = 0; i < kSizes; ++i) {
            const int64_t T = kRows[i];
            const v70::DirectMatrix one{m.w.p, y.p, s.N, s.N, 1.0f, m.top}, hidden{m.w.p, y.p, s.N, s.N, 1.0f, m.top, kCap};
            const int times = T >= 2048 ? 2 : 8;
            const auto time = [&](auto&& product) {
                product();
                ck(cudaDeviceSynchronize(), "sync");
                double ms = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    const auto t0 = clock::now();
                    for (int k = 0; k < times; ++k) product();
                    ck(cudaDeviceSynchronize(), "sync");
                    ms = std::min(ms, std::chrono::duration<double, std::milli>(clock::now() - t0).count() / times);
                }
                return ms;
            };
            const int pick = v70::direct_tile(Blocks::MXFP8, &one, 1, T);
            double fastest = 1e30, pick_ms = 0;
            std::printf(" |");
            for (int tile = 0; tile < v70::direct_tiles(); ++tile) {
                if (v70::direct_tile_blocks(tile) != Blocks::MXFP8 || !v70::direct_takes(tile, x.p, &one, 1, s.K)) continue;
                const double t = time([&] { v70::direct_product(tile, x.p, &one, 1, T, s.K, nullptr); });
                if (tile == pick) pick_ms = t;
                fastest = std::min(fastest, t);
                std::printf(" %7.3f%s", t, tile == pick ? "*" : " ");
            }
            const double c = time([&] { cublas(blas, x.p, w.p, y.p, T, s.N, s.K); });
            std::printf(" %7.3f", c);
            if (s.K == 3072 && (s.N == 4096 || s.N == 12288))
                std::printf(" h %7.3f", time([&] { v70::direct_product(pick, x.p, &hidden, 1, T, s.K, nullptr); }));
            std::fflush(stdout);
            chosen[i] += pick_ms * s.count;
            best[i] += fastest * s.count;
            image[i] += c * s.count;
        }
        std::printf("\n");
    }
    for (int i = 0; i < kSizes; ++i)
        std::printf("%4lld rows, the model's dense products: %7.1f ms as chosen (%.0f rows/s), %7.1f ms by the faster tiles, %7.1f ms on images\n",
                    (long long) kRows[i], chosen[i], 1000.0 * (double) kRows[i] / chosen[i], best[i], image[i]);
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
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "cublasCreate failed\n");
        return 2;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(blas);
    } else {
        shape(blas, "the smallest tile", 64, 128);
        shape(blas, "a tile and a half", 192, 640);
        for (const Shape& s : kShapes) shape(blas, s.name, s.N, s.K);
        longest();
        mlp(blas, 4096, 3072);
        mlp(blas, 12288, 3072);
        std::printf(g_fail ? "FAIL\n" : "PASS\n");
    }
    cublasDestroy(blas);
    return g_fail ? 1 : 0;
}
