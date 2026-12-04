// tests/kernels/prompt_f16_parity.cpp - (Lapilli, V100) the kernels that ready a prompt chunk's FP16 products, against the
// steps they replace: decode_f16 gives iq_dequant_f16's values (every one of NVFP4's 16 codes under its 256 scale bytes, then
// random blocks; random Q8_0 blocks with any FP16 scale, at both alignments of a block), rms_norm_rows_f16 the bits of
// rms_norm_rows then f32_to_f16_sat (and its kept rows rms_norm_rows's), swiglu_scaled_f16 those of swiglu_scaled then
// f32_to_f16_sat, infinities and NaN included.  Times each beside what it replaces.  Exit 77 without a GPU, 1 on a failure.
#include "basalt/kernels/decode_f16.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

using namespace basalt;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template<typename T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc((void**) &p, n * sizeof(T)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h) { ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy"); }
    std::vector<T> down(size_t n) {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy");
        return h;
    }
};

int fails = 0;
void check(const char* what, bool ok) {
    std::printf("%-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++fails;
}

// the median of `n` timings of f, in microseconds
template<typename F>
double us(F&& f, int n = 9) {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::vector<float> t;
    for (int i = 0; i < n; ++i) {
        ck(cudaEventRecord(e0, nullptr), "record");
        f();
        ck(cudaEventRecord(e1, nullptr), "record");
        ck(cudaEventSynchronize(e1), "sync");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        t.push_back(ms);
    }
    std::sort(t.begin(), t.end());
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return 1e3 * t[t.size() / 2];
}

// the first index where two FP16 values differ (+0 and -0 the same value), or -1
int64_t differs(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i] && ((a[i] | b[i]) & 0x7FFF) != 0) return (int64_t) i;
    return -1;
}

void decode(int type, int64_t rows, int64_t cols, const std::vector<uint8_t>& blocks, int64_t skip, const char* name) {
    const int64_t n = rows * cols;
    Dev<uint8_t> src(blocks.size() + 16);
    src.up(blocks);
    Dev<uint16_t> a((size_t) n), b((size_t) n);
    ck(cudaMemset(a.p, 0x5A, (size_t) n * 2), "memset");
    ck(cudaMemset(b.p, 0xA5, (size_t) n * 2), "memset");
    const uint8_t* s = src.p + skip;
    kernels::decode_f16(type, s, n, a.p, nullptr);
    kernels::iq_dequant_f16(type, s, n, b.p, nullptr);
    const auto ha = a.down((size_t) n), hb = b.down((size_t) n);
    const int64_t bad = differs(ha, hb);
    char what[160];
    std::snprintf(what, sizeof what, "%s", name);
    check(what, bad < 0);
    if (bad >= 0) std::printf("  value %lld: %04x vs %04x\n", (long long) bad, ha[(size_t) bad], hb[(size_t) bad]);
    if (n >= (1 << 22)) {
        const double ta = us([&] { kernels::decode_f16(type, s, n, a.p, nullptr); });
        const double tb = us([&] { kernels::iq_dequant_f16(type, s, n, b.p, nullptr); });
        std::printf("  %lld x %lld: %.0f us (%.0f GB/s of values), iq_dequant_f16 %.0f us (%.0f)\n", (long long) rows, (long long) cols, ta,
                    2e-3 * (double) n / ta, tb, 2e-3 * (double) n / tb);
    }
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    std::mt19937 rng(20261203);
    {   // every code under every scale byte
        std::vector<uint8_t> h(256 * 36);
        for (int sc = 0; sc < 256; ++sc) {
            uint8_t* b = h.data() + sc * 36;
            for (int j = 0; j < 4; ++j) b[j] = (uint8_t) (sc + j);   // and its neighbours: each group its own byte
            for (int j = 0; j < 32; ++j) b[4 + j] = (uint8_t) (((j % 8) * 2) | (((j % 8) * 2 + 1) << 4));
        }
        decode(40, 256, 64, h, 0, "NVFP4: the 16 codes under the 256 scale bytes");
    }
    for (const auto& sh : {std::pair<int64_t, int64_t>{64, 5120}, {17408, 5120}, {5120, 17408}, {1024, 5120}}) {
        std::vector<uint8_t> h((size_t) (sh.first * (sh.second / 64) * 36));
        for (auto& v : h) v = (uint8_t) rng();
        char name[96];
        std::snprintf(name, sizeof name, "NVFP4: random blocks, %lld x %lld", (long long) sh.first, (long long) sh.second);
        decode(40, sh.first, sh.second, h, 0, name);
    }
    for (int skip = 0; skip < 4; skip += 2)
        for (const auto& sh : {std::pair<int64_t, int64_t>{64, 2048}, {8192, 2048}, {2048, 4096}, {512, 2048}}) {
            std::vector<uint8_t> h((size_t) (sh.first * (sh.second / 32) * 34 + skip));
            for (auto& v : h) v = (uint8_t) rng();
            for (size_t b = (size_t) skip; b + 34 <= h.size(); b += 34) {   // any finite scale
                uint16_t d;
                std::memcpy(&d, &h[b], 2);
                if ((d & 0x7C00) == 0x7C00) d = (uint16_t) (d & ~0x4000);
                std::memcpy(&h[b], &d, 2);
            }
            char name[96];
            std::snprintf(name, sizeof name, "Q8_0: random blocks, %lld x %lld, %d bytes off", (long long) sh.first, (long long) sh.second, skip);
            decode(8, sh.first, sh.second, h, skip, name);
        }
    // norms
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const auto& sh : {std::pair<int64_t, int64_t>{7, 5120}, {4096, 5120}, {4096, 2048}, {300, 2560}}) {
        const int64_t T = sh.first, H = sh.second, n = T * H;
        std::vector<uint16_t> x((size_t) n);
        for (auto& v : x) {
            const float f = nd(rng) * 3.0f;
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = (uint16_t) (u >> 16);
        }
        std::vector<float> w((size_t) H);
        for (auto& v : w) v = 1.0f + 0.4f * nd(rng);
        w[3] = 3e6f;   // past FP16: saturated
        Dev<uint16_t> dx((size_t) n), h1((size_t) n), h2((size_t) n), h3((size_t) n);
        Dev<float> dw((size_t) H), f1((size_t) n), f2((size_t) n);
        dx.up(x);
        dw.up(w);
        kernels::rms_norm_rows(dx.p, dw.p, f1.p, T, H, 1e-6f, nullptr);
        kernels::f32_to_f16_sat(f1.p, h1.p, n, nullptr);
        kernels::rms_norm_rows_f16(dx.p, dw.p, h2.p, f2.p, T, H, 1e-6f, nullptr);
        kernels::rms_norm_rows_f16(dx.p, dw.p, h3.p, nullptr, T, H, 1e-6f, nullptr);
        ck(cudaDeviceSynchronize(), "sync");
        const auto a = h1.down((size_t) n), b = h2.down((size_t) n), c = h3.down((size_t) n);
        const auto fa = f1.down((size_t) n), fb = f2.down((size_t) n);
        char name[96];
        std::snprintf(name, sizeof name, "norm: %lld rows of %lld", (long long) T, (long long) H);
        check(name, a == b && a == c && std::memcmp(fa.data(), fb.data(), fa.size() * 4) == 0);
        if (T == 4096) {
            const double t0 = us([&] { kernels::rms_norm_rows(dx.p, dw.p, f1.p, T, H, 1e-6f, nullptr); kernels::f32_to_f16_sat(f1.p, h1.p, n, nullptr); });
            const double t1 = us([&] { kernels::rms_norm_rows_f16(dx.p, dw.p, h3.p, nullptr, T, H, 1e-6f, nullptr); });
            const double t2 = us([&] { kernels::rms_norm_rows_f16(dx.p, dw.p, h2.p, f2.p, T, H, 1e-6f, nullptr); });
            std::printf("  the two kernels %.0f us, the one %.0f, with the rows kept %.0f\n", t0, t1, t2);
        }
    }
    // SwiGLUs
    for (const auto& sh : {std::pair<int64_t, int64_t>{3, 17408}, {4096, 17408}, {4096, 512}}) {
        const int64_t T = sh.first, W = sh.second, n = T * W;
        std::vector<float> g((size_t) n), u((size_t) n);
        for (auto& v : g) v = nd(rng) * 4.0f;
        for (auto& v : u) v = nd(rng) * 4.0f;
        g[1] = std::numeric_limits<float>::infinity();
        g[2] = -std::numeric_limits<float>::infinity();
        g[5] = std::numeric_limits<float>::quiet_NaN();
        u[7] = 1e30f;
        g[9] = 200.0f;
        g[11] = -200.0f;
        const float scales[2] = {0.37f, 1.9f};
        Dev<float> dg((size_t) n), du((size_t) n), f((size_t) n), ds(2);
        Dev<uint16_t> h1((size_t) n), h2((size_t) n);
        dg.up(g);
        du.up(u);
        ds.up({scales[0], scales[1]});
        for (int scaled = 0; scaled < 2; ++scaled) {
            const float *sg = scaled ? ds.p : nullptr, *su = scaled ? ds.p + 1 : nullptr;
            kernels::swiglu_scaled(dg.p, du.p, sg, su, f.p, T, W, W, nullptr);
            kernels::f32_to_f16_sat(f.p, h1.p, n, nullptr);
            kernels::swiglu_scaled_f16(dg.p, du.p, sg, su, h2.p, n, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            char name[96];
            std::snprintf(name, sizeof name, "SwiGLU: %lld rows of %lld%s", (long long) T, (long long) W, scaled ? ", scaled" : "");
            const auto a = h1.down((size_t) n), b = h2.down((size_t) n);
            check(name, a == b);
            for (size_t i = 0; i < a.size(); ++i)
                if (a[i] != b[i]) {
                    std::printf("  value %zu: g %g u %g: %04x vs %04x\n", i, g[i], u[i], a[i], b[i]);
                    break;
                }
        }
        if (T == 4096) {
            const double t0 = us([&] { kernels::swiglu_scaled(dg.p, du.p, ds.p, ds.p + 1, f.p, T, W, W, nullptr); kernels::f32_to_f16_sat(f.p, h1.p, n, nullptr); });
            const double t1 = us([&] { kernels::swiglu_scaled_f16(dg.p, du.p, ds.p, ds.p + 1, h2.p, n, nullptr); });
            std::printf("  the two kernels %.0f us, the one %.0f\n", t0, t1);
        }
    }
    std::printf(fails ? "FAIL\n" : "PROMPT-F16 BITWISE OK\n");
    return fails ? 1 : 0;
}
