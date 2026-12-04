// tests/kernels/q8_gemm_v70_parity.cpp - (Lapilli, V100) prefill::q8's two V100 kernels: the FP16 tensor-core one
// (gemm_v70_hmma_kernel) must give the dp4a one's bits (gemm_v70_kernel), at every shape and token count.
//
// The products of a prompt chunk against Q8_0 planes (Inkling 2 Mini's attention projections: fused Q/K/V 8664, Q 6552,
// K and V 1056 rows of 2304 values, the output 2304 rows of 3072) and odd small shapes, codes over the whole int8 range
// (-128 included), scales of both kinds at random. Checked:
//   1. the two kernels' outputs bitwise equal, Store and Add, at 1 to 4096 tokens; the columns past each row untouched;
//   2. a sample of outputs against a double reference (the integer dots exact, then a_scale * w_scale);
//   3. a row's bits at 17, 257 and 4096 tokens alike (the chunk length does not change them);
//   4. three segments in one gemm_segmented call against three gemm calls, bitwise; a segment's scale against the product's
//      values times it;
//   5. timing at 16 to 4096 tokens, the dp4a kernel against the tensor cores (the same bits: the faster one can be picked
//      by size at no cost to the numbers).
// Exit 77 on anything but a V100 (compute capability 7.x), 1 on the first failure.
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace q8 = basalt::prefill::q8;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// a Q8_0 matrix in planes: int8 codes [rows][cols], its FP16 block scales transposed [cols / 32][scale_plane_ld(rows)]
struct Weight {
    int64_t rows = 0, cols = 0;
    std::vector<int8_t> codes;
    std::vector<uint16_t> scales_t;   // FP16 bits
    int8_t* d_codes = nullptr;
    uint16_t* d_scales = nullptr;
};
Weight make_weight(std::mt19937& rng, int64_t rows, int64_t cols) {
    Weight w;
    w.rows = rows;
    w.cols = cols;
    std::uniform_int_distribution<int> code(-128, 127), ex(-12, -5);
    std::uniform_real_distribution<float> m(1.0f, 2.0f);
    w.codes.resize((size_t) (rows * cols));
    for (int8_t& c : w.codes) c = (int8_t) code(rng);
    const int64_t ld = q8::scale_plane_ld(rows), nb = cols / 32;
    w.scales_t.assign((size_t) (nb * ld), 0);   // the padded rows' scales 0, as transpose_scales leaves them
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            w.scales_t[(size_t) (b * ld + r)] = __half_as_ushort(__float2half(std::ldexp(m(rng), ex(rng))));
        }
    ck(cudaMalloc(&w.d_codes, w.codes.size()), "malloc codes");
    ck(cudaMemcpy(w.d_codes, w.codes.data(), w.codes.size(), cudaMemcpyHostToDevice), "cpy codes");
    ck(cudaMalloc(&w.d_scales, w.scales_t.size() * 2), "malloc scales");
    ck(cudaMemcpy(w.d_scales, w.scales_t.data(), w.scales_t.size() * 2, cudaMemcpyHostToDevice), "cpy scales");
    return w;
}
void free_weight(Weight& w) {
    cudaFree(w.d_codes);
    cudaFree(w.d_scales);
    w.d_codes = nullptr;
    w.d_scales = nullptr;
}

// a chunk's activations in planes: int8 codes [ntok][cols], FP32 block scales [cols / 32][act_scale_ld(ntok)]
struct Act {
    int64_t ntok = 0, cols = 0;
    std::vector<int8_t> codes;
    std::vector<float> scales;   // [cols / 32][ntok], as the reference reads them
    void* d = nullptr;
};
Act make_act(std::mt19937& rng, int64_t ntok, int64_t cols) {
    Act a;
    a.ntok = ntok;
    a.cols = cols;
    std::uniform_int_distribution<int> code(-128, 127), ex(-9, -2);
    std::uniform_real_distribution<float> m(1.0f, 2.0f);
    a.codes.resize((size_t) (ntok * cols));
    for (int8_t& c : a.codes) c = (int8_t) code(rng);
    const int64_t nb = cols / 32, ld = q8::act_scale_ld(ntok);
    a.scales.resize((size_t) (nb * ntok));
    for (float& s : a.scales) s = std::ldexp(m(rng), ex(rng));
    const size_t bytes = q8::act_bytes(ntok, cols);
    ck(cudaMalloc(&a.d, bytes), "malloc act");
    ck(cudaMemset(a.d, 0, bytes), "zero act");
    ck(cudaMemcpy(a.d, a.codes.data(), a.codes.size(), cudaMemcpyHostToDevice), "cpy act codes");
    float* sc = q8::act_scales(a.d, ntok, cols);
    std::vector<float> plane((size_t) (nb * ld), 0.0f);
    for (int64_t b = 0; b < nb; ++b)
        for (int64_t t = 0; t < ntok; ++t) plane[(size_t) (b * ld + t)] = a.scales[(size_t) (b * ntok + t)];
    ck(cudaMemcpy(sc, plane.data(), plane.size() * 4, cudaMemcpyHostToDevice), "cpy act scales");
    return a;
}

std::vector<float> run(int mode, const Weight& w, const Act& a, int64_t ld, bool add, const std::vector<float>& init) {
    float* d_y = nullptr;
    ck(cudaMalloc(&d_y, init.size() * 4), "malloc y");
    ck(cudaMemcpy(d_y, init.data(), init.size() * 4, cudaMemcpyHostToDevice), "cpy y");
    q8::set_v70_kernel(mode);
    q8::gemm(w.d_codes, w.d_scales, w.rows, w.cols, a.d, a.ntok, d_y, ld, add ? q8::Epilogue::Add : q8::Epilogue::Store, nullptr);
    ck(cudaDeviceSynchronize(), "gemm");
    std::vector<float> y(init.size());
    ck(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "d2h y");
    cudaFree(d_y);
    return y;
}

int failures = 0;
void fail(const char* what) {
    std::printf("FAILED: %s\n", what);
    ++failures;
}

// 1 and 2: one shape at one token count
void check_case(std::mt19937& rng, int64_t rows, int64_t cols, int64_t ntok, bool add) {
    Weight w = make_weight(rng, rows, cols);
    Act a = make_act(rng, ntok, cols);
    const int64_t ld = rows + 2;
    std::vector<float> init((size_t) (ntok * ld));
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    for (float& v : init) v = add ? u(rng) : 123.45f;
    const auto y1 = run(1, w, a, ld, add, init);
    const auto y2 = run(2, w, a, ld, add, init);
    size_t diff = 0, first = 0;
    for (size_t i = 0; i < y1.size(); ++i)
        if (std::memcmp(&y1[i], &y2[i], 4) != 0) {
            if (diff == 0) first = i;
            ++diff;
        }
    char name[160];
    std::snprintf(name, sizeof name, "[%5lld tokens x %5lld rows x %4lld] %s", (long long) ntok, (long long) rows, (long long) cols,
                  add ? "Add  " : "Store");
    if (diff != 0) {
        std::printf("%s: %zu of %zu outputs differ, first token %zu row %zu: %.9g (dp4a) vs %.9g (tensor cores)\n", name, diff,
                    y1.size(), first / (size_t) ld, first % (size_t) ld, y1[first], y2[first]);
        fail("the tensor cores against the dp4a kernel");
    }
    for (int64_t t = 0; t < ntok; ++t)
        for (int64_t r = rows; r < ld; ++r)
            if (std::memcmp(&y2[(size_t) (t * ld + r)], &init[(size_t) (t * ld + r)], 4) != 0) {
                fail("a column past the rows written");
                t = ntok;
                break;
            }
    // a sample against the double reference
    std::uniform_int_distribution<int64_t> pt(0, ntok - 1), pr(0, rows - 1);
    double worst = 0;
    const int64_t nb = cols / 32;
    for (int q = 0; q < 64; ++q) {
        const int64_t t = q == 0 ? 0 : q == 1 ? ntok - 1 : pt(rng), r = q == 0 ? 0 : q == 1 ? rows - 1 : pr(rng);
        double sum = 0, mag = 0;
        for (int64_t b = 0; b < nb; ++b) {
            int64_t dot = 0;
            for (int i = 0; i < 32; ++i)
                dot += (int64_t) a.codes[(size_t) (t * cols + b * 32 + i)] * (int64_t) w.codes[(size_t) (r * cols + b * 32 + i)];
            const __half h = __ushort_as_half(w.scales_t[(size_t) (b * q8::scale_plane_ld(rows) + r)]);
            const double s = (double) a.scales[(size_t) (b * ntok + t)] * (double) __half2float(h);
            sum += (double) dot * s;
            mag += std::fabs((double) dot * s);
        }
        if (add) sum += init[(size_t) (t * ld + r)], mag += std::fabs(init[(size_t) (t * ld + r)]);
        const double err = std::fabs(y2[(size_t) (t * ld + r)] - sum) / (mag + 1e-30);
        worst = std::max(worst, err);
    }
    if (worst > 1e-5) fail("the tensor cores against the double reference");
    std::printf("%s: %s, reference worst %.2e\n", name, diff == 0 ? "bitwise equal" : "DIFFER", worst);
    free_weight(w);
    cudaFree(a.d);
}

// 3: a row's bits at 17, 257 and 4096 tokens
void check_invariance(std::mt19937& rng) {
    const int64_t rows = 6552, cols = 2304;
    Weight w = make_weight(rng, rows, cols);
    Act big = make_act(rng, 4096, cols);
    std::vector<float> ref;
    for (const int64_t n : {(int64_t) 17, (int64_t) 257, (int64_t) 4096}) {
        Act a = big;   // the first n tokens of the same chunk
        a.ntok = n;
        a.codes.assign(big.codes.begin(), big.codes.begin() + (size_t) (n * cols));
        std::vector<float> sc((size_t) ((cols / 32) * n));
        for (int64_t b = 0; b < cols / 32; ++b)
            for (int64_t t = 0; t < n; ++t) sc[(size_t) (b * n + t)] = big.scales[(size_t) (b * 4096 + t)];
        a.scales = sc;
        const size_t bytes = q8::act_bytes(n, cols);
        ck(cudaMalloc(&a.d, bytes), "malloc act");
        ck(cudaMemset(a.d, 0, bytes), "zero act");
        ck(cudaMemcpy(a.d, a.codes.data(), a.codes.size(), cudaMemcpyHostToDevice), "cpy codes");
        const int64_t ld_sc = q8::act_scale_ld(n);
        std::vector<float> plane((size_t) ((cols / 32) * ld_sc), 0.0f);
        for (int64_t b = 0; b < cols / 32; ++b)
            for (int64_t t = 0; t < n; ++t) plane[(size_t) (b * ld_sc + t)] = a.scales[(size_t) (b * n + t)];
        ck(cudaMemcpy(q8::act_scales(a.d, n, cols), plane.data(), plane.size() * 4, cudaMemcpyHostToDevice), "cpy scales");
        const std::vector<float> init((size_t) (n * rows), 0.0f);
        const auto y = run(2, w, a, rows, false, init);
        cudaFree(a.d);
        if (ref.empty()) {
            ref.assign(y.begin(), y.begin() + 17 * rows);
        } else if (std::memcmp(ref.data(), y.data(), ref.size() * 4) != 0) {
            std::printf("the first 17 tokens at %lld tokens differ from the chunk of 17\n", (long long) n);
            fail("a row's bits change with the chunk length");
        }
    }
    std::printf("the first 17 tokens' rows: the same bits at 17, 257 and 4096 tokens (tensor cores, 6552 x 2304)\n");
    free_weight(w);
    cudaFree(big.d);
}

// 4: three segments in one launch sequence against three gemm calls
void check_segments(std::mt19937& rng) {
    const int64_t cols = 2304, n = 1000;
    Weight w0 = make_weight(rng, 6552, cols), w1 = make_weight(rng, 1056, cols), w2 = make_weight(rng, 1056, cols);
    Act a = make_act(rng, n, cols);
    q8::set_v70_kernel(2);
    float *y0, *y1, *y2, *s0, *s1, *s2;
    for (float** p : {&y0, &y1, &y2, &s0, &s1, &s2}) ck(cudaMalloc(p, (size_t) (n * 6552) * 4), "malloc");
    q8::gemm(w0.d_codes, w0.d_scales, 6552, cols, a.d, n, y0, 6552, q8::Epilogue::Store, nullptr);
    q8::gemm(w1.d_codes, w1.d_scales, 1056, cols, a.d, n, y1, 1056, q8::Epilogue::Store, nullptr);
    q8::gemm(w2.d_codes, w2.d_scales, 1056, cols, a.d, n, y2, 1056, q8::Epilogue::Store, nullptr);
    const q8::Segment segs[3] = {{w0.d_codes, 6552, w0.d_scales, s0, 6552},
                                 {w1.d_codes, 1056, w1.d_scales, s1, 1056},
                                 {w2.d_codes, 1056, w2.d_scales, s2, 1056}};
    q8::gemm_segmented(segs, 3, cols, a.d, n, q8::Epilogue::Store, nullptr);
    ck(cudaDeviceSynchronize(), "segments");
    const std::pair<float*, float*> pairs[3] = {{y0, s0}, {y1, s1}, {y2, s2}};
    const int64_t rows[3] = {6552, 1056, 1056};
    for (int i = 0; i < 3; ++i) {
        std::vector<float> a1((size_t) (n * rows[i])), a2(a1.size());
        ck(cudaMemcpy(a1.data(), pairs[i].first, a1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(a2.data(), pairs[i].second, a2.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        if (std::memcmp(a1.data(), a2.data(), a1.size() * 4) != 0) fail("a segment against its gemm alone");
    }
    std::printf("three segments (6552, 1056, 1056 x 2304) in one gemm_segmented: each its gemm's bits\n");
    // a segment's scale: the product's values times it, rounded once, on both kernels
    float* d_f = nullptr;
    const float f = 0.7853981f;
    ck(cudaMalloc(&d_f, 4), "malloc");
    ck(cudaMemcpy(d_f, &f, 4, cudaMemcpyHostToDevice), "cpy");
    for (const int mode : {1, 2}) {
        q8::set_v70_kernel(mode);
        q8::Segment sc = segs[1];
        sc.scale = d_f;
        q8::gemm_segmented(&sc, 1, cols, a.d, n, q8::Epilogue::Store, nullptr);
        ck(cudaDeviceSynchronize(), "scaled");
        std::vector<float> a1((size_t) (n * 1056)), a2(a1.size());
        ck(cudaMemcpy(a1.data(), y1, a1.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        ck(cudaMemcpy(a2.data(), s1, a2.size() * 4, cudaMemcpyDeviceToHost), "d2h");
        for (float& v : a1) v *= f;
        if (std::memcmp(a1.data(), a2.data(), a1.size() * 4) != 0) fail("a scaled segment against its product times the scale");
    }
    q8::set_v70_kernel(2);
    std::printf("a segment's scale: its product's values times it (both kernels)\n");
    cudaFree(d_f);
    for (float* p : {y0, y1, y2, s0, s1, s2}) cudaFree(p);
    free_weight(w0);
    free_weight(w1);
    free_weight(w2);
    cudaFree(a.d);
}

// 5: timing
void bench(std::mt19937& rng) {
    struct Shape {
        const char* name;
        int64_t rows, cols;
    };
    const Shape shapes[] = {{"proj fused [8664 x 2304]", 8664, 2304},
                            {"proj Q     [6552 x 2304]", 6552, 2304},
                            {"proj K/V   [1056 x 2304]", 1056, 2304},
                            {"out        [2304 x 3072]", 2304, 3072}};
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    for (const int64_t n : {(int64_t) 16, (int64_t) 32, (int64_t) 64, (int64_t) 128, (int64_t) 256, (int64_t) 512, (int64_t) 2048,
                            (int64_t) 4096})
        for (const Shape& s : shapes) {
            Weight w = make_weight(rng, s.rows, s.cols);
            Act a = make_act(rng, n, s.cols);
            float* d_y = nullptr;
            ck(cudaMalloc(&d_y, (size_t) (n * s.rows) * 4), "malloc y");
            float ms[3] = {0, 0, 0};
            for (const int mode : {1, 2}) {
                q8::set_v70_kernel(mode);
                for (int i = 0; i < 3; ++i)
                    q8::gemm(w.d_codes, w.d_scales, s.rows, s.cols, a.d, n, d_y, s.rows, q8::Epilogue::Store, nullptr);
                ck(cudaEventRecord(e0), "record");
                const int iters = n <= 512 ? 50 : 10;
                for (int i = 0; i < iters; ++i)
                    q8::gemm(w.d_codes, w.d_scales, s.rows, s.cols, a.d, n, d_y, s.rows, q8::Epilogue::Store, nullptr);
                ck(cudaEventRecord(e1), "record");
                ck(cudaEventSynchronize(e1), "sync");
                ck(cudaEventElapsedTime(&ms[mode], e0, e1), "elapsed");
                ms[mode] /= iters;
            }
            const double ops = 2.0 * (double) n * (double) s.rows * (double) s.cols;
            std::printf("%s x %5lld tokens: dp4a %7.1f us (%5.1f TOPS), tensor cores %7.1f us (%5.1f TOPS): x%.2f\n", s.name,
                        (long long) n, ms[1] * 1e3, ops / (ms[1] * 1e9), ms[2] * 1e3, ops / (ms[2] * 1e9), ms[1] / ms[2]);
            cudaFree(d_y);
            free_weight(w);
            cudaFree(a.d);
        }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7) {
        std::printf("SKIP: the V100 kernels (compute capability 7.x)\n");
        return 77;
    }
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::mt19937 rng(20261202);
    struct Small {
        int64_t rows, cols;
    };
    for (const Small s : {Small{18, 64}, Small{66, 192}, Small{64, 128}, Small{130, 320}})
        for (const int64_t n : {(int64_t) 1, (int64_t) 7, (int64_t) 63, (int64_t) 64, (int64_t) 65, (int64_t) 130})
            for (const bool add : {false, true}) check_case(rng, s.rows, s.cols, n, add);
    struct Big {
        int64_t rows, cols;
    };
    for (const Big s : {Big{8664, 2304}, Big{6552, 2304}, Big{1056, 2304}, Big{2304, 3072}})
        for (const int64_t n : {(int64_t) 1, (int64_t) 16, (int64_t) 17, (int64_t) 257, (int64_t) 1000, (int64_t) 4096})
            for (const bool add : {false, true}) check_case(rng, s.rows, s.cols, n, add);
    check_invariance(rng);
    check_segments(rng);
    bench(rng);
    q8::set_v70_kernel(0);
    if (failures != 0) {
        std::printf("FAILED: %d checks\n", failures);
        return 1;
    }
    std::printf("RESULT: the tensor-core kernel gives the dp4a kernel's bits at every shape and token count\n");
    return 0;
}
