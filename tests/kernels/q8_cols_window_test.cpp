// tests/kernels/q8_cols_window_test.cpp - (Lapilli) the window gemm's Format::Q8Cols, a V100's window products (Gemma 4's
// Q8 matrices, dp4a against the window's rows as int8), at Gemma 4's hidden width (2816): every epilogue (Store into its own
// width and into a wider output, Add, AddBf16), the scales (none, a tensor scale, a scale per row), one to three matrices,
// windows of 1 to 20 rows, a launch whose shared memory holds fewer columns. Checked against double on the same int8 rows
// (only the fp32 sums may differ), against double on the bf16 rows (within the int8 rounding of each 32 values), each row's bits
// in a window of sixty-four against the same row alone, and each matrix's in a call of three against the matrix alone.
//   q8_cols_window_test [--bench]   (the times at Gemma 4's shapes, against iq_mmvq's on the same values as Q8_0 blocks)
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "kernels/cuda/window_gemm_v70.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace wg = basalt::kernels::wgemm;

namespace {

std::mt19937 rng(11);
int fails = 0;
wg::Workspace ws;

void expect(bool ok, const std::string& what, double err) {
    std::printf("%-76s %s (%.3g)\n", what.c_str(), ok ? "ok" : "FAIL", err);
    if (!ok) ++fails;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

float bf16_float(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t float_bf16(float f) {   // round to nearest even, as __float2bfloat16_rn on a finite value
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float half_at(const uint8_t* p) {
    __half_raw r;
    std::memcpy(&r.x, p, 2);
    return __half2float(__half(r));
}

// a Q8Cols matrix (int8 codes [rows][K], then their fp16 scales [K / 32][ld]), on the card and here
struct Q8Mat {
    std::vector<uint8_t> h;
    uint8_t* d = nullptr;
    int64_t rows = 0, K = 0;
    int code(int64_t r, int64_t k) const { return (int) (int8_t) h[(size_t) r * (size_t) K + (size_t) k]; }
    float scale(int64_t r, int64_t b) const {
        return half_at(&h[(size_t) rows * (size_t) K + 2 * ((size_t) b * (size_t) wg::q8_cols_ld(rows) + (size_t) r)]);
    }
};

Q8Mat q8_mat(int64_t rows, int64_t K) {
    Q8Mat m;
    m.rows = rows, m.K = K;
    m.h.resize((size_t) wg::q8_cols_bytes(rows, K));
    std::normal_distribution<float> nd;
    const size_t codes = (size_t) rows * (size_t) K;
    for (size_t i = 0; i < codes; ++i) m.h[i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    for (size_t i = codes; i + 1 < m.h.size(); i += 2) {
        const __half d = __float2half(0.01f * (1.0f + 0.5f * std::fabs(nd(rng))));
        std::memcpy(&m.h[i], &d, 2);
    }
    m.d = dev(m.h);
    return m;
}

// The window as the product reads it: its bf16 rows (widened) and its int8 rows as the kernel rounds them (each 32 values by
// d = the largest / 127)
struct Window {
    int T = 0;
    int64_t K = 0;
    std::vector<float> x;      // [T][K]
    std::vector<float> ds;     // [T][K / 32]
    std::vector<int8_t> q;     // [T][K]
    float d(int t, int64_t b) const { return ds[(size_t) t * (size_t) (K / 32) + (size_t) b]; }
    int code(int t, int64_t k) const { return q[(size_t) t * (size_t) K + (size_t) k]; }
};

// rows t of m times the window: on the same int8 rows (`exact`, with `sum` the magnitude its fp32 sums round at) and on the
// bf16 rows (`plain`, with `bound` what the int8 rounding of the window can move it)
struct Ref {
    std::vector<double> exact, sum, plain, bound;
};

Ref ref_of(const Q8Mat& m, const Window& w) {
    const int64_t nb = m.K / 32;
    Ref r;
    const size_t n = (size_t) w.T * (size_t) m.rows;
    r.exact.assign(n, 0), r.sum.assign(n, 0), r.plain.assign(n, 0), r.bound.assign(n, 0);
    for (int t = 0; t < w.T; ++t)
        for (int64_t row = 0; row < m.rows; ++row) {
            double ex = 0, s = 0, pl = 0, bd = 0;
            for (int64_t b = 0; b < nb; ++b) {
                const double dw = m.scale(row, b), dx = w.d(t, b);
                long isum = 0, wabs = 0;
                double fsum = 0;
                for (int i = 0; i < 32; ++i) {
                    const int qw = m.code(row, b * 32 + i);
                    isum += (long) qw * w.code(t, b * 32 + i);
                    wabs += std::abs(qw);
                    fsum += (double) qw * (double) w.x[(size_t) t * (size_t) m.K + (size_t) (b * 32 + i)];
                }
                ex += dw * dx * (double) isum;
                s += std::fabs(dw * dx * (double) isum);
                pl += dw * fsum;
                bd += dw * (double) wabs * 0.501 * dx;   // a code within half a step
            }
            const size_t i = (size_t) t * (size_t) m.rows + (size_t) row;
            r.exact[i] = ex, r.sum[i] = s, r.plain[i] = pl, r.bound[i] = bd;
        }
    return r;
}

// T random rows of K values packed as the window (bf16), on the card; `x` the floats
void* window_of(int T, int64_t K, std::vector<float>& x) {
    std::normal_distribution<float> nd;
    x.resize((size_t) T * (size_t) K);
    for (float& v : x) v = nd(rng);
    float* dx = dev(x);
    void* act = nullptr;
    cudaMalloc(&act, wg::act_bytes(K));
    wg::pack(dx, K, K, T, act, nullptr);
    cudaDeviceSynchronize();
    cudaFree(dx);
    return act;
}

// the window a call reads, from the bf16 rows in `act`
Window read_window(const void* act, int T, int64_t K) {
    Window w;
    w.T = T, w.K = K;
    const std::vector<uint16_t> b = host((const uint16_t*) act, (size_t) T * (size_t) K);
    w.x.resize(b.size()), w.q.resize(b.size()), w.ds.resize(b.size() / 32);
    for (size_t i = 0; i < b.size(); ++i) w.x[i] = bf16_float(b[i]);
    for (size_t k = 0; k < w.ds.size(); ++k) {
        const float* v = &w.x[k * 32];
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
        const float id = amax > 0.f ? 127.f / amax : 0.f;
        w.ds[k] = amax * (1.f / 127.f);
        for (int i = 0; i < 32; ++i) w.q[k * 32 + (size_t) i] = (int8_t) (std::fmaf(v[i], id, 12582912.f) - 12582912.f);
    }
    return w;
}

// a product's rows [T][rows] (ld apart) against the references, scaled by s(r)
template <class S>
void check_rows(const std::vector<float>& y, int64_t ld, const Ref& r, int T, int64_t rows, S scale, const std::string& name) {
    double e_exact = 0, e_plain = 0;
    for (int t = 0; t < T; ++t)
        for (int64_t row = 0; row < rows; ++row) {
            const size_t i = (size_t) t * (size_t) rows + (size_t) row;
            const double s = scale(row), got = y[(size_t) t * (size_t) ld + (size_t) row];
            const double a = std::fabs(got - s * r.exact[i]) / (std::fabs(s) * r.sum[i] + 1e-30);
            const double b = std::fabs(got - s * r.plain[i]) / (std::fabs(s) * (r.bound[i] + 2e-6 * r.sum[i]) + 1e-30);
            e_exact = std::isnan(a) ? INFINITY : std::max(e_exact, a);
            e_plain = std::isnan(b) ? INFINITY : std::max(e_plain, b);
        }
    expect(e_exact < 2e-6, name + ": vs double on its int8 rows (of the sums' magnitude)", e_exact);
    expect(e_plain <= 1.0, name + ": vs double on its bf16 rows (of the int8 bound)", e_plain);
}

enum class Scale { None, Tensor, Rows };

const char* scale_name(Scale s) { return s == Scale::None ? "no scale" : s == Scale::Tensor ? "a tensor scale" : "a scale per row"; }

// Store of n matrices (rows[i] x K) for a window of T rows; out_pad extra floats per output row (a wider output)
void store_case(const std::vector<int64_t>& rows, int64_t K, int T, Scale sc, int64_t out_pad) {
    const int n = (int) rows.size();
    std::vector<Q8Mat> m;
    for (int64_t r : rows) m.push_back(q8_mat(r, K));
    std::vector<float> x;
    void* act = window_of(T, K, x);
    const float ts = 0.75f;
    float* d_ts = dev(std::vector<float>{ts});
    std::vector<std::vector<float>> rs(n);
    std::vector<float*> d_rs(n, nullptr), d_y(n, nullptr);
    std::normal_distribution<float> nd;
    const float sentinel = -12345.f;
    wg::Call c;
    c.fmt = wg::Format::Q8Cols;
    c.K = K;
    c.n = n;
    c.epi = wg::Epilogue::Store;
    for (int i = 0; i < n; ++i) {
        rs[i].resize((size_t) rows[i]);
        for (float& v : rs[i]) v = 0.5f + 0.25f * std::fabs(nd(rng));
        d_rs[i] = dev(rs[i]);
        const int64_t ld = rows[i] + out_pad;
        d_y[i] = dev(std::vector<float>((size_t) wg::kRows * (size_t) ld, sentinel));
        c.m[i].w = m[i].d;
        c.m[i].rows = rows[i];
        c.m[i].scale = sc == Scale::Tensor ? d_ts : nullptr;
        c.m[i].row_scales = sc == Scale::Rows ? d_rs[i] : nullptr;
        c.m[i].y = d_y[i];
        c.m[i].ld_y = ld;
    }
    wg::gemm(c, act, T, ws, nullptr);
    cudaDeviceSynchronize();
    const std::string err = cudaGetErrorString(cudaGetLastError());
    std::string shape;
    for (int i = 0; i < n; ++i) shape += (i ? "+" : "") + std::to_string(rows[i]);
    const std::string name = "Store " + shape + " x" + std::to_string(K) + ", T=" + std::to_string(T) + ", " + scale_name(sc) +
                             (out_pad ? ", wider output" : "");
    expect(err == "no error", name + ": runs", 0);
    const Window w = read_window(act, T, K);
    for (int i = 0; i < n; ++i) {
        const int64_t ld = rows[i] + out_pad;
        const std::vector<float> y = host(d_y[i], (size_t) wg::kRows * (size_t) ld);
        const Ref r = ref_of(m[i], w);
        const std::vector<float>& rsi = rs[i];
        check_rows(y, ld, r, T, rows[i], [&](int64_t row) { return sc == Scale::Tensor ? (double) ts : sc == Scale::Rows ? (double) rsi[(size_t) row] : 1.0; },
                   name + (n > 1 ? ", matrix " + std::to_string(i) : ""));
        bool untouched = true;   // the padding of each row, and the rows past T
        for (int t = 0; t < wg::kRows; ++t)
            for (int64_t col = 0; col < ld; ++col)
                if ((t >= T || col >= rows[i]) && y[(size_t) t * (size_t) ld + (size_t) col] != sentinel) untouched = false;
        expect(untouched, name + (n > 1 ? ", matrix " + std::to_string(i) : "") + ": nothing written past its rows", 0);
        cudaFree(d_y[i]);
        cudaFree(d_rs[i]);
        cudaFree(m[i].d);
    }
    cudaFree(d_ts);
    cudaFree(act);
}

// Add and AddBf16 into outputs that hold earlier values; a tensor scale
void add_case(int64_t rows, int64_t K, int T, bool bf16) {
    const Q8Mat m = q8_mat(rows, K);
    std::vector<float> x;
    void* act = window_of(T, K, x);
    const float ts = 1.25f;
    float* d_ts = dev(std::vector<float>{ts});
    std::normal_distribution<float> nd;
    std::vector<float> y0((size_t) wg::kRows * (size_t) rows);
    for (float& v : y0) v = nd(rng);
    std::vector<uint16_t> h0(y0.size());
    for (size_t i = 0; i < y0.size(); ++i) h0[i] = float_bf16(y0[i]);
    float* d_y = dev(y0);
    uint16_t* d_h = dev(h0);
    wg::Call c;
    c.fmt = wg::Format::Q8Cols;
    c.K = K;
    c.epi = bf16 ? wg::Epilogue::AddBf16 : wg::Epilogue::Add;
    c.m[0].w = m.d;
    c.m[0].rows = rows;
    c.m[0].scale = d_ts;
    c.m[0].y = bf16 ? nullptr : d_y;
    c.m[0].y16 = bf16 ? d_h : nullptr;
    c.m[0].ld_y = rows;
    wg::gemm(c, act, T, ws, nullptr);
    cudaDeviceSynchronize();
    const std::string err = cudaGetErrorString(cudaGetLastError());
    const std::string name = std::string(bf16 ? "AddBf16 " : "Add ") + std::to_string(rows) + " x" + std::to_string(K) + ", T=" + std::to_string(T);
    expect(err == "no error", name + ": runs", 0);
    const Window w = read_window(act, T, K);
    const Ref r = ref_of(m, w);
    double worst = 0;
    bool rest = true;
    if (bf16) {   // bf16(float(y16) + s W x), rounded once: within one bf16 step of the exact sum
        const std::vector<uint16_t> h = host(d_h, h0.size());
        for (size_t i = 0; i < h.size(); ++i) {
            if (i >= (size_t) T * (size_t) rows) {
                rest = rest && h[i] == h0[i];
                continue;
            }
            const double want = (double) bf16_float(h0[i]) + ts * r.exact[i];
            const double step = std::ldexp(1.0, std::ilogb(std::max(std::fabs(want), 1e-30)) - 7);
            const double e = (std::fabs((double) bf16_float(h[i]) - want) - 2e-6 * ts * r.sum[i]) / step;
            worst = std::isnan(e) ? INFINITY : std::max(worst, e);
        }
        expect(worst <= 1.0, name + ": within one bf16 step of the exact sum", worst);
    } else {
        const std::vector<float> y = host(d_y, y0.size());
        for (size_t i = 0; i < y.size(); ++i) {
            if (i >= (size_t) T * (size_t) rows) {
                rest = rest && y[i] == y0[i];
                continue;
            }
            const double want = (double) y0[i] + ts * r.exact[i];
            const double e = std::fabs((double) y[i] - want) / (std::fabs((double) y0[i]) * 1.2e-7 + ts * r.sum[i] * 2e-6 + 1e-30);
            worst = std::isnan(e) ? INFINITY : std::max(worst, e);
        }
        expect(worst <= 1.0, name + ": the earlier value plus the product (fp32 add)", worst);
    }
    expect(rest, name + ": the rows past T untouched", 0);
    cudaFree(d_y);
    cudaFree(d_h);
    cudaFree(d_ts);
    cudaFree(m.d);
    cudaFree(act);
}

// each row of a window of 64 against the same row alone (a window of one): the same bits?
void window_case(int64_t rows, int64_t K) {
    const Q8Mat m = q8_mat(rows, K);
    std::vector<float> x;
    void* act = window_of(wg::kRows, K, x);
    float* d_x = dev(x);
    float* d_y = dev(std::vector<float>((size_t) wg::kRows * (size_t) rows, 0.f));
    float* d_1 = dev(std::vector<float>((size_t) rows, 0.f));
    void* act1 = nullptr;
    cudaMalloc(&act1, wg::act_bytes(K));
    wg::Call c;
    c.fmt = wg::Format::Q8Cols;
    c.K = K;
    c.m[0].w = m.d, c.m[0].rows = rows, c.m[0].y = d_y, c.m[0].ld_y = rows;
    wg::gemm(c, act, wg::kRows, ws, nullptr);
    const std::vector<float> all = host(d_y, (size_t) wg::kRows * (size_t) rows);
    int differ = 0;
    double gap = 0;
    for (int t = 0; t < wg::kRows; ++t) {
        wg::pack(d_x + (size_t) t * (size_t) K, K, K, 1, act1, nullptr);
        c.m[0].y = d_1;
        wg::gemm(c, act1, 1, ws, nullptr);
        const std::vector<float> one = host(d_1, (size_t) rows);
        if (std::memcmp(one.data(), all.data() + (size_t) t * (size_t) rows, (size_t) rows * 4) != 0) {
            ++differ;
            for (int64_t r = 0; r < rows; ++r)
                gap = std::max(gap, (double) std::fabs(one[(size_t) r] - all[(size_t) t * (size_t) rows + (size_t) r]) /
                                        std::max(1e-30, (double) std::fabs(all[(size_t) t * (size_t) rows + (size_t) r])));
        }
    }
    cudaDeviceSynchronize();
    const std::string err = cudaGetErrorString(cudaGetLastError());
    const std::string name = "Store " + std::to_string(rows) + " x" + std::to_string(K) + ": each row of a window of 64 = the row alone";
    expect(err == "no error", name + ": runs", 0);
    if (differ) std::printf("    %d of 64 rows differ from the row alone, largest gap %.3g of the value\n", differ, gap);
    expect(differ == 0, name + " (bitwise)", gap);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_1);
    cudaFree(act1);
    cudaFree(m.d);
    cudaFree(act);
}

// three matrices in one call against each alone, at each plan: the same bits?
void calls_case(int64_t K, int T) {
    const int64_t rows[3] = {1000, 2048, 333};
    Q8Mat m[3];
    float *d_all[3], *d_one = dev(std::vector<float>((size_t) T * 2048, 0.f));
    for (int i = 0; i < 3; ++i) {
        m[i] = q8_mat(rows[i], K);
        d_all[i] = dev(std::vector<float>((size_t) T * (size_t) rows[i], 0.f));
    }
    std::vector<float> x;
    void* act = window_of(T, K, x);
    int differ = 0;
    for (int plan : {1, 2}) {
        wg::v70::force_plan(plan);
        wg::Call c;
        c.fmt = wg::Format::Q8Cols;
        c.K = K;
        c.n = 3;
        for (int i = 0; i < 3; ++i) c.m[i].w = m[i].d, c.m[i].rows = rows[i], c.m[i].y = d_all[i], c.m[i].ld_y = rows[i];
        wg::gemm(c, act, T, ws, nullptr);
        for (int i = 0; i < 3; ++i) {
            wg::Call o;
            o.fmt = wg::Format::Q8Cols;
            o.K = K;
            o.m[0] = c.m[i];
            o.m[0].y = d_one;
            wg::gemm(o, act, T, ws, nullptr);
            const size_t n = (size_t) T * (size_t) rows[i];
            if (std::memcmp(host(d_one, n).data(), host(d_all[i], n).data(), n * 4) != 0) ++differ;
        }
    }
    wg::v70::force_plan(0);
    expect(differ == 0, "three matrices in a call x" + std::to_string(K) + ", T=" + std::to_string(T) + ": each = the matrix alone (bitwise)", differ);
    for (int i = 0; i < 3; ++i) {
        cudaFree(m[i].d);
        cudaFree(d_all[i]);
    }
    cudaFree(d_one);
    cudaFree(act);
}

// the time of a call, warm, in a stream (us): this kernel by each plan and by its own; iq_mmvq on
// Q8_0 blocks of the same shape (a launch a matrix, its epilogue not counted)
void bench_case(const char* what, const std::vector<int64_t>& rows, int64_t K) {
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<uint8_t*> w, blocks;
    std::vector<float*> y;
    double mb = 0;
    for (int64_t r : rows) {
        uint8_t *p = nullptr, *b = nullptr;
        float* o = nullptr;
        cudaMalloc(&p, (size_t) wg::q8_cols_bytes(r, K));
        cudaMemset(p, 1, (size_t) wg::q8_cols_bytes(r, K));
        cudaMalloc(&b, (size_t) r * (size_t) (K / 32) * 34 + 4096);
        cudaMemset(b, 1, (size_t) r * (size_t) (K / 32) * 34);
        cudaMalloc(&o, (size_t) 16 * (size_t) r * 4);
        w.push_back(p), blocks.push_back(b), y.push_back(o);
        mb += (double) r * (double) K * 34 / 32 / 1e6;
    }
    std::vector<float> x;
    void* act = window_of(16, K, x);
    void* q81 = nullptr;
    cudaMalloc(&q81, (size_t) 16 * (size_t) (K / 32) * 36);
    float* dx = dev(x);
    basalt::kernels::quantize_q8_1_rows(dx, 16, K, q81, st);
    const int reps = mb > 200 ? 20 : 200;
    auto time = [&](auto&& run) {
        for (int i = 0; i < 5; ++i) run();
        cudaEventRecord(e0, st);
        for (int i = 0; i < reps; ++i) run();
        cudaEventRecord(e1, st);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        return 1000.0 * ms / reps;
    };
    std::printf("%-34s %7.1f MB\n", what, mb);
    for (int T : {1, 2, 4, 7, 8, 16}) {
        wg::Call c;
        c.fmt = wg::Format::Q8Cols;
        c.K = K;
        c.n = (int) rows.size();
        for (int i = 0; i < c.n; ++i) c.m[i].w = w[(size_t) i], c.m[i].rows = rows[(size_t) i], c.m[i].y = y[(size_t) i], c.m[i].ld_y = rows[(size_t) i];
        std::printf("   T=%-2d", T);
        for (int plan : {1, 2, 0}) {
            wg::v70::force_plan(plan);
            const double us = time([&] { wg::gemm(c, act, T, ws, st); });
            if (plan == 0) std::printf("  its own %6.1f us (%3.0f GB/s)", us, mb * 1e3 * ((T + 7) / 8) / us);
            else std::printf("  %s %6.1f", plan == 1 ? "many rows" : "few rows", us);
        }
        const double old = time([&] {
            for (size_t i = 0; i < rows.size(); ++i) basalt::kernels::iq_mmvq(8, blocks[i], q81, y[i], (int) K, (int) rows[i], T, st);
        });
        std::printf("  iq_mmvq %6.1f\n", old);
    }
    wg::v70::force_plan(0);
    for (size_t i = 0; i < w.size(); ++i) {
        cudaFree(w[i]);
        cudaFree(blocks[i]);
        cudaFree(y[i]);
    }
    cudaFree(act);
    cudaFree(q81);
    cudaFree(dx);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamDestroy(st);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int64_t E = 2816;   // Gemma 4 26B A4B's hidden width
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench_case("window layer's q, k, v", {4096, 2048, 2048}, E);
        bench_case("full layer's q, k", {8192, 1024}, E);
        bench_case("window layer's o", {2816}, 4096);
        bench_case("full layer's o", {2816}, 8192);
        bench_case("gate, up", {2176, 2176}, E);
        bench_case("down", {2816}, 2176);
        bench_case("drafter's q", {4096}, 1024);
        bench_case("drafter's o", {1024}, 4096);
        bench_case("drafter's pre-projection", {1024}, 5632);
        bench_case("drafter's head", {262144}, 1024);
        bench_case("head", {262144}, E);
        return 0;
    }
    for (int T : {1, 2, 5, 8, 16}) store_case({4096}, E, T, Scale::None, 0);
    store_case({4096}, E, 16, Scale::Tensor, 0);
    store_case({4096}, E, 7, Scale::Rows, 0);   // the head's scale per row
    store_case({2048}, E, 16, Scale::Tensor, 64);   // into a wider output
    store_case({4096, 2048, 2048}, E, 16, Scale::Tensor, 0);   // a window layer's q, k, v in one call
    store_case({2816}, 4096, 9, Scale::Tensor, 0);   // back to the hidden width
    store_case({333}, 12288, 20, Scale::Tensor, 0);   // a block's shared memory holds seven columns
    add_case(2816, 4096, 16, false);
    add_case(2816, 4096, 3, true);
    window_case(4096, E);
    window_case(333, 12288);
    calls_case(E, 8);
    calls_case(2176, 3);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
