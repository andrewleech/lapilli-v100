// tests/kernels/q8_blocks_window_test.cpp - (Lapilli) the window gemm's Format::Q8Blocks, a V100's window products (Gemma 4's
// Q8_0 matrices on iq_mmvq against the window's rows as q8_1, the epilogue by small kernels), at Gemma 4's hidden width
// (2816): every epilogue (Store into its own width and into a wider output, Add, AddBf16, SwiGLU with its bf16 rows), the
// scales (none, a tensor scale, a scale per row), one to three matrices, windows of 1 to 16 rows. Checked against double on
// the same q8_1 rows (only the fp32 sums may differ), against double on the bf16 rows (within the q8_1 rounding of each
// block), the q8_1 rows themselves (each value within its block's step), and each row's bits in a window of sixteen
// against the same row alone.
#include "basalt/kernels/window_gemm.hpp"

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

// [rows][K / 32] Q8_0 blocks (ggml's 34 bytes: an fp16 scale, 32 int8 codes), on the card and here
struct Q8Mat {
    std::vector<uint8_t> h;
    uint8_t* d = nullptr;
    int64_t rows = 0, K = 0;
    const uint8_t* blk(int64_t r, int64_t b) const { return &h[((size_t) r * (size_t) (K / 32) + (size_t) b) * 34]; }
};

Q8Mat q8_mat(int64_t rows, int64_t K) {
    Q8Mat m;
    m.rows = rows, m.K = K;
    m.h.resize((size_t) rows * (size_t) (K / 32) * 34);
    std::normal_distribution<float> nd;
    for (size_t b = 0; b < m.h.size() / 34; ++b) {
        const __half d = __float2half(0.01f * (1.0f + 0.5f * std::fabs(nd(rng))));
        std::memcpy(&m.h[b * 34], &d, 2);
        for (int k = 0; k < 32; ++k) m.h[b * 34 + 2 + k] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
    }
    m.d = dev(m.h);
    return m;
}

// The window as the product read it: its bf16 rows (widened) and its q8_1 rows (36-byte blocks: the scale and the sum as
// fp16, 32 int8 codes), both read back from the card after the call
struct Window {
    int T = 0;
    int64_t K = 0;
    std::vector<float> x;      // [T][K]
    std::vector<uint8_t> q;    // [T][K / 32] blocks
    float d(int t, int64_t b) const { return half_at(&q[((size_t) t * (size_t) (K / 32) + (size_t) b) * 36]); }
    int code(int t, int64_t k) const { return (int) (int8_t) q[((size_t) t * (size_t) (K / 32) + (size_t) (k / 32)) * 36 + 4 + (size_t) (k % 32)]; }
};

// rows t of m times the window: on the same q8_1 rows (`exact`, with `sum` the magnitude its fp32 sums round at) and on the
// bf16 rows (`plain`, with `bound` what the q8_1 rounding of the window can move it)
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
                const uint8_t* wb = m.blk(row, b);
                const double dw = half_at(wb), dx = w.d(t, b);
                long isum = 0, wabs = 0;
                double fsum = 0;
                for (int i = 0; i < 32; ++i) {
                    const int qw = (int) (int8_t) wb[2 + i];
                    isum += (long) qw * w.code(t, b * 32 + i);
                    wabs += std::abs(qw);
                    fsum += (double) qw * (double) w.x[(size_t) t * (size_t) m.K + (size_t) (b * 32 + i)];
                }
                ex += dw * dx * (double) isum;
                s += std::fabs(dw * dx * (double) isum);
                pl += dw * fsum;
                bd += dw * (double) wabs * 0.6 * dx;   // a code within half a step, the step's fp16 rounding (< 0.1 of a step)
            }
            const size_t i = (size_t) t * (size_t) m.rows + (size_t) row;
            r.exact[i] = ex, r.sum[i] = s, r.plain[i] = pl, r.bound[i] = bd;
        }
    return r;
}

void need_ws(int64_t K, int64_t rows) {
    const size_t xf = (size_t) wg::kRows * (size_t) K, qb = (size_t) wg::kRows * (size_t) (K / 32) * 36,
                 yf = 2 * (size_t) wg::kRows * (size_t) rows;
    if (xf > ws.v70_x_floats) {
        cudaFree(ws.v70_x);
        cudaMalloc(&ws.v70_x, xf * 4);
        ws.v70_x_floats = xf;
    }
    if (qb > ws.v70_q_bytes) {
        cudaFree(ws.v70_q);
        cudaMalloc(&ws.v70_q, qb);
        ws.v70_q_bytes = qb;
    }
    if (yf > ws.v70_y_floats) {
        cudaFree(ws.v70_y);
        cudaMalloc(&ws.v70_y, yf * 4);
        ws.v70_y_floats = yf;
    }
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

// the window the call read (after it): its bf16 rows from `act`, its q8_1 rows from the workspace
Window read_window(const void* act, int T, int64_t K) {
    Window w;
    w.T = T, w.K = K;
    const std::vector<uint16_t> b = host((const uint16_t*) act, (size_t) T * (size_t) K);
    w.x.resize(b.size());
    for (size_t i = 0; i < b.size(); ++i) w.x[i] = bf16_float(b[i]);
    w.q = host((const uint8_t*) ws.v70_q, (size_t) T * (size_t) (K / 32) * 36);
    return w;
}

// the q8_1 rows: each block's scale its largest value over 127 (fp16), each value within 0.6 of a step of its code
void check_q8_1(const Window& w, const std::string& name) {
    double worst = 0, worst_d = 0;
    for (int t = 0; t < w.T; ++t)
        for (int64_t b = 0; b < w.K / 32; ++b) {
            double amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, (double) std::fabs(w.x[(size_t) t * (size_t) w.K + (size_t) (b * 32 + i)]));
            const double d = w.d(t, b);
            if (amax > 0) worst_d = std::max(worst_d, std::fabs(d - amax / 127.0) / (amax / 127.0));
            for (int i = 0; i < 32; ++i) {
                const double v = w.x[(size_t) t * (size_t) w.K + (size_t) (b * 32 + i)];
                const int q = w.code(t, b * 32 + i);
                const double e = d > 0 ? std::fabs(v - d * q) / d : std::fabs(v);
                worst = std::max(worst, std::abs(q) > 127 ? 1e9 : e);
            }
        }
    expect(worst_d < 1e-3, name + ": q8_1 scales = largest value / 127 (fp16)", worst_d);
    expect(worst <= 0.6, name + ": q8_1 codes within 0.6 of a step of each value", worst);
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
    expect(e_exact < 2e-6, name + ": vs double on its q8_1 rows (of the sums' magnitude)", e_exact);
    expect(e_plain <= 1.0, name + ": vs double on its bf16 rows (of the q8_1 bound)", e_plain);
}

enum class Scale { None, Tensor, Rows };

const char* scale_name(Scale s) { return s == Scale::None ? "no scale" : s == Scale::Tensor ? "a tensor scale" : "a scale per row"; }

// Store of n matrices (rows[i] x K) for a window of T rows; out_pad extra floats per output row (a wider output)
void store_case(const std::vector<int64_t>& rows, int64_t K, int T, Scale sc, int64_t out_pad) {
    const int n = (int) rows.size();
    std::vector<Q8Mat> m;
    for (int64_t r : rows) m.push_back(q8_mat(r, K));
    for (int64_t r : rows) need_ws(K, r);
    std::vector<float> x;
    void* act = window_of(T, K, x);
    const float ts = 0.75f;
    float* d_ts = dev(std::vector<float>{ts});
    std::vector<std::vector<float>> rs(n);
    std::vector<float*> d_rs(n, nullptr), d_y(n, nullptr);
    std::normal_distribution<float> nd;
    const float sentinel = -12345.f;
    wg::Call c;
    c.fmt = wg::Format::Q8Blocks;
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
    check_q8_1(w, name);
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
    need_ws(K, rows);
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
    c.fmt = wg::Format::Q8Blocks;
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

// SwiGLU: gate and up of the same rows, a scale each; h = silu(s_g g) * (s_u u) into y (a wider output) and as bf16 rows
void swiglu_case(int64_t rows, int64_t K, int T) {
    const Q8Mat g = q8_mat(rows, K), u = q8_mat(rows, K);
    need_ws(K, rows);
    std::vector<float> x;
    void* act = window_of(T, K, x);
    const float sg = 0.9f, su = 1.1f;
    float* d_sg = dev(std::vector<float>{sg});
    float* d_su = dev(std::vector<float>{su});
    const int64_t ld = rows + 32;
    float* d_y = dev(std::vector<float>((size_t) wg::kRows * (size_t) ld, 0.f));
    void* d_h = nullptr;
    cudaMalloc(&d_h, wg::act_bytes(rows));
    wg::Call c;
    c.fmt = wg::Format::Q8Blocks;
    c.K = K;
    c.n = 2;
    c.epi = wg::Epilogue::SwiGLU;
    c.m[0].w = g.d, c.m[0].rows = rows, c.m[0].scale = d_sg, c.m[0].y = d_y, c.m[0].ld_y = ld;
    c.m[1].w = u.d, c.m[1].rows = rows, c.m[1].scale = d_su;
    c.act_out = d_h;
    wg::gemm(c, act, T, ws, nullptr);
    cudaDeviceSynchronize();
    const std::string err = cudaGetErrorString(cudaGetLastError());
    const std::string name = "SwiGLU " + std::to_string(rows) + "+" + std::to_string(rows) + " x" + std::to_string(K) + ", T=" + std::to_string(T);
    expect(err == "no error", name + ": runs", 0);
    const Window w = read_window(act, T, K);
    // the two products as the call left them in the workspace: gate, then up
    const std::vector<float> gu = host(ws.v70_y, 2 * (size_t) T * (size_t) rows);
    const std::ptrdiff_t half = (std::ptrdiff_t) ((size_t) T * (size_t) rows);
    const std::vector<float> gy(gu.begin(), gu.begin() + half), uy(gu.begin() + half, gu.end());
    check_rows(gy, rows, ref_of(g, w), T, rows, [](int64_t) { return 1.0; }, name + ", gate");
    check_rows(uy, rows, ref_of(u, w), T, rows, [](int64_t) { return 1.0; }, name + ", up");
    const std::vector<float> y = host(d_y, (size_t) wg::kRows * (size_t) ld);
    const std::vector<uint16_t> h = host((const uint16_t*) d_h, (size_t) T * (size_t) rows);
    double worst = 0;
    bool same16 = true;
    for (int t = 0; t < T; ++t)
        for (int64_t r = 0; r < rows; ++r) {
            const size_t i = (size_t) t * (size_t) rows + (size_t) r;
            const double gv = sg * (double) gy[i], uv = su * (double) uy[i];
            const double want = gv / (1.0 + std::exp(-gv)) * uv;
            const double got = y[(size_t) t * (size_t) ld + (size_t) r];
            const double e = std::fabs(got - want) / (std::fabs(want) + 1e-6);
            worst = std::isnan(e) ? INFINITY : std::max(worst, e);
            same16 = same16 && h[i] == float_bf16((float) got);
        }
    expect(worst < 1e-5, name + ": silu(s_g g) * (s_u u) from its own products", worst);
    expect(same16, name + ": its bf16 rows = the stored rows rounded (bitwise)", 0);
    cudaFree(d_y);
    cudaFree(d_h);
    cudaFree(d_sg);
    cudaFree(d_su);
    cudaFree(g.d);
    cudaFree(u.d);
    cudaFree(act);
}

// each row of a window of 16 against the same row alone (a window of one): the same bits?
void window_case(int64_t rows, int64_t K) {
    const Q8Mat m = q8_mat(rows, K);
    need_ws(K, rows);
    std::vector<float> x;
    void* act = window_of(wg::kRows, K, x);
    float* d_x = dev(x);
    float* d_y = dev(std::vector<float>((size_t) wg::kRows * (size_t) rows, 0.f));
    float* d_1 = dev(std::vector<float>((size_t) rows, 0.f));
    void* act1 = nullptr;
    cudaMalloc(&act1, wg::act_bytes(K));
    wg::Call c;
    c.fmt = wg::Format::Q8Blocks;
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
    const std::string name = "Store " + std::to_string(rows) + " x" + std::to_string(K) + ": each row of a window of 16 = the row alone";
    expect(err == "no error", name + ": runs", 0);
    if (differ) std::printf("    %d of 16 rows differ from the row alone, largest gap %.3g of the value\n", differ, gap);
    expect(differ == 0, name + " (bitwise)", gap);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_1);
    cudaFree(act1);
    cudaFree(m.d);
    cudaFree(act);
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int64_t E = 2816;   // Gemma 4 26B A4B's hidden width
    for (int T : {1, 2, 5, 8, 16}) store_case({4096}, E, T, Scale::None, 0);
    store_case({4096}, E, 16, Scale::Tensor, 0);
    store_case({4096}, E, 7, Scale::Rows, 0);   // the head's scale per row
    store_case({2048}, E, 16, Scale::Tensor, 64);   // into a wider output
    store_case({4096, 2048, 2048}, E, 16, Scale::Tensor, 0);   // a window layer's q, k, v in one call
    store_case({2816}, 4096, 9, Scale::Tensor, 0);   // back to the hidden width
    add_case(2816, 4096, 16, false);
    add_case(2816, 4096, 3, true);
    swiglu_case(2112, E, 16);
    swiglu_case(2112, E, 1);
    window_case(4096, E);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails ? 1 : 0;
}
