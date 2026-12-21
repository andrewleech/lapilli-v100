// src/models/gemma4/kernels/kernels_parity_common.hpp - what the files of the Gemma 4 kernels parity test share: the
// failure count behind expect, the copies between host and device, the random rows, and the check groups that have a
// file of their own.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace gemma4_kernels_parity_detail {

inline int failures = 0;

inline void expect(bool ok, const char* what, double err) {
    std::printf("%-58s %s (max err %.3g)\n", what, ok ? "ok" : "FAIL", err);
    if (!ok) ++failures;
}

// (Lapilli) the card has the V100's own kernels (attn_v70.cu)
inline bool v100() {
    int major = 0, minor = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess &&
           cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, 0) == cudaSuccess && major == 7 && minor < 5;
}

// (Lapilli) Two outputs of the same rows, value by value: how many differ in their bits, how many are NaN, the largest gap
// between two numbers (absolute, and against the value) and the first that differs. A bitwise check that fails says how far
// apart the outputs are and where; a NaN no longer hides behind a largest error (std::max skips it).
struct Diff {
    size_t differ = 0, nan_got = 0, nan_want = 0;
    double max_abs = 0, max_rel = 0;
    long first = -1;
};

inline Diff diff_of(const std::vector<float>& got, const std::vector<float>& want) {
    Diff d;
    for (size_t i = 0; i < got.size() && i < want.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        const bool na = std::isnan(got[i]), nb = std::isnan(want[i]);
        d.nan_got += na, d.nan_want += nb;
        if (a == b) continue;
        if (d.differ++ == 0) d.first = (long) i;
        if (na || nb) continue;
        const double e = std::fabs((double) got[i] - (double) want[i]);
        d.max_abs = std::max(d.max_abs, e);
        d.max_rel = std::max(d.max_rel, e / std::max(1e-30, std::fabs((double) want[i])));
    }
    return d;
}

// rows of qd values, heads of hd: a bitwise expectation, and on a failure what differs
inline Diff expect_bitwise(const std::vector<float>& got, const std::vector<float>& want, const char* what, int qd, int hd) {
    const Diff d = diff_of(got, want);
    expect(d.differ == 0 && got.size() == want.size(), what, d.max_abs);
    if (d.differ)
        std::printf("    %zu of %zu values differ (NaN: %zu here, %zu there), largest gap %.3g (%.3g of the value), first at row %ld, "
                    "head %ld, dim %ld\n",
                    d.differ, want.size(), d.nan_got, d.nan_want, d.max_abs, d.max_rel, d.first / qd, (d.first % qd) / hd, d.first % hd);
    return d;
}


template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, h.size() * sizeof(T) + 16);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

inline std::vector<float> randv(size_t n, std::mt19937& rng, float scale = 1.f) {
    std::normal_distribution<float> d(0.f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

void experts_mxfp8_checks(std::mt19937& rng);   // kernels_parity_experts.cpp
void experts_v70_checks();                       // (Lapilli, V100) kernels_parity_experts.cpp

}  // namespace gemma4_kernels_parity_detail

using namespace gemma4_kernels_parity_detail;
