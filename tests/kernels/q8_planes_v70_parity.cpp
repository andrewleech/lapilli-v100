// (Lapilli) native_q8_planes_mmvq on a V100: native_q8p_v70_kernel against native_q8p_chain_gemv_kernel (and that one's two
// launches past 8 columns), bit for bit, for 1 to 16 columns, one matrix and segments, rows that do not fill a block of threads,
// several widths, the softcap; then the time of each at a verify window's widths.
//   q8_planes_v70_parity [--bench]
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace bk = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA error: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
uint16_t half_bits(float f) {   // of a small positive normal
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const int e = (int) ((u >> 23) & 255) - 127 + 15;
    if (e <= 0) return 0;
    return (uint16_t) ((e << 10) | ((u >> 13) & 0x3ff));
}
template <class T>
T* device(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return (T*) p;
}
int bad = 0;
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int major = 0;
    ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0), "device");
    if (major != 7) {
        std::printf("skipped: the kernel of a V100 (this card is %d.x)\n", major);
        return 77;
    }
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    struct Sh { const char* name; int M, K; };
    std::vector<Sh> shs = {{"proj [5120x2304]", 5120, 2304}, {"out [2304x3072]", 2304, 3072}, {"conv [576x2304]", 576, 2304},
                           {"odd [1001x2304]", 1001, 2304}, {"wide [300x8192]", 300, 8192}, {"narrow [4100x256]", 4100, 256}};
    if (bench) shs.push_back({"lm_head [200064x2304]", 200064, 2304});
    constexpr int kMost = 16;
    for (const Sh& s : shs) {
        // the planes of Q8_0 blocks: int8 codes [M][K], then an fp16 scale per 32 of them [M][K / 32]
        const size_t blocks = (size_t) s.M * (size_t) s.K / 32, bytes = blocks * 34;
        std::vector<uint8_t> pl(bytes);
        for (size_t i = 0; i < blocks * 32; ++i) pl[i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        for (size_t b = 0; b < blocks; ++b) {
            const uint16_t h = half_bits(0.001f + 0.01f * (float) (rng() % 1000) / 1000.0f);
            std::memcpy(&pl[blocks * 32 + 2 * b], &h, 2);
        }
        uint8_t* d_pl = device<uint8_t>(bytes);
        ck(cudaMemcpy(d_pl, pl.data(), bytes, cudaMemcpyHostToDevice), "copy");
        std::vector<float> hx((size_t) kMost * (size_t) s.K);
        for (float& v : hx) v = dist(rng);
        float* d_x = device<float>(hx.size());
        ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy");
        void* d_xq = device<uint8_t>(bk::native_q8_1_bytes(s.K, kMost));
        bk::native_quantize_q8_1(d_x, d_xq, s.K, kMost, st);
        const size_t ny = (size_t) kMost * (size_t) s.M;
        float *y0 = device<float>(ny), *y1 = device<float>(ny);
        std::vector<float> a(ny), b(ny);
        int differ = 0;
        for (int T = 1; T <= kMost; ++T)
            for (const float cap : {0.0f, 30.0f}) {
                ck(cudaMemset(y0, 0x5a, ny * 4), "set");
                ck(cudaMemset(y1, 0x5a, ny * 4), "set");
                bk::native_q8p_v70_set(0);
                bk::native_q8_planes_mmvq(d_pl, d_xq, y0, s.K, s.M, T, st, cap);
                bk::native_q8p_v70_set(1);
                bk::native_q8_planes_mmvq(d_pl, d_xq, y1, s.K, s.M, T, st, cap);
                ck(cudaStreamSynchronize(st), "run");
                ck(cudaMemcpy(a.data(), y0, ny * 4, cudaMemcpyDeviceToHost), "copy");
                ck(cudaMemcpy(b.data(), y1, ny * 4, cudaMemcpyDeviceToHost), "copy");
                if (std::memcmp(a.data(), b.data(), ny * 4) != 0) ++differ;
            }
        // three segments of it with their own rows and inputs
        const int third = s.M / 3;
        if (third > 0)
            for (int T : {1, 2, 5, 8, 16}) {
                bk::Q80Segments g;
                g.n = 3;
                const int out[3] = {third, third / 2 + 1, s.M - 2 * third};
                const int first[3] = {0, third, 2 * third};
                const size_t col = bk::native_q8_1_bytes(s.K, 1);
                size_t at = 0;
                bk::Q80Segments g0 = g, g1 = g;
                for (int i = 0; i < 3; ++i) {
                    const void* x = (const uint8_t*) d_xq + (T <= 5 ? (size_t) i * col : 0);
                    g0.row0[i] = g1.row0[i] = first[i];
                    g0.n_out[i] = g1.n_out[i] = out[i];
                    g0.x[i] = g1.x[i] = x;
                    g0.y[i] = y0 + at;
                    g1.y[i] = y1 + at;
                    at += (size_t) out[i] * (size_t) T;
                }
                ck(cudaMemset(y0, 0x5a, ny * 4), "set");
                ck(cudaMemset(y1, 0x5a, ny * 4), "set");
                bk::native_q8p_v70_set(0);
                bk::native_q8_planes_mmvq_segments(d_pl, s.M, g0, s.K, T, st);
                bk::native_q8p_v70_set(1);
                bk::native_q8_planes_mmvq_segments(d_pl, s.M, g1, s.K, T, st);
                ck(cudaStreamSynchronize(st), "run");
                ck(cudaMemcpy(a.data(), y0, ny * 4, cudaMemcpyDeviceToHost), "copy");
                ck(cudaMemcpy(b.data(), y1, ny * 4, cudaMemcpyDeviceToHost), "copy");
                if (std::memcmp(a.data(), b.data(), ny * 4) != 0) ++differ;
            }
        bad += differ;
        std::printf("%-22s %s\n", s.name, differ ? "DIFFERENT" : "bitwise, 1 to 16 columns, softcap, segments");
        if (bench) {
            for (int mode = 0; mode < 2; ++mode) {
                bk::native_q8p_v70_set(mode);
                std::printf("   %s", mode ? "v70 " : "gemv");
                for (int T : {1, 2, 3, 4, 5, 6, 8, 9, 12, 16}) {
                    for (int i = 0; i < 5; ++i) bk::native_q8_planes_mmvq(d_pl, d_xq, y1, s.K, s.M, T, st);
                    ck(cudaEventRecord(e0, st), "event");
                    for (int i = 0; i < 100; ++i) bk::native_q8_planes_mmvq(d_pl, d_xq, y1, s.K, s.M, T, st);
                    ck(cudaEventRecord(e1, st), "event");
                    ck(cudaEventSynchronize(e1), "event");
                    float ms = 0;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "event");
                    std::printf("  T=%d %.1f", T, 10.0f * ms);
                }
                std::printf(" us\n");
            }
        }
        cudaFree(d_pl);
        cudaFree(d_x);
        cudaFree(d_xq);
        cudaFree(y0);
        cudaFree(y1);
    }
    std::printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
