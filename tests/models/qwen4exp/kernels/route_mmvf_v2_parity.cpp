// route_mmvf_v2_parity - the router's fast kernels (route_v2, route_plan_v2 and the exact-pairs bf16 products) against
// Basalt's (BASALT_ROUTE_V1=1, BASALT_MMVF_V1=1), bit for bit, on router-shaped inputs: the Flash-Next's (2560 -> 512
// experts, 10 picks) and the A3B's (2048 -> 256, 8 picks), with the two other shapes the router is built for (512 top 8,
// 256 top 10), normalised or not; 1 to 8 tokens (the plan: 1 to 16, every expert resident in a random slot, one window in
// five with one missing), random values, ties (repeated logits) and tiny gaps; also the shared expert's gate (-> 1).
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/platform/process.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
uint16_t bf16(float f) { uint32_t i; std::memcpy(&i, &f, 4); return (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16); }
void mode(const char* name, const char* v) { basalt::platform::set_env(name, v); }
template <class T> std::vector<T> get(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "get");
    return h;
}
}  // namespace

int main() {
    int bad = 0, cases = 0;
    std::mt19937 rng(17);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    const int gemv[2][2] = {{2560, 512}, {2048, 256}};   // the router's input width and experts
    for (const auto& gs : gemv)
    for (int n_out : {gs[1], 1}) {
        const int N = gs[0];
        std::vector<uint16_t> w((size_t) n_out * N);
        for (auto& v : w) v = bf16(nd(rng) * 0.05f);
        uint16_t* dw;
        ck(cudaMalloc(&dw, w.size() * 2), "w");
        ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
        for (int T = 1; T <= 8; ++T) {
            std::vector<float> x((size_t) T * N);
            for (auto& v : x) v = nd(rng);
            float *dx, *y1, *y2;
            ck(cudaMalloc(&dx, x.size() * 4), "x");
            ck(cudaMalloc(&y1, (size_t) T * n_out * 4), "y1");
            ck(cudaMalloc(&y2, (size_t) T * n_out * 4), "y2");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            mode("BASALT_MMVF_V1", "1");
            if (T == 1) K::bf16_gemv_fp32_mmvf(dx, dw, y1, N, n_out, st);
            else K::bf16_gemv_fp32_mmvf_multi(dx, N, dw, y1, n_out, N, n_out, T, st);
            mode("BASALT_MMVF_V1", "0");
            if (T == 1) K::bf16_gemv_fp32_mmvf(dx, dw, y2, N, n_out, st);
            else K::bf16_gemv_fp32_mmvf_multi(dx, N, dw, y2, n_out, N, n_out, T, st);
            ck(cudaStreamSynchronize(st), "mmvf");
            const auto a = get(y1, (size_t) T * n_out), b = get(y2, (size_t) T * n_out);
            ++cases;
            if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0) { std::printf("FAIL mmvf %d -> %d T %d\n", N, n_out, T); ++bad; }
            cudaFree(dx); cudaFree(y1); cudaFree(y2);
        }
        cudaFree(dw);
    }
    // route: random logits, ties (repeated values), tiny gaps; every shape the router is built for, normalised or not
    const auto logits = [&](int set, size_t n) {
        std::vector<float> l(n);
        for (size_t i = 0; i < l.size(); ++i) {
            const float v = nd(rng) * 2.0f;
            l[i] = set == 0 ? v : set == 1 ? (float) ((int) (v * 2.0f)) * 0.5f : 1.0f + (float) (i % 7) * 1e-7f;
        }
        return l;
    };
    const int shapes[4][2] = {{512, 10}, {256, 8}, {512, 8}, {256, 10}};
    for (const auto& sh : shapes)
        for (int norm = 1; norm >= 0; --norm)
            for (int set = 0; set < 3; ++set)
                for (int T = 1; T <= 8; ++T) {
                    const int E = sh[0], KK = sh[1];
                    const std::vector<float> l = logits(set, (size_t) T * E);
                    float *dl, *w1, *w2;
                    int32_t *i1, *i2;
                    ck(cudaMalloc(&dl, l.size() * 4), "l");
                    ck(cudaMalloc(&w1, (size_t) T * KK * 4), "w1"); ck(cudaMalloc(&w2, (size_t) T * KK * 4), "w2");
                    ck(cudaMalloc(&i1, (size_t) T * KK * 4), "i1"); ck(cudaMalloc(&i2, (size_t) T * KK * 4), "i2");
                    ck(cudaMemcpy(dl, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "up l");
                    for (int v1 = 1; v1 >= 0; --v1) {
                        mode("BASALT_ROUTE_V1", v1 ? "1" : "0");
                        int32_t* ids = v1 ? i1 : i2;
                        float* wts = v1 ? w1 : w2;
                        if (T == 1 && norm) K::native_router(dl, ids, wts, E, KK, st);   // the single call normalises
                        else K::native_router_multi(dl, ids, wts, T, E, KK, st, norm != 0);
                    }
                    ck(cudaStreamSynchronize(st), "route");
                    const auto a = get(i1, (size_t) T * KK), b = get(i2, (size_t) T * KK);
                    const auto c = get(w1, (size_t) T * KK), d = get(w2, (size_t) T * KK);
                    ++cases;
                    if (std::memcmp(a.data(), b.data(), a.size() * 4) != 0 || std::memcmp(c.data(), d.data(), c.size() * 4) != 0) {
                        std::printf("FAIL route %d top %d norm %d set %d T %d\n", E, KK, norm, set, T);
                        ++bad;
                    }
                    cudaFree(dl); cudaFree(w1); cudaFree(w2); cudaFree(i1); cudaFree(i2);
                }
    // route + plan (native_router_plan): the ids, the weights, the plan and its error word
    {
        constexpr int MAXT = 16, MAXE = 512, MAXK = 10;
        const long long capx = (long long) MAXT * MAXK;
        const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;   // route_plan_parity's
        const uint8_t* base = (const uint8_t*) (uintptr_t) 0x10000000ull;
        float *dl, *dw[2];
        int32_t *di[2], *dp[2], *dres;
        uint32_t* de[2];
        ck(cudaMalloc(&dl, (size_t) MAXT * MAXE * 4), "pl");
        ck(cudaMalloc(&dres, (size_t) MAXE * 4), "pres");
        for (int v = 0; v < 2; ++v) {
            ck(cudaMalloc(&dw[v], (size_t) MAXT * MAXK * 4), "pw"); ck(cudaMalloc(&di[v], (size_t) MAXT * MAXK * 4), "pi");
            ck(cudaMalloc(&dp[v], plan_words * 4), "pp"); ck(cudaMalloc(&de[v], 4), "pe");
        }
        for (const auto& sh : shapes)
            for (int norm = 1; norm >= 0; --norm)
                for (int set = 0; set < 3; ++set)
                    for (int T = 1; T <= MAXT; ++T) {
                        const int E = sh[0], KK = sh[1];
                        const std::vector<float> l = logits(set, (size_t) T * E);
                        std::vector<int32_t> res(E);
                        std::iota(res.begin(), res.end(), 0);
                        std::shuffle(res.begin(), res.end(), rng);
                        if (T % 5 == 0) res[rng() % E] = -1;
                        ck(cudaMemcpy(dl, l.data(), l.size() * 4, cudaMemcpyHostToDevice), "up pl");
                        ck(cudaMemcpy(dres, res.data(), (size_t) E * 4, cudaMemcpyHostToDevice), "up res");
                        for (int v = 0; v < 2; ++v) {   // v 0: Basalt's route_plan, 1: route_plan_v2
                            ck(cudaMemset(dp[v], 0x5a, plan_words * 4), "set plan");
                            ck(cudaMemset(de[v], 0, 4), "set err");
                            mode("BASALT_ROUTE_V1", v == 0 ? "1" : "0");
                            K::ResidentPlanArgs pa;
                            pa.res = dres; pa.n_expert = E; pa.cache_base = base; pa.blob = 4096; pa.plan = dp[v]; pa.capx = capx;
                            pa.plan_err = de[v];
                            K::native_router_plan(dl, di[v], dw[v], T, E, KK, norm != 0, pa, st);
                        }
                        ck(cudaStreamSynchronize(st), "plan");
                        const size_t n = (size_t) T * KK;
                        ++cases;
                        if (get(di[0], n) != get(di[1], n) || get(dp[0], plan_words) != get(dp[1], plan_words) ||
                            get(de[0], 1) != get(de[1], 1) ||
                            std::memcmp(get(dw[0], n).data(), get(dw[1], n).data(), n * 4) != 0) {
                            std::printf("FAIL plan %d top %d norm %d set %d T %d\n", E, KK, norm, set, T);
                            ++bad;
                        }
                    }
        cudaFree(dl); cudaFree(dres);
        for (int v = 0; v < 2; ++v) { cudaFree(dw[v]); cudaFree(di[v]); cudaFree(dp[v]); cudaFree(de[v]); }
    }
    std::printf("route_mmvf_v2_parity: %d cases, %d different: %s\n", cases, bad, bad ? "FAILED" : "ok");
    return bad ? 1 : 0;
}
