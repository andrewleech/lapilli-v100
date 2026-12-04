// tests/dense/hgemm_rows_parity.cpp - (Lapilli, V100) the prompt chunks' NVFP4 and Q8_0 products on cuBLAS's FP16 tensor
// cores (src/dense/hgemm.hpp, BASALT_DENSE_HGEMM=1) keep a row's result whatever the other rows of its chunk (the rule "C"):
// the same activation rows, read in a chunk of 4096 rows and again alone or in smaller chunks, at the start, the middle
// and the end of the chunk, give the same bits. At the 27B's shapes (gate/up 17408 x 5120, down 5120 x 17408, a small
// 1024 x 5120, and the 27B's other shapes), with random NVFP4 blocks (any E2M1 code, UE4M3 scales from a safe set), and at
// Qwen3.6-35B-A3B's Q8_0 shapes (n_embd 2048) with random Q8_0 blocks (any int8, FP16 scales from a safe set);
// BASALT_PARITY_SET=a3b runs those alone, =27b the NVFP4 ones. Also times the full chunk of each algorithm it tries.
// Exit 77 without a GPU, 1 on the first difference.
#include "dense/hgemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr int64_t kFull = 4096;

struct Shape {
    int64_t n, k;
    const char* name;
    int type;   // ggml 40 (NVFP4) or 8 (Q8_0)
};

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    // the 27B's prompt products (Qwen3.8-27B: n_embd 5120, n_ff 17408, 24 heads of 256 with their gates, 4 KV heads, a
    // GDN of 16 key heads and 48 value heads of 128)
    // and Qwen3.6-35B-A3B's Q8_0 matrices (n_embd 2048, a GDN of 16 key heads and 32 value heads of 128, 16 heads of 256
    // with their gates, 2 KV heads, a shared expert of 512)
    const Shape all[] = {{17408, 5120, "gate/up 17408x5120", 40}, {5120, 17408, "down 5120x17408", 40},
                         {10240, 5120, "gdn qkv 10240x5120", 40}, {6144, 5120, "gdn z 6144x5120", 40},
                         {5120, 6144, "out / o 5120x6144", 40}, {12288, 5120, "attn q 12288x5120", 40},
                         {1024, 5120, "attn k/v 1024x5120", 40},
                         {8192, 2048, "a3b gdn qkv 8192x2048", 8}, {4096, 2048, "a3b gdn z 4096x2048", 8},
                         {2048, 4096, "a3b out / o 2048x4096", 8}, {8192, 2048, "a3b attn q 8192x2048", 8},
                         {512, 2048, "a3b attn k/v 512x2048", 8}, {512, 2048, "a3b shared g/u 512x2048", 8},
                         {2048, 512, "a3b shared down 2048x512", 8}};
    const char* set = std::getenv("BASALT_PARITY_SET");
    std::vector<Shape> shapes;
    for (const Shape& s : all)
        if (!set || (std::strcmp(set, "a3b") == 0 ? s.type == 8 : std::strcmp(set, "27b") == 0 ? s.type == 40 : true))
            shapes.push_back(s);
    int64_t max_nk = 0, max_k = 0;
    for (const Shape& s : shapes) {
        max_nk = std::max(max_nk, s.n * s.k);
        max_k = std::max(max_k, s.k);
    }
    basalt::dense::Hgemm hg;
    if (!hg.ready((size_t) (kFull * max_k), (size_t) max_nk)) {
        std::fprintf(stderr, "no room for the FP16 images\n");
        return 1;
    }
    std::mt19937 rng(20261124);
    std::normal_distribution<float> nd(0.f, 1.f);
    const uint8_t scales[] = {0x28, 0x30, 0x34, 0x38, 0x3C, 0x40};   // UE4M3 0.125 .. 2
    const uint16_t q8_scales[] = {0x1800, 0x1A66, 0x1C00, 0x1E00, 0x2133, 0x2400};   // FP16 2^-9 .. 2^-6
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    bool default_same = true;
    // the algorithm the engine takes (Hgemm's default, or BASALT_DENSE_HGEMM_ALGO) decides the result; BASALT_PARITY_ALGO=all
    // sweeps every algorithm (99 = cuBLAS's own pick, then 100 to 115), =N only 100 + N (99: cuBLAS's own pick); unset: the
    // engine's and cuBLAS's own pick
    const int engine_algo = hg.algo();
    const char* ao = std::getenv("BASALT_PARITY_ALGO");
    const bool sweep = ao != nullptr && std::strcmp(ao, "all") == 0;
    const int algo_only = ao && !sweep ? (std::atoi(ao) == 99 ? 99 : 100 + std::atoi(ao)) : -1;
    for (const Shape& sh : shapes) {
        const bool q8 = sh.type == 8;
        const int64_t qk = q8 ? 32 : 64, bb = q8 ? 34 : 36, blocks = sh.n * (sh.k / qk);
        std::vector<uint8_t> hw((size_t) (blocks * bb));
        for (int64_t b = 0; b < blocks; ++b) {
            uint8_t* blk = hw.data() + (size_t) (b * bb);
            if (q8) {   // an FP16 scale, then 32 int8 (-127 .. 127)
                const uint16_t d = q8_scales[rng() % 6];
                std::memcpy(blk, &d, 2);
                for (int j = 2; j < 34; ++j) blk[j] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
            } else {
                for (int j = 0; j < 4; ++j) blk[j] = scales[rng() % 6];
                for (int j = 4; j < 36; ++j) blk[j] = (uint8_t) (rng() & 0xFF);
            }
        }
        std::vector<float> hx((size_t) (kFull * sh.k));
        for (float& v : hx) v = nd(rng);
        void* dw = nullptr;
        float *dx = nullptr, *dy = nullptr, *dys = nullptr;
        // MMQ reads a matrix past its end (zeroed bytes there: read_past_bytes)
        const size_t past = basalt::prefill::mmq::read_past_bytes(sh.type, sh.k);
        ck(cudaMalloc(&dw, hw.size() + past), "cudaMalloc w");
        ck(cudaMemset(dw, 0, hw.size() + past), "memset w");
        ck(cudaMalloc((void**) &dx, hx.size() * 4), "cudaMalloc x");
        ck(cudaMalloc((void**) &dy, (size_t) (kFull * sh.n) * 4), "cudaMalloc y");
        ck(cudaMalloc((void**) &dys, (size_t) (kFull * sh.n) * 4), "cudaMalloc ys");
        ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "copy w");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "copy x");
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        std::vector<float> full((size_t) (kFull * sh.n)), part((size_t) (kFull * sh.n));
        const int64_t cases[][2] = {{1, 0}, {7, 0}, {64, 0}, {300, 0}, {1000, 0}, {17, 2000}, {300, 3796}, {1, 4095}, {2048, 2048}};
        // cuBLAS's own pick (99) and each fixed tensor-op algorithm (100 + N): the engine's default is the first
        for (int algo = 99; algo <= 115; ++algo) {
            if (algo_only >= 0 ? algo != algo_only : !sweep && algo != 99 && algo != engine_algo) continue;
            hg.set_algo(algo);
            hg.act(dx, kFull, sh.k, st);
            if (!hg.try_product(dw, sh.n, sh.k, dy, sh.n, kFull, st, sh.type)) {
                cudaGetLastError();
                std::printf("%-26s algo %3d: not supported\n", sh.name, algo);
                continue;
            }
            ck(cudaEventRecord(e0, st), "record");
            hg.act(dx, kFull, sh.k, st);
            hg.try_product(dw, sh.n, sh.k, dy, sh.n, kFull, st, sh.type);
            ck(cudaEventRecord(e1, st), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            ck(cudaMemcpy(full.data(), dy, full.size() * 4, cudaMemcpyDeviceToHost), "copy y");
            int same = 0, total = 0;
            std::string first_diff;
            for (const auto& c : cases) {
                const int64_t M = c[0], at = c[1];
                hg.act(dx + (size_t) (at * sh.k), M, sh.k, st);
                if (!hg.try_product(dw, sh.n, sh.k, dys, sh.n, M, st, sh.type)) {
                    cudaGetLastError();
                    ++total;
                    if (first_diff.empty()) first_diff = "a chunk of " + std::to_string(M) + " rows failed";
                    continue;
                }
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(part.data(), dys, (size_t) (M * sh.n) * 4, cudaMemcpyDeviceToHost), "copy ys");
                const float* ref = full.data() + (size_t) (at * sh.n);
                int64_t bad = -1;
                for (int64_t i = 0; i < M * sh.n; ++i)
                    if (std::memcmp(&ref[i], &part[(size_t) i], 4) != 0) {
                        bad = i;
                        break;
                    }
                ++total;
                if (bad < 0) {
                    ++same;
                } else if (first_diff.empty()) {
                    char buf[200];
                    std::snprintf(buf, sizeof buf, "rows %lld..%lld alone: row %lld col %lld %.9g vs %.9g", (long long) at,
                                  (long long) (at + M - 1), (long long) (at + bad / sh.n), (long long) (bad % sh.n), ref[bad],
                                  part[(size_t) bad]);
                    first_diff = buf;
                }
            }
            if (algo == engine_algo) default_same = default_same && same == total;
            std::printf("%-26s algo %3d: %7.2f ms, %5.1f TFLOPS ; %d/%d chunks the same bits%s%s\n", sh.name, algo, ms,
                        2.0 * (double) kFull * (double) sh.n * (double) sh.k / (ms * 1e-3) / 1e12, same, total,
                        first_diff.empty() ? "" : " ; first: ", first_diff.c_str());
            std::fflush(stdout);
        }
        // the matrix cut into slices of weight rows, and its scale as the product's own: the bits of the whole product, and of
        // one scaled after.  BASALT_PARITY_SLICES=1 times the slice sizes; unset, the engine's alone is checked
        {
            hg.set_algo(engine_algo);
            hg.act(dx, kFull, sh.k, st);
            hg.set_slice_rows(0);
            hg.product(dw, sh.n, sh.k, dy, sh.n, kFull, st, sh.type);
            ck(cudaStreamSynchronize(st), "sync");
            ck(cudaMemcpy(full.data(), dy, full.size() * 4, cudaMemcpyDeviceToHost), "copy y");
            std::vector<int64_t> slices{-1};
            if (const char* e = std::getenv("BASALT_PARITY_SLICES"); e != nullptr && e[0] == '1')
                slices = {0, 1280, 1920, 2560, 3200, 3840, 4480, 5120, 5760, 6400};   // whole rounds of a V100's 80 SMs at 4096 rows
            for (const int64_t sl : slices) {
                hg.set_slice_rows(sl);
                ck(cudaEventRecord(e0, st), "record");
                for (int rep = 0; rep < 3; ++rep) hg.product(dw, sh.n, sh.k, dys, sh.n, kFull, st, sh.type);
                ck(cudaEventRecord(e1, st), "record");
                ck(cudaEventSynchronize(e1), "sync");
                float ms = 0;
                ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                ms /= 3.0f;
                ck(cudaMemcpy(part.data(), dys, part.size() * 4, cudaMemcpyDeviceToHost), "copy ys");
                const bool same = std::memcmp(full.data(), part.data(), full.size() * 4) == 0;
                default_same = default_same && same;
                std::printf("%-26s slices of at most %5lld rows: %7.2f ms, %5.1f TFLOPS ; %s\n", sh.name, (long long) sl, ms,
                            2.0 * (double) kFull * (double) sh.n * (double) sh.k / (ms * 1e-3) / 1e12, same ? "the same bits" : "OTHER BITS");
            }
            // BASALT_PARITY_SWEEP=1: the engine's slices beside fixed ones, and MMQ, at shorter chunks (the activations with them)
            if (const char* e = std::getenv("BASALT_PARITY_SWEEP"); e != nullptr && e[0] == '1') {
                namespace mmq = basalt::prefill::mmq;
                void* xq = nullptr;
                int32_t *bounds = nullptr, *iota = nullptr;
                ck(cudaMalloc(&xq, mmq::q8_bytes(kFull, sh.k)), "cudaMalloc xq");
                ck(cudaMalloc((void**) &bounds, 2 * sizeof(int32_t)), "cudaMalloc bounds");
                ck(cudaMalloc((void**) &iota, (size_t) kFull * sizeof(int32_t)), "cudaMalloc iota");
                std::vector<int32_t> hi((size_t) kFull);
                for (int64_t i = 0; i < kFull; ++i) hi[(size_t) i] = (int32_t) i;
                ck(cudaMemcpy(iota, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice), "copy iota");
                mmq::Context ctx;
                mmq::load(sh.type, sh.n);
                for (const int64_t M : {32, 48, 64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 640, 768, 1024, 1500, 2048, 3000, 4096}) {
                    const int32_t hb[2] = {0, (int32_t) M};
                    ck(cudaMemcpy(bounds, hb, sizeof hb, cudaMemcpyHostToDevice), "copy bounds");
                    mmq::Product p;
                    p.w = dw;
                    p.type = sh.type;
                    p.w_rows = sh.n;
                    p.w_cols = sh.k;
                    p.expert_bytes = mmq::matrix_bytes(sh.type, sh.n, sh.k);
                    p.n = 1;
                    p.xq = xq;
                    p.bounds = bounds;
                    p.ids = iota;
                    p.total_rows = M;
                    p.max_rows = M;
                    p.dst = dys;
                    p.ld_dst = sh.n;
                    const auto ms_of = [&](auto&& f) {
                        f();
                        ck(cudaEventRecord(e0, st), "record");
                        for (int rep = 0; rep < 5; ++rep) f();
                        ck(cudaEventRecord(e1, st), "record");
                        ck(cudaEventSynchronize(e1), "sync");
                        float ms = 0;
                        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                        return ms / 5.0f;
                    };
                    std::printf("%-26s %4lld rows, ms for slices of (the engine's %lld):", sh.name, (long long) M, (long long) hg.slices(sh.n, M).rows);
                    for (const int64_t sl : {-1, 0, 2560, 5120}) {
                        hg.set_slice_rows(sl);
                        std::printf("  %lld: %.2f", (long long) sl, ms_of([&] { hg.act(dx, M, sh.k, st); hg.product(dw, sh.n, sh.k, dys, sh.n, M, st, sh.type); }));
                    }
                    std::printf("  MMQ: %.2f  (the engine's route: %s)\n",
                                ms_of([&] { mmq::quantize(dx, nullptr, xq, sh.type, sh.k, sh.k, M, st); ctx.run(p, st); }),
                                hg.faster(sh.type, &sh.n, 1, sh.k, M) ? "FP16" : "MMQ");
                }
                cudaFree(xq);
                cudaFree(bounds);
                cudaFree(iota);
            }
            hg.set_slice_rows(-1);
            hg.act(dx, kFull, sh.k, st);
            float *ds = nullptr;
            ck(cudaMalloc((void**) &ds, 4), "cudaMalloc s");
            for (const float sc : {0.0123456f, 3.7f}) {
                ck(cudaMemcpy(ds, &sc, 4, cudaMemcpyHostToDevice), "copy s");
                hg.forget_scales();
                hg.product(dw, sh.n, sh.k, dys, sh.n, kFull, st, sh.type, ds);
                ck(cudaStreamSynchronize(st), "sync");
                ck(cudaMemcpy(part.data(), dys, part.size() * 4, cudaMemcpyDeviceToHost), "copy ys");
                int64_t other = 0;
                for (size_t i = 0; i < full.size(); ++i) {
                    const float v = full[i] * sc;
                    other += std::memcmp(&v, &part[i], 4) != 0;
                }
                default_same = default_same && other == 0;
                std::printf("%-26s times %g as the product's own scale: %s (%lld of %zu values otherwise)\n", sh.name, sc,
                            other == 0 ? "the same bits" : "OTHER BITS", (long long) other, full.size());
            }
            cudaFree(ds);
        }
        // BASALT_PARITY_MMQ=1: the same question of MMQ, the route the prompt takes without BASALT_DENSE_HGEMM (q8_1 rows, its
        // stream-k work split sized by the chunk): told, not judged
        if (const char* mq = std::getenv("BASALT_PARITY_MMQ"); mq != nullptr && mq[0] == '1') {
            namespace mmq = basalt::prefill::mmq;
            void* xq = nullptr;
            int32_t *bounds = nullptr, *iota = nullptr;
            ck(cudaMalloc(&xq, mmq::q8_bytes(kFull, sh.k)), "cudaMalloc xq");
            ck(cudaMalloc((void**) &bounds, 2 * sizeof(int32_t)), "cudaMalloc bounds");
            ck(cudaMalloc((void**) &iota, (size_t) kFull * sizeof(int32_t)), "cudaMalloc iota");
            std::vector<int32_t> hi((size_t) kFull);
            for (int64_t i = 0; i < kFull; ++i) hi[(size_t) i] = (int32_t) i;
            ck(cudaMemcpy(iota, hi.data(), hi.size() * 4, cudaMemcpyHostToDevice), "copy iota");
            mmq::Context ctx;
            mmq::load(sh.type, sh.n);
            const auto run = [&](int64_t at, int64_t M, float* out) {
                const int32_t hb[2] = {0, (int32_t) M};
                ck(cudaMemcpy(bounds, hb, sizeof hb, cudaMemcpyHostToDevice), "copy bounds");
                mmq::quantize(dx + (size_t) (at * sh.k), nullptr, xq, sh.type, sh.k, sh.k, M, st);
                mmq::Product p;
                p.w = dw;
                p.type = sh.type;
                p.w_rows = sh.n;
                p.w_cols = sh.k;
                p.expert_bytes = mmq::matrix_bytes(sh.type, sh.n, sh.k);
                p.n = 1;
                p.xq = xq;
                p.bounds = bounds;
                p.ids = iota;
                p.total_rows = M;
                p.max_rows = M;
                p.dst = out;
                p.ld_dst = sh.n;
                ctx.run(p, st);
                ck(cudaStreamSynchronize(st), "sync mmq");
            };
            run(0, kFull, dy);
            ck(cudaEventRecord(e0, st), "record");
            run(0, kFull, dy);
            ck(cudaEventRecord(e1, st), "record");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            ck(cudaMemcpy(full.data(), dy, full.size() * 4, cudaMemcpyDeviceToHost), "copy y");
            int same = 0, total = 0;
            std::string first_diff;
            for (const auto& c : cases) {
                const int64_t M = c[0], at = c[1];
                run(at, M, dys);
                ck(cudaMemcpy(part.data(), dys, (size_t) (M * sh.n) * 4, cudaMemcpyDeviceToHost), "copy ys");
                const float* ref = full.data() + (size_t) (at * sh.n);
                int64_t bad = -1;
                for (int64_t i = 0; i < M * sh.n; ++i)
                    if (std::memcmp(&ref[i], &part[(size_t) i], 4) != 0) {
                        bad = i;
                        break;
                    }
                ++total;
                if (bad < 0) {
                    ++same;
                } else if (first_diff.empty()) {
                    char buf[200];
                    std::snprintf(buf, sizeof buf, "rows %lld..%lld alone: row %lld col %lld %.9g vs %.9g", (long long) at,
                                  (long long) (at + M - 1), (long long) (at + bad / sh.n), (long long) (bad % sh.n), ref[bad],
                                  part[(size_t) bad]);
                    first_diff = buf;
                }
            }
            std::printf("%-26s MMQ     : %7.2f ms, %5.1f TFLOPS ; %d/%d chunks the same bits%s%s\n", sh.name, ms,
                        2.0 * (double) kFull * (double) sh.n * (double) sh.k / (ms * 1e-3) / 1e12, same, total,
                        first_diff.empty() ? "" : " ; first: ", first_diff.c_str());
            std::fflush(stdout);
            cudaFree(xq);
            cudaFree(bounds);
            cudaFree(iota);
        }
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dys);
    }
    cudaStreamDestroy(st);
    std::printf(default_same ? "RESULT: a row's bits do not depend on its chunk (the engine's algorithm %d)\n"
                             : "RESULT: DIFFERENT bits across chunk sizes with the engine's algorithm %d\n", engine_algo);
    return default_same ? 0 : 1;
}
