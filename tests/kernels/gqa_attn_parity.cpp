// tests/kernels/gqa_attn_parity.cpp - gqa_decode_attn and gqa_prompt_attn (basalt/kernels/gqa_attn.hpp) and
// attn_qk_prepare (dense_ops.hpp) against a CPU reference in double precision, at the Qwen3.5-27B attention geometry
// (24 query heads, 4 KV heads, 256 wide, 64 rotated dims, interleaved M-RoPE sections 11/11/10), unscaled and under YaRN.
//
// Checks: each kernel's max absolute and relative error to the reference (the int8 prompt kernel's narrow, split and
// 8-warp launches; writes to and reads from int8 and NVFP4 caches); a decode row's output is bitwise the same
// whatever the window width or the row's place in it; the prompt kernel's rows agree with decode's within fp16 rounding.
// Exit 77 without a GPU.  Prints one line per check and a microbench line for the decode and prompt kernels.
#include "gqa_attn_parity.hpp"
#include <cstring>
#include <random>

using namespace gqa_attn_parity_test;

// A drafter prompt chunk can exceed its ring. Compare each surviving K and V with the
// same row written to a linear cache. A nonzero start checks both the cell and the rotation.
static bool prompt_ring() {
    constexpr int rows = 4096, heads = 8, hd = 128, width = heads * hd, start = 24576;
    std::vector<float> x(rows * width), norm(hd, 1.f);
    std::vector<int32_t> pos(rows * 3);
    std::mt19937 gen(812);
    std::normal_distribution<float> dist;
    for (float& v : x) v = dist(gen);
    for (int i = 0; i < rows * 3; ++i) pos[i] = start + i / 3;
    float *k = dev<float>(x.size()), *v = dev<float>(x.size()), *kn = dev<float>(hd);
    int32_t* p = dev<int32_t>(pos.size());
    ck(cudaMemcpy(k, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "ring keys");
    for (float& f : x) f = dist(gen);
    ck(cudaMemcpy(v, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "ring values");
    ck(cudaMemcpy(kn, norm.data(), hd * sizeof(float), cudaMemcpyHostToDevice), "ring norm");
    ck(cudaMemcpy(p, pos.data(), pos.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "ring positions");
    basalt::kernels::RopeSpec rope;
    rope.rot = hd;
    rope.theta = 10000000.f;
    uint16_t *kc = dev<uint16_t>(x.size()), *vc = dev<uint16_t>(x.size());
    const auto read = [&](int cap, std::vector<uint16_t>& keys, std::vector<uint16_t>& values) {
        basalt::kernels::attn_qk_prepare(nullptr, k, v, nullptr, kn, 1e-6f, rope, p, rows, 0, heads, nullptr, kc, vc,
                                         cap ? start : 0, nullptr, hd, false, cap);
        ck(cudaMemcpy(keys.data(), kc, keys.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read ring keys");
        ck(cudaMemcpy(values.data(), vc, values.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "read ring values");
    };
    std::vector<uint16_t> keys(x.size()), values(x.size());
    read(0, keys, values);
    bool ok = true;
    for (const int cap : {4096, 2304, 17}) {
        std::vector<uint16_t> dk(cap * width), dv(cap * width);
        read(cap, dk, dv);
        int errors = 0;
        for (int t = rows - cap; t < rows; ++t) {
            const int cell = (start + t) % cap;
            for (int i = 0; i < width; ++i)
                errors += dk[cell * width + i] != keys[t * width + i] || dv[cell * width + i] != values[t * width + i];
        }
        std::printf("drafter prompt ring: %d rows, %d cells, %d different K/V pairs\n", rows, cap, errors);
        ok &= errors == 0;
    }
    cudaFree(k); cudaFree(v); cudaFree(kn); cudaFree(p); cudaFree(kc); cudaFree(vc);
    return ok;
}

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("no GPU\n");
        return 77;
    }
    if (argc > 3 && std::strcmp(argv[1], "--decode-only") == 0) {   // one decode case alone, for a profiler, or a grid of them:
        // the int8 cache (the 27B's) in a 65536-cell (the grid: 196608-cell) capacity, T rows ending at CELLS, 200 calls as a
        // captured window makes them (the first cell from the device) [of decode variant V]; CELLS 0: the grid
        const int64_t one = std::atoll(argv[2]), cap = one > 0 ? 65536 : 196608;
        const int one_T = std::atoi(argv[3]);
        if (one > 0 && (one < one_T || one > cap || one_T < 1 || one_T > 16)) {
            std::printf("--decode-only CELLS T: 1 <= T <= 16, T <= CELLS <= %lld\n", (long long) cap);
            return 2;
        }
        basalt::kernels::KvInt8 d8;
        cudaMalloc(&d8.k, (size_t) cap * NKV * HD);
        cudaMalloc(&d8.v, (size_t) cap * NKV * HD);
        cudaMalloc(&d8.ks, (size_t) cap * NKV * HD / 64 * 2);
        cudaMalloc(&d8.vs, (size_t) cap * NKV * HD / 64 * 2);
        cudaMemset(d8.k, 0x11, (size_t) cap * NKV * HD);
        cudaMemset(d8.v, 0x11, (size_t) cap * NKV * HD);
        cudaMemset(d8.ks, 0x20, (size_t) cap * NKV * HD / 64 * 2);
        cudaMemset(d8.vs, 0x20, (size_t) cap * NKV * HD / 64 * 2);
        float *dq = nullptr, *dout = nullptr, *dscr = nullptr;
        int32_t* at = nullptr;
        cudaMalloc(&dq, (size_t) 16 * NH * HD * 4);
        cudaMalloc(&dout, (size_t) 16 * NH * HD * 4);
        cudaMalloc(&dscr, basalt::kernels::gqa_decode_scratch_floats(cap, 16, NH) * 4);
        cudaMalloc(&at, 8);
        cudaMemset(dq, 0x3C, (size_t) 16 * NH * HD * 4);
        if (argc > 4) basalt::kernels::gqa_set_decode_variant(std::atoi(argv[4]));   // the variant (default: as the variable says)
        cudaError_t e = cudaSuccess;
        const auto run = [&](int64_t cells, int T) {
            const int32_t first[2] = {(int32_t) (cells - T), 0};
            cudaMemcpy(at, first, sizeof first, cudaMemcpyHostToDevice);
            for (int i = 0; i < 5; ++i)
                basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, cells - T, T, dscr, cap, dout, nullptr, at, d8);
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 100; ++i)
                basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, cells - T, T, dscr, cap, dout, nullptr, at, d8);
            const cudaError_t now = cudaDeviceSynchronize();
            if (now != cudaSuccess) e = now;
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
        };
        if (one > 0) {
            std::printf("decode-only: %lld cells in %lld, %d rows: %.1f us a call (attention and merge): %s\n", (long long) one,
                        (long long) cap, one_T, run(one, one_T), cudaGetErrorString(e));
        } else {
            std::printf("decode, int8 cache of %lld cells, us a call (attention and merge):\n", (long long) cap);
            for (const int64_t cells : {300, 800, 1600, 4000, 16000, 43000, 172000}) {
                std::printf("%7lld cells:", (long long) cells);
                for (const int T : {1, 2, 4, 5, 8, 12, 16}) std::printf("  T=%d %.1f", T, run(cells, T));
                std::printf("\n");
            }
        }
        basalt::kernels::gqa_set_decode_variant(0);
        return e == cudaSuccess ? 0 : 1;
    }
    {   // the one-pass decode rescales rows by Volta's WMMA accumulator layout: is it this card's?
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
        if (major == 7) {
            const bool ok = basalt::kernels::gqa_wmma_layout_ok();
            std::printf("wmma accumulator layout as decode_wmma3_kernel reads it: %s\n", ok ? "yes" : "NO");
            if (!ok) return 1;
        }
    }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    int fails = 0;
    if (!prompt_ring()) ++fails;

    // ---- attn_qk_prepare: q/k norm, partial rope with M-RoPE axes, cache write; unscaled, then under YaRN x2 past the
    // trained 262,144 against transformers' YaRN (_compute_yarn_parameters: the frequency blend by pair index, cos and sin
    // times 0.1 ln(factor) + 1), the angle rounded as the kernel takes it (fp32 position times fp32 frequency)
    for (const bool yarn : {false, true}) {
        const int T = 3;
        std::vector<float> qf((size_t) T * NH * 2 * HD), k((size_t) T * NKV * HD), v(k.size()), qn(HD), kn(HD);
        for (auto& x : qf) x = nd(rng);
        for (auto& x : k) x = nd(rng);
        for (auto& x : v) x = nd(rng);
        for (auto& x : qn) x = 1.0f + 0.1f * nd(rng);
        for (auto& x : kn) x = 1.0f + 0.1f * nd(rng);
        std::vector<int32_t> pos = {5, 5, 5, 6, 9, 11, 7, 7, 7};   // a text row, an image row (t, h, w), a text row
        if (yarn) pos = {300001, 300001, 300001, 400000, 400003, 400005, 524287, 524287, 524287};
        basalt::kernels::RopeSpec rope;
        rope.rot = ROT;
        rope.theta = 1e7f;
        for (int i = 0; i < ROT / 2; ++i) rope.axis[i] = (int8_t) (i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0);
        const double factor = 2.0, orig = 262144.0, base = 1e7;
        std::vector<double> inv_freq(ROT / 2);
        double mscale = 1.0;
        for (int i = 0; i < ROT / 2; ++i) inv_freq[(size_t) i] = std::pow(base, -2.0 * i / ROT);
        if (yarn) {
            rope.scaling.type = basalt::kernels::RopeScalingType::YaRN;
            rope.scaling.factor = factor;
            rope.scaling.orig_ctx = orig;
            rope.scaling.freq_base = base;
            rope.scaling.ext_factor = 1.0;
            // transformers: find_correction_range(beta_fast 32, beta_slow 1, dim, base, orig) with truncation, a linear
            // ramp over dim / 2 pairs, inv = interp (1 - extrap_factor) + extrap extrap_factor, extrap_factor = 1 - ramp
            const auto corr = [&](double rot) { return ROT * std::log(orig / (rot * 2 * kPi)) / (2 * std::log(base)); };
            const double lo = std::max(0.0, std::floor(corr(32))), hi0 = std::min((double) ROT - 1, std::ceil(corr(1)));
            const double hi = lo == hi0 ? hi0 + 0.001 : hi0;
            for (int i = 0; i < ROT / 2; ++i) {
                const double ramp = std::min(1.0, std::max(0.0, (i - lo) / (hi - lo)));
                const double ex = 1.0 - ramp, extrap = inv_freq[(size_t) i];
                inv_freq[(size_t) i] = extrap / factor * (1.0 - ex) + extrap * ex;
            }
            mscale = 0.1 * std::log(factor) + 1.0;
        }
        float *d_qf = dev<float>(qf.size()), *d_k = dev<float>(k.size()), *d_v = dev<float>(v.size()), *d_qn = dev<float>(HD),
              *d_kn = dev<float>(HD), *d_qo = dev<float>((size_t) T * NH * HD);
        int32_t* d_pos = dev<int32_t>(pos.size());
        const int64_t cell0 = 10;
        uint16_t *d_kc = dev<uint16_t>((size_t) (cell0 + T) * NKV * HD), *d_vc = dev<uint16_t>((size_t) (cell0 + T) * NKV * HD);
        ck(cudaMemcpy(d_qf, qf.data(), qf.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_v, v.data(), v.size() * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_qn, qn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_kn, kn.data(), HD * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "copy");
        basalt::kernels::attn_qk_prepare(d_qf, d_k, d_v, d_qn, d_kn, 1e-6f, rope, d_pos, T, NH, NKV, d_qo, d_kc, d_vc, cell0, nullptr);
        std::vector<float> qo((size_t) T * NH * HD);
        std::vector<uint16_t> kc((size_t) (cell0 + T) * NKV * HD);
        ck(cudaMemcpy(qo.data(), d_qo, qo.size() * 4, cudaMemcpyDeviceToHost), "copy");
        ck(cudaMemcpy(kc.data(), d_kc, kc.size() * 2, cudaMemcpyDeviceToHost), "copy");
        Err eq, ek;
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < NH + NKV; ++j) {
                const bool isq = j < NH;
                const float* x = isq ? &qf[((size_t) t * NH + j) * 2 * HD] : &k[((size_t) t * NKV + (j - NH)) * HD];
                const float* w = isq ? qn.data() : kn.data();
                double ss = 0;
                for (int i = 0; i < HD; ++i) ss += (double) x[i] * x[i];
                const double inv = 1.0 / std::sqrt(ss / HD + 1e-6);
                std::vector<double> y(HD);
                for (int i = 0; i < HD; ++i) y[(size_t) i] = x[i] * inv * w[i];
                std::vector<double> r = y;
                for (int i = 0; i < ROT / 2; ++i) {
                    const int32_t p = pos[(size_t) t * 3 + rope.axis[i]];
                    const double f = yarn ? (double) ((float) p * (float) inv_freq[(size_t) i]) : inv_freq[(size_t) i] * p;
                    const double c = std::cos(f) * mscale, sn = std::sin(f) * mscale;
                    r[(size_t) i] = y[(size_t) i] * c - y[(size_t) i + ROT / 2] * sn;
                    r[(size_t) i + ROT / 2] = y[(size_t) i + ROT / 2] * c + y[(size_t) i] * sn;
                }
                for (int i = 0; i < HD; ++i) {
                    if (isq) eq.add(qo[((size_t) t * NH + j) * HD + i], r[(size_t) i]);
                    else ek.add(h2f(kc[(((size_t) cell0 + t) * NKV + (j - NH)) * HD + i]), r[(size_t) i]);
                }
            }
        std::printf("attn_qk_prepare%s: q max abs %.3g rel %.3g; k (fp16 cache) max abs %.3g rel %.3g\n", yarn ? " (YaRN x2)" : "",
                    eq.abs, eq.rel, ek.abs, ek.rel);
        if (eq.abs > 1e-3 || ek.rel > 2e-3) ++fails;
    }

    nvfp4_qk_prepare_checks(nd, fails);

    // ---- attention: a cache of L cells, decode windows and a prompt chunk
    const int64_t L = 3000, max_cells = 8192;   // four chunks per split selects the two-tile kernel
    std::vector<uint16_t> kc((size_t) max_cells * NKV * HD), vc(kc.size());
    for (auto& x : kc) x = basalt::kernels::f16_from_f32(nd(rng));
    for (auto& x : vc) x = basalt::kernels::f16_from_f32(nd(rng));
    const int TP = 300;   // the prompt chunk: rows at cells L - TP .. L - 1
    std::vector<float> q((size_t) TP * NH * HD);
    for (auto& x : q) x = 2.0f * nd(rng);
    uint16_t *d_kc = dev<uint16_t>(kc.size()), *d_vc = dev<uint16_t>(vc.size());
    float *d_q = dev<float>(q.size()), *d_out = dev<float>(q.size());
    float* d_scr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(max_cells, basalt::kernels::kGqaMaxWindow, NH));
    ck(cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "copy");
    const int64_t p0 = L - TP;
    // reference for the last 8 rows and a few early ones
    const std::vector<int> rows = {0, 1, 57, TP - 8, TP - 7, TP - 6, TP - 5, TP - 4, TP - 3, TP - 2, TP - 1};
    std::vector<std::vector<double>> want(rows.size(), std::vector<double>((size_t) NH * HD));
    for (size_t i = 0; i < rows.size(); ++i) ref_attn(&q[(size_t) rows[i] * NH * HD], kc, vc, p0 + rows[i] + 1, want[i].data());
    // decode: the last 8 rows as windows of 1..8 rows; each row bitwise equal across widths
    constexpr int TW = basalt::kernels::kGqaMaxWindow;
    std::vector<float> single((size_t) TW * NH * HD), got((size_t) TW * NH * HD);
    Err ed;
    bool bitwise = true;
    for (int T = 1; T <= TW; ++T) {
        const int r0 = TP - T;
        basalt::kernels::gqa_decode_attn(d_q + (size_t) r0 * NH * HD, d_kc, d_vc, NH, NKV, p0 + r0, T, d_scr, max_cells, d_out, nullptr);
        ck(cudaMemcpy(got.data(), d_out, (size_t) T * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
        // row TP-1 is the window's last row: compare with the single-row window
        const float* last = &got[(size_t) (T - 1) * NH * HD];
        if (T == 1) std::memcpy(single.data(), last, (size_t) NH * HD * 4);
        else if (std::memcmp(single.data(), last, (size_t) NH * HD * 4) != 0) bitwise = false;
        for (int t = 0; t < T; ++t) {
            const int row = r0 + t;
            for (size_t i = 0; i < rows.size(); ++i)
                if (rows[i] == row)
                    for (int j = 0; j < NH * HD; ++j) ed.add(got[(size_t) t * NH * HD + j], want[i][(size_t) j]);
        }
    }
    std::printf("gqa_decode_attn: max abs %.3g rel %.3g vs double; the last row bitwise equal across widths 1-%d: %s\n", ed.abs,
                ed.rel, TW, bitwise ? "yes" : "NO");
    if (ed.abs > 1e-3 || !bitwise) ++fails;   // fp16 q, K, V and p on the tensor cores
    {   // the same checks for decode_884_kernel (variant 4: Volta's own instruction, warps on their own)
        basalt::kernels::gqa_set_decode_variant(4);
        Err e4;
        bool bw4 = true;
        std::vector<float> single4((size_t) NH * HD);
        for (int T = 1; T <= TW; ++T) {
            const int r0 = TP - T;
            basalt::kernels::gqa_decode_attn(d_q + (size_t) r0 * NH * HD, d_kc, d_vc, NH, NKV, p0 + r0, T, d_scr, max_cells, d_out, nullptr);
            ck(cudaMemcpy(got.data(), d_out, (size_t) T * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            const float* last = &got[(size_t) (T - 1) * NH * HD];
            if (T == 1) std::memcpy(single4.data(), last, (size_t) NH * HD * 4);
            else if (std::memcmp(single4.data(), last, (size_t) NH * HD * 4) != 0) bw4 = false;
            for (int t = 0; t < T; ++t)
                for (size_t i = 0; i < rows.size(); ++i)
                    if (rows[i] == r0 + t)
                        for (int j = 0; j < NH * HD; ++j) e4.add(got[(size_t) t * NH * HD + j], want[i][(size_t) j]);
        }
        basalt::kernels::gqa_set_decode_variant(0);
        std::printf("variant 4: max abs %.3g rel %.3g vs double; the last row bitwise equal across widths 1-%d: %s\n", e4.abs, e4.rel,
                    TW, bw4 ? "yes" : "NO");
        if (e4.abs > 1e-3 || !bw4) ++fails;
    }
    {
        std::vector<uint32_t> masks(32);
        masks[0] = 1;
        for (int t = 1; t < 32; ++t) masks[t] = masks[(t - 1) / 2] | (1u << t);
        uint32_t* d_masks = dev<uint32_t>(masks.size());
        ck(cudaMemcpy(d_masks, masks.data(), masks.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "tree masks");
        Err tree_error;
        std::vector<double> reference((size_t) NH * HD);
        for (int T : {2, 8, 16, 32}) {
            basalt::kernels::gqa_decode_attn(d_q, d_kc, d_vc, NH, NKV, p0, T, d_scr, max_cells, d_out,
                                            nullptr, nullptr, {}, nullptr, nullptr, {}, d_masks);
            ck(cudaMemcpy(got.data(), d_out, (size_t) T * NH * HD * 4, cudaMemcpyDeviceToHost), "tree output");
            for (int t = 0; t < T; ++t) {
                ref_attn(&q[(size_t) t * NH * HD], kc, vc, p0 + t + 1, reference.data(), masks[t], p0);
                for (int j = 0; j < NH * HD; ++j) tree_error.add(got[(size_t) t * NH * HD + j], reference[j]);
            }
        }
        std::printf("gqa tree attention: max abs %.3g rel %.3g vs double\n", tree_error.abs, tree_error.rel);
        if (tree_error.abs > 1e-3) ++fails;
        cudaFree(d_masks);
    }
    {
        // a captured window reads its first cell on the device and loops its blocks over the chunks in use: bitwise the
        // host-position launch, past the grid's first round of chunks
        const int64_t L2 = 12000, cap2 = 65536, at = L2 - 8;
        std::vector<uint16_t> k2((size_t) L2 * NKV * HD), v2(k2.size());
        for (auto& x : k2) x = basalt::kernels::f16_from_f32(nd(rng));
        for (auto& x : v2) x = basalt::kernels::f16_from_f32(nd(rng));
        uint16_t *d_k2 = dev<uint16_t>((size_t) cap2 * NKV * HD), *d_v2 = dev<uint16_t>((size_t) cap2 * NKV * HD);
        float* d_s2 = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap2, 16, NH));
        int32_t* d_at = dev<int32_t>(2);
        const int32_t at2[2] = {(int32_t) at, 0};
        ck(cudaMemcpy(d_k2, k2.data(), k2.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_v2, v2.data(), v2.size() * 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_at, at2, sizeof at2, cudaMemcpyHostToDevice), "copy");
        std::vector<float> h1((size_t) 8 * NH * HD), h2(h1.size());
        basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at, 8, d_s2, cap2, d_out, nullptr);
        ck(cudaMemcpy(h1.data(), d_out, h1.size() * 4, cudaMemcpyDeviceToHost), "copy");
        basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at, 8, d_s2, cap2, d_out, nullptr, d_at);
        ck(cudaMemcpy(h2.data(), d_out, h2.size() * 4, cudaMemcpyDeviceToHost), "copy");
        const bool same = std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
        std::printf("gqa_decode_attn: device first cell at %lld of %lld cells bitwise the host launch: %s\n", (long long) at,
                    (long long) cap2, same ? "yes" : "NO");
        if (!same) ++fails;
        {   // queries one float past a 16-byte boundary: bitwise the aligned launch
            float* d_qo = dev<float>((size_t) 8 * NH * HD + 1);
            ck(cudaMemcpy(d_qo + 1, d_q, (size_t) 8 * NH * HD * 4, cudaMemcpyDeviceToDevice), "copy");
            basalt::kernels::gqa_decode_attn(d_qo + 1, d_k2, d_v2, NH, NKV, at, 8, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(h2.data(), d_out, h2.size() * 4, cudaMemcpyDeviceToHost), "copy");
            const bool same_q = std::memcmp(h1.data(), h2.data(), h1.size() * 4) == 0;
            std::printf("gqa_decode_attn: queries at a 4-byte offset bitwise the aligned launch: %s\n", same_q ? "yes" : "NO");
            if (!same_q) ++fails;
            cudaFree(d_qo);
        }
        {   // two sequences' windows in one launch (a batch window's segments), each bitwise its own launch
            const int TA = 5, TB = 7;
            std::vector<float> solo((size_t) (TA + TB) * NH * HD), seg(solo.size());
            basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, 3000, TA, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(solo.data(), d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            basalt::kernels::gqa_decode_attn(d_q + (size_t) TA * NH * HD, d_k2, d_v2, NH, NKV, at - TB, TB, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(solo.data() + (size_t) TA * NH * HD, d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            const int32_t atb[2] = {(int32_t) (at - TB), 0};
            ck(cudaMemcpy(d_at, atb, sizeof atb, cudaMemcpyHostToDevice), "copy");
            basalt::kernels::GqaSeg sg[2];
            sg[0].T = TA; sg[0].k_cache = d_k2; sg[0].v_cache = d_v2; sg[0].pos0 = 3000;
            sg[1].T = TB; sg[1].k_cache = d_k2; sg[1].v_cache = d_v2; sg[1].pos0 = at - TB; sg[1].pos_dev = d_at;
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, sg, 2, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(seg.data(), d_out, seg.size() * 4, cudaMemcpyDeviceToHost), "copy");
            const bool same_seg = std::memcmp(solo.data(), seg.data(), seg.size() * 4) == 0;
            std::printf("gqa_decode_attn_segs: windows of %d and %d rows in one launch bitwise their own launches: %s\n", TA, TB,
                        same_seg ? "yes" : "NO");
            if (!same_seg) ++fails;
            // the second WMMA kernel against the first: the same bits, as one launch and as these segments
            bool v_same = true;
            for (int T : {1, 2, 3, 5, 8, 11, 16}) {
                std::vector<float> a1((size_t) T * NH * HD), a2(a1.size());
                basalt::kernels::gqa_set_decode_variant(1);
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - 16, T, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(a1.data(), d_out, a1.size() * 4, cudaMemcpyDeviceToHost), "copy");
                basalt::kernels::gqa_set_decode_variant(2);
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - 16, T, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(a2.data(), d_out, a2.size() * 4, cudaMemcpyDeviceToHost), "copy");
                if (std::memcmp(a1.data(), a2.data(), a1.size() * 4) != 0) {
                    v_same = false;
                    std::printf("  decode variants differ at %d rows\n", T);
                }
            }
            std::vector<float> first(seg.size()), second(seg.size());
            basalt::kernels::gqa_set_decode_variant(1);
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, sg, 2, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(first.data(), d_out, first.size() * 4, cudaMemcpyDeviceToHost), "copy");
            basalt::kernels::gqa_set_decode_variant(2);
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, sg, 2, d_s2, cap2, d_out, nullptr);
            ck(cudaMemcpy(second.data(), d_out, second.size() * 4, cudaMemcpyDeviceToHost), "copy");
            if (std::memcmp(first.data(), second.data(), first.size() * 4) != 0) {
                v_same = false;
                std::printf("  decode variants differ on the segments\n");
            }
            {   // segments of 3 and 5 rows (two tiles each: the second kernel's case)
                basalt::kernels::GqaSeg s2[2] = {sg[0], sg[1]};
                s2[0].T = 3;
                s2[1].T = 5;
                std::vector<float> b1((size_t) 8 * NH * HD), b2(b1.size());
                for (int v : {1, 2}) {
                    basalt::kernels::gqa_set_decode_variant(v);
                    basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, s2, 2, d_s2, cap2, d_out, nullptr);
                    ck(cudaMemcpy((v == 1 ? b1 : b2).data(), d_out, b1.size() * 4, cudaMemcpyDeviceToHost), "copy");
                }
                if (std::memcmp(b1.data(), b2.data(), b1.size() * 4) != 0) {
                    v_same = false;
                    std::printf("  decode variants differ on the segments of 3 and 5 rows\n");
                }
            }
            basalt::kernels::gqa_set_decode_variant(0);
            std::printf("gqa_decode_attn: the second WMMA kernel bitwise the first (fp16 cache, 1 to 16 rows, segments): %s\n",
                        v_same ? "yes" : "NO");
            if (!v_same) ++fails;
            {   // variant 4: segments of 5 and 7 rows bitwise their own launches
                basalt::kernels::gqa_set_decode_variant(4);
                std::vector<float> so4((size_t) (TA + TB) * NH * HD), sg4(so4.size());
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, 3000, TA, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(so4.data(), d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
                basalt::kernels::gqa_decode_attn(d_q + (size_t) TA * NH * HD, d_k2, d_v2, NH, NKV, at - TB, TB, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(so4.data() + (size_t) TA * NH * HD, d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
                basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, sg, 2, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(sg4.data(), d_out, sg4.size() * 4, cudaMemcpyDeviceToHost), "copy");
                basalt::kernels::gqa_set_decode_variant(0);
                const bool ok4 = std::memcmp(so4.data(), sg4.data(), sg4.size() * 4) == 0;
                std::printf("variant 4: windows of %d and %d rows in one launch bitwise their own launches: %s\n", TA, TB,
                            ok4 ? "yes" : "NO");
                if (!ok4) ++fails;
            }
            // device-table indirect path with kv_stride = 3 (simulating multi-layer [seg][layer] packing), NTL=1 and NTL=2
            const int stride = 3, layer = 1;
            const int G = NH / NKV;
            const int t1 = (TA * G + 15) / 16 + (TB * G + 15) / 16;
            const int t2 = (TA * G + 31) / 32 + (TB * G + 31) / 32;
            const int ntl_plan = basalt::kernels::gqa_decode_segs_dev_ntl(t1, t2, cap2, false, false);
            const bool ntl_policy_ok =
                basalt::kernels::gqa_decode_segs_dev_ntl(17, 16, cap2, false, false) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(16, 12, cap2, false, false) == 1 &&
                basalt::kernels::gqa_decode_segs_dev_ntl(10, 7, cap2, false, false) == ntl_plan;
            if (!ntl_policy_ok) ++fails;
            std::vector<basalt::kernels::AttnSegKv> hkv((size_t) 2 * stride);
            hkv[(size_t) 0 * stride + layer] = {d_k2, d_v2, {}, {}};
            hkv[(size_t) 1 * stride + layer] = {d_k2, d_v2, {}, {}};
            basalt::kernels::AttnBatchMeta* d_meta = nullptr;
            basalt::kernels::AttnSegKv* d_kv = nullptr;
            ck(cudaMalloc(&d_meta, sizeof(basalt::kernels::AttnBatchMeta)), "malloc meta");
            ck(cudaMalloc(&d_kv, hkv.size() * sizeof(basalt::kernels::AttnSegKv)), "malloc kv");
            ck(cudaMemcpy(d_kv, hkv.data(), hkv.size() * sizeof(basalt::kernels::AttnSegKv), cudaMemcpyHostToDevice), "copy kv");
            for (int ntl : {1, ntl_plan}) {
                const int R = 16 * ntl;
                basalt::kernels::AttnBatchMeta hmeta{};
                hmeta.n = 2;
                hmeta.row0[1] = TA;
                hmeta.row0[2] = TA + TB;
                hmeta.tile0[1] = (TA * G + R - 1) / R;
                hmeta.tile0[2] = hmeta.tile0[1] + (TB * G + R - 1) / R;
                hmeta.pos0[0] = 3000;
                hmeta.pos0[1] = (int32_t) (at - TB);
                ck(cudaMemcpy(d_meta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy meta");
                const basalt::kernels::AttnBatchShape shape = basalt::kernels::attn_batch_shape(hmeta, hkv.data() + layer, stride, 1);
                std::vector<float> seg_dev(solo.size());
                basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, TA + TB, hmeta.tile0[2], d_meta, d_kv + layer, stride,
                                                          false, false, shape, d_s2, cap2, d_out, nullptr, nullptr, nullptr, ntl);
                ck(cudaMemcpy(seg_dev.data(), d_out, seg_dev.size() * 4, cudaMemcpyDeviceToHost), "copy dev");
                const bool same_dev = std::memcmp(solo.data(), seg_dev.data(), seg_dev.size() * 4) == 0;
                std::printf("gqa_decode_attn_segs_dev (ntl=%d): fp16 device table bitwise solo launches: %s\n", ntl,
                            same_dev ? "yes" : "NO");
                if (!same_dev) ++fails;
                // capture once with [TA, TB], swap metadata to [TB, TA] (same rows and total_tiles), replay the same graph
                cudaStream_t cap_st = nullptr;
                ck(cudaStreamCreateWithFlags(&cap_st, cudaStreamNonBlocking), "create stream");
                cudaGraph_t gr = nullptr;
                cudaGraphExec_t ge = nullptr;
                ck(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeRelaxed), "begin capture");
                basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, TA + TB, hmeta.tile0[2], d_meta, d_kv + layer, stride,
                                                          false, false, shape, d_s2, cap2, d_out, cap_st, nullptr, nullptr, ntl);
                ck(cudaStreamEndCapture(cap_st, &gr), "end capture");
                ck(cudaGraphInstantiate(&ge, gr, 0), "instantiate graph");
                cudaGraphDestroy(gr);
                basalt::kernels::AttnBatchMeta hswap{};
                hswap.n = 2;
                hswap.row0[1] = TB;
                hswap.row0[2] = TB + TA;
                hswap.tile0[1] = (TB * G + R - 1) / R;
                hswap.tile0[2] = hswap.tile0[1] + (TA * G + R - 1) / R;
                hswap.pos0[0] = (int32_t) (at - TB);
                hswap.pos0[1] = 3000;
                ck(cudaMemcpyAsync(d_meta, &hswap, sizeof hswap, cudaMemcpyHostToDevice, cap_st), "copy swap meta");
                ck(cudaGraphLaunch(ge, cap_st), "launch graph");
                ck(cudaStreamSynchronize(cap_st), "sync graph");
                std::vector<float> swap_got(solo.size()), swap_ref(solo.size());
                ck(cudaMemcpy(swap_got.data(), d_out, swap_got.size() * 4, cudaMemcpyDeviceToHost), "copy swap got");
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - TB, TB, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(swap_ref.data(), d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy swap ref0");
                basalt::kernels::gqa_decode_attn(d_q + (size_t) TB * NH * HD, d_k2, d_v2, NH, NKV, 3000, TA, d_s2, cap2, d_out, nullptr);
                ck(cudaMemcpy(swap_ref.data() + (size_t) TB * NH * HD, d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy swap ref1");
                const bool same_swap = std::memcmp(swap_ref.data(), swap_got.data(), swap_ref.size() * 4) == 0;
                std::printf("gqa_decode_attn_segs_dev (ntl=%d): captured graph replayed with swapped segments bitwise solo: %s\n",
                            ntl, same_swap ? "yes" : "NO");
                if (!same_swap) ++fails;
                cudaGraphExecDestroy(ge);
                cudaStreamDestroy(cap_st);
                if (ntl_plan == 1) break;
            }
            cudaFree(d_meta);
            cudaFree(d_kv);
            ck(cudaMemcpy(d_at, at2, sizeof at2, cudaMemcpyHostToDevice), "copy");
        }
        // its cost at a short context in a large capacity, against the host launch's grid of the chunks in use
        const int32_t near_at[2] = {2999, 0};
        ck(cudaMemcpy(d_at, near_at, sizeof near_at, cudaMemcpyHostToDevice), "copy");
        double us[2];
        for (int dv = 0; dv < 2; ++dv) {
            for (int i = 0; i < 5; ++i)
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, 2999, 1, d_s2, cap2, d_out, nullptr, dv ? d_at : nullptr);
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i)
                basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, 2999, 1, d_s2, cap2, d_out, nullptr, dv ? d_at : nullptr);
            cudaDeviceSynchronize();
            us[dv] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200;
        }
        std::printf("bench: decode 1 row x 3000 cells in %lld: %.1f us host first cell, %.1f us device first cell\n",
                    (long long) cap2, us[0], us[1]);
        for (int T : {1, 5, 8, 16}) {   // a window of T rows near 12K cells: the one-pass kernel, then the two-pass ones
            double tv[5] = {};
            for (int v : {4, 3, 2, 1}) {
                basalt::kernels::gqa_set_decode_variant(v);
                for (int i = 0; i < 5; ++i) basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - 8, T, d_s2, cap2, d_out, nullptr);
                cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 100; ++i) basalt::kernels::gqa_decode_attn(d_q, d_k2, d_v2, NH, NKV, at - 8, T, d_s2, cap2, d_out, nullptr);
                cudaDeviceSynchronize();
                tv[v] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100;
            }
            basalt::kernels::gqa_set_decode_variant(0);
            std::printf("bench: decode %d rows x %lld cells: %.1f us (two passes: %.1f, the first WMMA kernel %.1f; variant 4: %.1f)\n",
                        T, (long long) at, tv[3], tv[2], tv[1], tv[4]);
        }
        cudaFree(d_k2); cudaFree(d_v2); cudaFree(d_s2); cudaFree(d_at);
    }
    // prompt chunk (the fp16 and int8 prompt kernels here, prompt_wmma_kernel in its own blocks: it is Volta's default)
    basalt::kernels::gqa_set_prompt_wmma(2);
    basalt::kernels::gqa_prompt_attn(d_q, d_kc, d_vc, NH, NKV, p0, TP, d_out, nullptr);
    std::vector<float> pr(q.size());
    ck(cudaMemcpy(pr.data(), d_out, pr.size() * 4, cudaMemcpyDeviceToHost), "copy");
    Err ep;
    for (size_t i = 0; i < rows.size(); ++i)
        for (int j = 0; j < NH * HD; ++j) ep.add(pr[(size_t) rows[i] * NH * HD + j], want[i][(size_t) j]);
    std::printf("gqa_prompt_attn: max abs %.3g rel %.3g vs double (fp16 q and p)\n", ep.abs, ep.rel);
    if (ep.abs > 5e-3) ++fails;
    {   // the prompt on Volta's tensor cores (prompt_wmma_kernel), the same chunk
        basalt::kernels::gqa_set_prompt_wmma(1);
        basalt::kernels::gqa_prompt_attn(d_q, d_kc, d_vc, NH, NKV, p0, TP, d_out, nullptr);
        basalt::kernels::gqa_set_prompt_wmma(2);
        std::vector<float> pw(q.size());
        ck(cudaMemcpy(pw.data(), d_out, pw.size() * 4, cudaMemcpyDeviceToHost), "copy");
        Err ew;
        for (size_t i = 0; i < rows.size(); ++i)
            for (int j = 0; j < NH * HD; ++j) ew.add(pw[(size_t) rows[i] * NH * HD + j], want[i][(size_t) j]);
        std::printf("gqa_prompt_attn, tensor cores: max abs %.3g rel %.3g vs double (fp16 q and p, fp32 sums)\n", ew.abs, ew.rel);
        if (ew.abs > 5e-3) ++fails;
    }

    // ---- int8 cache: the same cells as codes and per-64 scales (the write kernel's rule), against the reference on the
    // dequantized values
    {
        const size_t rows = (size_t) max_cells * NKV;
        std::vector<int8_t> k8(rows * HD), v8(rows * HD);
        std::vector<uint16_t> ks(rows * HD / 64), vs(rows * HD / 64), kd(kc.size()), vd(vc.size());
        auto quant = [&](const std::vector<uint16_t>& src, std::vector<int8_t>& q, std::vector<uint16_t>& sc, std::vector<uint16_t>& deq) {
            for (size_t g = 0; g < rows * HD / 64; ++g) {
                float amax = 0;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(h2f(src[g * 64 + i])));
                const uint16_t h = basalt::kernels::f16_from_f32(amax / 127.0f);
                const float s16 = h2f(h);
                sc[g] = h;
                for (int i = 0; i < 64; ++i) {
                    const float c = s16 > 0 ? std::rint(h2f(src[g * 64 + i]) / s16) : 0.0f;
                    q[g * 64 + i] = (int8_t) std::max(-127.0f, std::min(127.0f, c));
                    deq[g * 64 + i] = basalt::kernels::f16_from_f32(q[g * 64 + i] * s16);
                }
            }
        };
        quant(kc, k8, ks, kd);
        quant(vc, v8, vs, vd);
        basalt::kernels::KvInt8 q8;
        ck(cudaMalloc(&q8.k, k8.size()), "malloc");
        ck(cudaMalloc(&q8.v, v8.size()), "malloc");
        ck(cudaMalloc(&q8.ks, ks.size() * 2), "malloc");
        ck(cudaMalloc(&q8.vs, vs.size() * 2), "malloc");
        cudaMemcpy(q8.k, k8.data(), k8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(q8.v, v8.data(), v8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(q8.ks, ks.data(), ks.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(q8.vs, vs.data(), vs.size() * 2, cudaMemcpyHostToDevice);
        // the prompt kernel rounds the queries to int8 per 64 dims (amax / 127) for its int8 QK: references on the
        // queries as given and on those
        auto ref8 = [&](const float* qrow, int64_t visible, double* w, double* wq) {
            ref_attn(qrow, kd, vd, visible, w);
            std::vector<float> qq(qrow, qrow + (size_t) NH * HD);
            for (size_t g0 = 0; g0 < qq.size(); g0 += 64) {
                float amax = 0;
                for (int i = 0; i < 64; ++i) amax = std::max(amax, std::fabs(qq[g0 + i]));
                for (int i = 0; i < 64; ++i)
                    qq[g0 + i] = amax > 0 ? (float) std::nearbyint(qq[g0 + i] * (127.0f / amax)) * (amax / 127.0f) : 0.0f;
            }
            ref_attn(qq.data(), kd, vd, visible, wq);
        };
        std::vector<double> w8((size_t) NH * HD), w8q((size_t) NH * HD);
        ref8(&q[(size_t) (TP - 1) * NH * HD], p0 + TP, w8.data(), w8q.data());
        basalt::kernels::gqa_decode_attn(d_q + (size_t) (TP - 1) * NH * HD, nullptr, nullptr, NH, NKV, p0 + TP - 1, 1, d_scr,
                                         max_cells, d_out, nullptr, nullptr, q8);
        std::vector<float> g8((size_t) NH * HD);
        ck(cudaMemcpy(g8.data(), d_out, g8.size() * 4, cudaMemcpyDeviceToHost), "copy");
        // The aligned vector load and unaligned scalar load must give the
        // same rows, including a partially filled second query tile.
        float* shifted = dev<float>(8 * NH * HD + 1);
        for (int rows : {5, 6, 7, 8}) {
            const float* aligned = d_q + (size_t) (TP - rows) * NH * HD;
            const size_t n = (size_t) rows * NH * HD;
            ck(cudaMemcpy(shifted + 1, aligned, n * sizeof(float), cudaMemcpyDeviceToDevice), "shift query");
            std::vector<float> a(n), b(n);
            auto run = [&](const float* input, std::vector<float>& output) {
                basalt::kernels::gqa_decode_attn(input, nullptr, nullptr, NH, NKV, p0 + TP - rows, rows, d_scr,
                                                 max_cells, d_out, nullptr, nullptr, q8);
                ck(cudaMemcpy(output.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost), "query staging");
            };
            run(aligned, a);
            run(shifted + 1, b);
            if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0 ||
                std::memcmp(a.data() + n - g8.size(), g8.data(), g8.size() * sizeof(float)) != 0) {
                std::printf("int8 cache: query staging differs at %d rows\n", rows);
                ++fails;
            }
        }
        cudaFree(shifted);
        Err e8;
        for (int j = 0; j < NH * HD; ++j) e8.add(g8[(size_t) j], w8[(size_t) j]);
        std::printf("int8 cache: decode max abs %.3g rel %.3g vs double on the dequantized cells\n", e8.abs, e8.rel);
        {   // variant 4 on the int8 cache
            basalt::kernels::gqa_set_decode_variant(4);
            basalt::kernels::gqa_decode_attn(d_q + (size_t) (TP - 1) * NH * HD, nullptr, nullptr, NH, NKV, p0 + TP - 1, 1, d_scr,
                                             max_cells, d_out, nullptr, nullptr, q8);
            basalt::kernels::gqa_set_decode_variant(0);
            std::vector<float> g4((size_t) NH * HD);
            ck(cudaMemcpy(g4.data(), d_out, g4.size() * 4, cudaMemcpyDeviceToHost), "copy");
            Err e84;
            for (int j = 0; j < NH * HD; ++j) e84.add(g4[(size_t) j], w8[(size_t) j]);
            std::printf("int8 cache, variant 4: decode max abs %.3g rel %.3g vs double on the dequantized cells\n", e84.abs, e84.rel);
            if (e84.abs > 1e-3) ++fails;
        }
        {   // the second WMMA kernel bitwise the first on the int8 cache, windows of 1, 6 and 16 rows
            bool v8 = true;
            for (int T : {1, 6, 16}) {
                std::vector<float> a1((size_t) T * NH * HD), a2(a1.size());
                for (int v : {1, 2}) {
                    basalt::kernels::gqa_set_decode_variant(v);
                    basalt::kernels::gqa_decode_attn(d_q + (size_t) (TP - T) * NH * HD, nullptr, nullptr, NH, NKV, p0 + TP - T, T,
                                                     d_scr, max_cells, d_out, nullptr, nullptr, q8);
                    ck(cudaMemcpy((v == 1 ? a1 : a2).data(), d_out, a1.size() * 4, cudaMemcpyDeviceToHost), "copy");
                }
                if (std::memcmp(a1.data(), a2.data(), a1.size() * 4) != 0) v8 = false;
            }
            basalt::kernels::gqa_set_decode_variant(0);
            std::printf("int8 cache: the second WMMA kernel bitwise the first (1, 6, 16 rows): %s\n", v8 ? "yes" : "NO");
            if (!v8) ++fails;
        }
        // decode reads code x scale in fp32, the reference its fp16 rounding
        if (e8.abs > 1e-3) ++fails;

        // prompt chunks at the end of the L cells: 300 rows (narrow: 4-warp blocks), the same with split scratch (the
        // cells split over more blocks and merged), and 2048 rows (8-warp blocks), each at rows on and around the block
        // and key-tile edges
        const int TB = 2048;
        std::vector<float> qb((size_t) TB * NH * HD);
        for (auto& x : qb) x = 2.0f * nd(rng);
        float *d_qb = dev<float>(qb.size()), *d_ob = dev<float>(qb.size());
        ck(cudaMemcpy(d_qb, qb.data(), qb.size() * 4, cudaMemcpyHostToDevice), "copy");
        const size_t split_floats = basalt::kernels::gqa_prompt_split_floats(TP, NH, 8);
        float* d_split = dev<float>(split_floats);
        for (int cfg = 0; cfg < 3; ++cfg) {
            const int T = cfg < 2 ? TP : TB;
            const int64_t pp = L - T;
            const float* qh = cfg < 2 ? q.data() : qb.data();
            basalt::kernels::gqa_prompt_attn(cfg < 2 ? d_q : d_qb, nullptr, nullptr, NH, NKV, pp, T, d_ob, nullptr, q8,
                                             cfg == 1 ? d_split : nullptr, cfg == 1 ? split_floats : 0);
            std::vector<float> po((size_t) T * NH * HD);
            ck(cudaMemcpy(po.data(), d_ob, po.size() * 4, cudaMemcpyDeviceToHost), "copy");
            Err p8, p8q;
            for (const int r : {0, 1, 57, 63, 64, 65, 127, 128, 255, T - 2, T - 1, 1000, 2047}) {
                if (r >= T) continue;
                ref8(&qh[(size_t) r * NH * HD], pp + r + 1, w8.data(), w8q.data());
                for (int j = 0; j < NH * HD; ++j) {
                    p8.add(po[(size_t) r * NH * HD + j], w8[(size_t) j]);
                    p8q.add(po[(size_t) r * NH * HD + j], w8q[(size_t) j]);
                }
            }
            static const char* what[3] = {"300 rows", "300 rows split", "2048 rows"};
            std::printf("int8 cache: prompt %s max abs %.3g (%.3g against int8-rounded queries) vs double on the dequantized "
                        "cells\n", what[cfg], p8.abs, p8q.abs);
            // the prompt's QK reads int8 queries; its P V rounds each probability times its cell's scale to u8 per row per
            // 64-cell tile (half a step of 1/255 of the tile's largest product each), summed exactly in int32
            if (p8q.abs > 2e-2 || p8.abs > 3e-2) ++fails;
        }
        {   // the prompt on the tensor cores: the same chunks against the dequantized cells, then the 2048 rows
            // read in one, two and three chunks: each row bitwise the same (a row's result never depends on its chunk)
            basalt::kernels::gqa_set_prompt_wmma(1);
            for (int cfg : {0, 2}) {
                const int T = cfg < 2 ? TP : TB;
                const int64_t pp = L - T;
                const float* qh = cfg < 2 ? q.data() : qb.data();
                basalt::kernels::gqa_prompt_attn(cfg < 2 ? d_q : d_qb, nullptr, nullptr, NH, NKV, pp, T, d_ob, nullptr, q8);
                std::vector<float> po((size_t) T * NH * HD);
                ck(cudaMemcpy(po.data(), d_ob, po.size() * 4, cudaMemcpyDeviceToHost), "copy");
                Err pw;
                for (const int r : {0, 1, 15, 16, 17, 31, 32, 33, 57, 63, 64, 65, 127, 128, 255, T - 2, T - 1, 1000, 2047}) {
                    if (r >= T) continue;
                    ref8(&qh[(size_t) r * NH * HD], pp + r + 1, w8.data(), w8q.data());
                    for (int j = 0; j < NH * HD; ++j) pw.add(po[(size_t) r * NH * HD + j], w8[(size_t) j]);
                }
                std::printf("int8 cache, tensor cores: prompt %s max abs %.3g rel %.3g vs double on the dequantized cells\n",
                            cfg < 2 ? "300 rows" : "2048 rows", pw.abs, pw.rel);
                if (pw.abs > 5e-3) ++fails;
            }
            std::vector<float> one((size_t) TB * NH * HD), cut(one.size());
            const int64_t pp = L - TB;
            basalt::kernels::gqa_prompt_attn(d_qb, nullptr, nullptr, NH, NKV, pp, TB, d_ob, nullptr, q8);
            ck(cudaMemcpy(one.data(), d_ob, one.size() * 4, cudaMemcpyDeviceToHost), "copy");
            bool same = true;
            for (const std::vector<int>& parts : {std::vector<int>{1000, 1048}, std::vector<int>{17, 500, 1531}, std::vector<int>{1, 2047}}) {
                int r0 = 0;
                for (const int n : parts) {
                    basalt::kernels::gqa_prompt_attn(d_qb + (size_t) r0 * NH * HD, nullptr, nullptr, NH, NKV, pp + r0, n,
                                                     d_ob + (size_t) r0 * NH * HD, nullptr, q8);
                    r0 += n;
                }
                ck(cudaMemcpy(cut.data(), d_ob, cut.size() * 4, cudaMemcpyDeviceToHost), "copy");
                if (std::memcmp(one.data(), cut.data(), one.size() * 4) != 0) {
                    same = false;
                    std::printf("  tensor-core prompt: %zu chunks differ from one\n", parts.size());
                }
            }
            basalt::kernels::gqa_set_prompt_wmma(2);
            std::printf("int8 cache, tensor cores: 2048 rows in one, two and three chunks bitwise the same: %s\n", same ? "yes" : "NO");
            if (!same) ++fails;
        }
        // Extending the prompt across a key tile must not change the rows whose causal mask hid the new cells.
        std::vector<float> all((size_t) TP * NH * HD), prefix(all.size());
        basalt::kernels::gqa_prompt_attn(d_q, nullptr, nullptr, NH, NKV, 0, TP, d_ob, nullptr, q8);
        ck(cudaMemcpy(all.data(), d_ob, all.size() * sizeof(float), cudaMemcpyDeviceToHost), "full prompt");
        for (int n : {1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257}) {
            const size_t bytes = (size_t) n * NH * HD * sizeof(float);
            basalt::kernels::gqa_prompt_attn(d_q, nullptr, nullptr, NH, NKV, 0, n, d_ob, nullptr, q8);
            ck(cudaMemcpy(prefix.data(), d_ob, bytes, cudaMemcpyDeviceToHost), "prompt prefix");
            if (std::memcmp(prefix.data(), all.data(), bytes) != 0) {
                std::printf("int8 cache: the first %d prompt rows differ in a longer call\n", n);
                ++fails;
            }
        }
        cudaFree(d_qb);
        cudaFree(d_ob);
        cudaFree(d_split);
    }

    // ---- NVFP4 cache: the same cells as codes and per-16 scales (the write rule), the decode kernel against the reference
    // on the decoded cells, a row's bits the same at every window width and beside another window in one launch; a prompt
    // chunk through the int8 copy (kv4_to_int8) and the int8 kernel
    {
        const size_t n = (size_t) max_cells * NKV * HD;
        std::vector<uint8_t> c4[2], s4[2];
        std::vector<uint16_t> d4[2];
        for (int t = 0; t < 2; ++t) {
            std::vector<float> x(n);
            for (size_t i = 0; i < n; ++i) x[i] = h2f((t ? vc : kc)[i]);
            quant4(x, c4[t], s4[t], d4[t]);
        }
        const basalt::kernels::KvInt8 f4 = alloc4(n);
        ck(cudaMemcpy(f4.k, c4[0].data(), n / 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.v, c4[1].data(), n / 2, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.ks, s4[0].data(), n / 16, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(f4.vs, s4[1].data(), n / 16, cudaMemcpyHostToDevice), "copy");
        std::vector<double> w4((size_t) NH * HD);
        ref_attn(&q[(size_t) (TP - 1) * NH * HD], d4[0], d4[1], p0 + TP, w4.data());
        std::vector<float> one((size_t) NH * HD), win((size_t) TW * NH * HD);
        bool same = true;
        Err e4;
        for (int T = 1; T <= TW; ++T) {
            basalt::kernels::gqa_decode_attn(d_q + (size_t) (TP - T) * NH * HD, nullptr, nullptr, NH, NKV, p0 + TP - T, T, d_scr,
                                             max_cells, d_out, nullptr, nullptr, f4);
            ck(cudaMemcpy(win.data(), d_out, (size_t) T * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            const float* last = &win[(size_t) (T - 1) * NH * HD];
            if (T == 1) {
                std::memcpy(one.data(), last, one.size() * 4);
                for (int j = 0; j < NH * HD; ++j) e4.add(one[(size_t) j], w4[(size_t) j]);
            } else if (std::memcmp(one.data(), last, one.size() * 4) != 0) {
                same = false;
            }
        }
        std::printf("nvfp4 cache: decode max abs %.3g rel %.3g vs double on the decoded cells; the last row bitwise equal across "
                    "widths 1-%d: %s\n", e4.abs, e4.rel, TW, same ? "yes" : "NO");
        if (e4.abs > 1e-3 || !same) ++fails;
        {
            const int TA = 5, TB = 7;
            std::vector<float> solo((size_t) (TA + TB) * NH * HD), seg(solo.size());
            basalt::kernels::gqa_decode_attn(d_q, nullptr, nullptr, NH, NKV, 1000, TA, d_scr, max_cells, d_out, nullptr, nullptr, f4);
            ck(cudaMemcpy(solo.data(), d_out, (size_t) TA * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            basalt::kernels::gqa_decode_attn(d_q + (size_t) TA * NH * HD, nullptr, nullptr, NH, NKV, 2500, TB, d_scr, max_cells, d_out,
                                             nullptr, nullptr, f4);
            ck(cudaMemcpy(solo.data() + (size_t) TA * NH * HD, d_out, (size_t) TB * NH * HD * 4, cudaMemcpyDeviceToHost), "copy");
            basalt::kernels::GqaSeg sg[2];
            sg[0].T = TA;
            sg[0].pos0 = 1000;
            sg[0].q8 = f4;
            sg[1] = sg[0];
            sg[1].T = TB;
            sg[1].pos0 = 2500;
            basalt::kernels::gqa_decode_attn_segs(d_q, NH, NKV, sg, 2, d_scr, max_cells, d_out, nullptr);
            ck(cudaMemcpy(seg.data(), d_out, seg.size() * 4, cudaMemcpyDeviceToHost), "copy");
            const bool same_seg = std::memcmp(solo.data(), seg.data(), seg.size() * 4) == 0;
            std::printf("nvfp4 cache: windows of %d and %d rows in one launch bitwise their own launches: %s\n", TA, TB,
                        same_seg ? "yes" : "NO");
            if (!same_seg) ++fails;
            const int G = NH / NKV;
            const int t1 = (TA * G + 15) / 16 + (TB * G + 15) / 16;
            const int t2 = (TA * G + 31) / 32 + (TB * G + 31) / 32;
            const int ntl4 = basalt::kernels::gqa_decode_segs_dev_ntl(t1, t2, 65536, true, true);
            basalt::kernels::AttnSegKv hkv[2] = {{nullptr, nullptr, f4, {}}, {nullptr, nullptr, f4, {}}};
            basalt::kernels::AttnBatchMeta* d_meta = nullptr;
            basalt::kernels::AttnSegKv* d_kv = nullptr;
            ck(cudaMalloc(&d_meta, sizeof(basalt::kernels::AttnBatchMeta)), "malloc meta");
            ck(cudaMalloc(&d_kv, sizeof hkv), "malloc kv");
            ck(cudaMemcpy(d_kv, hkv, sizeof hkv, cudaMemcpyHostToDevice), "copy kv");
            for (int ntl : {1, ntl4}) {
                const int R = 16 * ntl;
                basalt::kernels::AttnBatchMeta hmeta{};
                hmeta.n = 2;
                hmeta.row0[1] = TA;
                hmeta.row0[2] = TA + TB;
                hmeta.tile0[1] = (TA * G + R - 1) / R;
                hmeta.tile0[2] = hmeta.tile0[1] + (TB * G + R - 1) / R;
                hmeta.pos0[0] = 1000;
                hmeta.pos0[1] = 2500;
                ck(cudaMemcpy(d_meta, &hmeta, sizeof hmeta, cudaMemcpyHostToDevice), "copy meta");
                std::vector<float> seg_dev(solo.size());
                basalt::kernels::gqa_decode_attn_segs_dev(d_q, NH, NKV, TA + TB, hmeta.tile0[2], d_meta, d_kv, 1, true, true,
                                                          basalt::kernels::attn_batch_shape(hmeta, hkv, 1, 1), d_scr, max_cells, d_out, nullptr,
                                                          nullptr, nullptr, ntl);
                ck(cudaMemcpy(seg_dev.data(), d_out, seg_dev.size() * 4, cudaMemcpyDeviceToHost), "copy dev");
                const bool same_dev = std::memcmp(solo.data(), seg_dev.data(), seg_dev.size() * 4) == 0;
                std::printf("nvfp4 cache: gqa_decode_attn_segs_dev (ntl=%d) bitwise solo launches: %s\n", ntl,
                            same_dev ? "yes" : "NO");
                if (!same_dev) ++fails;
                if (ntl4 == 1) break;
            }
            cudaFree(d_meta);
            cudaFree(d_kv);
        }
        {
            basalt::kernels::KvInt8 c8;
            ck(cudaMalloc(&c8.k, n), "malloc");
            ck(cudaMalloc(&c8.v, n), "malloc");
            ck(cudaMalloc(&c8.ks, n / 64 * 2), "malloc");
            ck(cudaMalloc(&c8.vs, n / 64 * 2), "malloc");
            basalt::kernels::kv4_to_int8(f4, c8, L, NKV, nullptr);
            basalt::kernels::gqa_prompt_attn(d_q, nullptr, nullptr, NH, NKV, p0, TP, d_out, nullptr, c8);
            std::vector<float> po(q.size());
            ck(cudaMemcpy(po.data(), d_out, po.size() * 4, cudaMemcpyDeviceToHost), "copy");
            Err p4;
            std::vector<double> wr((size_t) NH * HD);
            for (const int r : {0, 1, 57, 63, 64, 65, 127, 128, 255, TP - 2, TP - 1}) {
                ref_attn(&q[(size_t) r * NH * HD], d4[0], d4[1], p0 + r + 1, wr.data());
                for (int j = 0; j < NH * HD; ++j) p4.add(po[(size_t) r * NH * HD + j], wr[(size_t) j]);
            }
            std::printf("nvfp4 cache: prompt 300 rows through the int8 copy max abs %.3g rel %.3g vs double on the decoded cells\n",
                        p4.abs, p4.rel);
            // the int8 prompt kernel's own rounding (int8 queries, u8 probabilities) on top of the copy's int8 rounding
            if (p4.abs > 3e-2) ++fails;
            cudaFree(c8.k); cudaFree(c8.v); cudaFree(c8.ks); cudaFree(c8.vs);
        }
        free4(f4);
    }

    // ---- microbench: one decode row at 3000 cells, and the 300-row chunk
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int reps = 50;
    cudaEventRecord(a);
    for (int i = 0; i < reps; ++i)
        basalt::kernels::gqa_decode_attn(d_q, d_kc, d_vc, NH, NKV, L - 1, 1, d_scr, max_cells, d_out, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    const double us_dec = 1000.0 * ms / reps, bytes = (double) L * NKV * HD * 2 * 2;
    cudaEventRecord(a);
    for (int i = 0; i < 10; ++i) basalt::kernels::gqa_prompt_attn(d_q, d_kc, d_vc, NH, NKV, p0, TP, d_out, nullptr);
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&ms, a, b);
    const double us_pr = 1000.0 * ms / 10;
    double flops = 0;
    for (int t = 0; t < TP; ++t) flops += 4.0 * NH * HD * (double) (p0 + t + 1);
    std::printf("bench: decode 1 row x %lld cells %.1f us (%.0f GB/s of K/V); prompt %d rows %.1f us (%.1f TFLOP/s)\n",
                (long long) L, us_dec, bytes / us_dec / 1e3, TP, us_pr, flops / us_pr / 1e6);
    {   // (Lapilli, V100) the prompt on the tensor cores: the eight-warp kernel against the six-warp one, bitwise, the 27B's heads
        // and the A3B's, both caches; its splits against it unsplit; --prompt-bench times them
        const bool bench = argc > 1 && std::strcmp(argv[1], "--prompt-bench") == 0;
        for (const auto& [heads, kvs] : {std::pair<int, int>{24, 4}, {16, 2}}) {
            const int64_t cap = bench ? 131072 : 16384;
            uint16_t* bk = dev<uint16_t>((size_t) cap * kvs * HD);
            uint16_t* bv = dev<uint16_t>((size_t) cap * kvs * HD);
            basalt::kernels::KvInt8 b8;
            cudaMalloc(&b8.k, (size_t) cap * kvs * HD);
            cudaMalloc(&b8.v, (size_t) cap * kvs * HD);
            cudaMalloc(&b8.ks, (size_t) cap * kvs * HD / 64 * 2);
            cudaMalloc(&b8.vs, (size_t) cap * kvs * HD / 64 * 2);
            {
                std::vector<uint16_t> hk((size_t) cap * kvs * HD), hs((size_t) cap * kvs * HD / 64);
                std::vector<int8_t> h8((size_t) cap * kvs * HD);
                for (int both = 0; both < 2; ++both) {
                    for (auto& v : hk) v = basalt::kernels::f16_from_f32(0.6f * nd(rng));
                    for (auto& v : h8) v = (int8_t) std::lround(std::max(-127.f, std::min(127.f, 40.f * nd(rng))));
                    for (auto& v : hs) v = basalt::kernels::f16_from_f32(0.012f + 0.004f * std::fabs(nd(rng)));
                    cudaMemcpy(both ? bv : bk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(both ? b8.v : b8.k, h8.data(), h8.size(), cudaMemcpyHostToDevice);
                    cudaMemcpy(both ? b8.vs : b8.ks, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
                }
            }
            const int Tmax = 4096;
            std::vector<float> hq((size_t) Tmax * heads * HD);
            for (auto& v : hq) v = 1.1f * nd(rng);
            float* bq = dev<float>(hq.size());
            float* bo = dev<float>(hq.size());
            float* bo2 = dev<float>(hq.size());
            cudaMemcpy(bq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice);
            const size_t sf = basalt::kernels::gqa_prompt_split_floats(4096, heads, 3);
            float* bs = dev<float>(sf);
            for (const bool i8 : {true, false})
                for (const int64_t cells : bench ? std::vector<int64_t>{4096, 16384, 65536, 131072} : std::vector<int64_t>{333, 5000, 16384})
                    for (const int T : bench ? std::vector<int>{16, 64, 128, 256, 512, 1024, 4096} : std::vector<int>{1, 17, 100, 333, 2048}) {
                        if (T > cells) continue;
                        const basalt::kernels::KvInt8 kv = i8 ? b8 : basalt::kernels::KvInt8{};
                        const int64_t pp = cells - T;
                        const size_t n = (size_t) T * heads * HD;
                        const auto run = [&](int variant, float* o, bool split) {
                            basalt::kernels::gqa_set_prompt_wmma(variant);
                            basalt::kernels::gqa_prompt_attn(bq, bk, bv, heads, kvs, pp, T, o, nullptr, kv, split ? bs : nullptr, split ? sf : 0);
                            basalt::kernels::gqa_set_prompt_wmma(0);
                        };
                        cudaMemset(bo, 0xFF, n * 4);
                        cudaMemset(bo2, 0xFF, n * 4);
                        run(3, bo, false);
                        run(1, bo2, false);
                        std::vector<float> a0(n), a1(n);
                        cudaMemcpy(a0.data(), bo, n * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(a1.data(), bo2, n * 4, cudaMemcpyDeviceToHost);
                        const bool same = std::memcmp(a0.data(), a1.data(), n * 4) == 0;
                        run(1, bo2, true);
                        std::vector<float> a2(n);
                        cudaMemcpy(a2.data(), bo2, n * 4, cudaMemcpyDeviceToHost);
                        double worst = 0, top = 0;
                        for (size_t i = 0; i < n; ++i) {
                            worst = std::max(worst, (double) std::fabs(a2[i] - a1[i]));
                            top = std::max(top, (double) std::fabs(a1[i]));
                        }
                        const bool ok = same && worst < 2e-3 && std::isfinite(worst);
                        if (!ok) ++fails;
                        if (!ok || !bench)
                            std::printf("prompt on the tensor cores, %d heads, %s cache, %lld cells, %d rows: eight warps %s; split, at most %.2g from it (of %.2g)\n", heads,
                                        i8 ? "int8" : "fp16", (long long) cells, T, same ? "bitwise the six-warp kernel's" : "DIFFER", worst, top);
                        if (bench) {
                            const auto us = [&](int variant, bool split) {
                                const int reps = cells * T > 20000000 ? 2 : 6;
                                run(variant, bo, split);
                                cudaEvent_t e0, e1;
                                cudaEventCreate(&e0);
                                cudaEventCreate(&e1);
                                cudaEventRecord(e0);
                                for (int i = 0; i < reps; ++i) run(variant, bo, split);
                                cudaEventRecord(e1);
                                cudaEventSynchronize(e1);
                                float ms = 0;
                                cudaEventElapsedTime(&ms, e0, e1);
                                cudaEventDestroy(e0);
                                cudaEventDestroy(e1);
                                return (double) ms / reps;
                            };
                            double fl = 0;
                            for (int64_t t = 0; t < T; ++t) fl += 4.0 * heads * HD * (double) (pp + t + 1);
                            const double t3 = us(3, false), t1 = us(1, false), ts = us(1, true);
                            std::printf("bench: %2d heads, %s cache, %6lld cells, %4d rows: six warps %8.3f ms (%4.1f TFLOPS), eight %8.3f (%4.1f), with splits %8.3f (%4.1f)\n",
                                        heads, i8 ? "int8" : "fp16", (long long) cells, T, t3, fl / t3 / 1e9, t1, fl / t1 / 1e9, ts, fl / ts / 1e9);
                            std::fflush(stdout);
                        }
                    }
            cudaFree(bk); cudaFree(bv); cudaFree(b8.k); cudaFree(b8.v); cudaFree(b8.ks); cudaFree(b8.vs);
            cudaFree(bq); cudaFree(bo); cudaFree(bo2); cudaFree(bs);
        }
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {   // a 2048-row chunk at the end of 4K and 16K caches, fp16 and int8
        for (const int64_t cells : {4096, 16384, 32768}) {
            const int64_t T2 = 2048, pp = cells - T2;
            uint16_t* bk = dev<uint16_t>((size_t) cells * NKV * HD);
            uint16_t* bv = dev<uint16_t>((size_t) cells * NKV * HD);
            float* bq = dev<float>((size_t) T2 * NH * HD);
            float* bo = dev<float>((size_t) T2 * NH * HD);
            basalt::kernels::KvInt8 b8;
            cudaMalloc(&b8.k, (size_t) cells * NKV * HD);
            cudaMalloc(&b8.v, (size_t) cells * NKV * HD);
            cudaMalloc(&b8.ks, (size_t) cells * NKV * HD / 64 * 2);
            cudaMalloc(&b8.vs, (size_t) cells * NKV * HD / 64 * 2);
            cudaMemset(bk, 0x2A, (size_t) cells * NKV * HD * 2);
            cudaMemset(bv, 0x2A, (size_t) cells * NKV * HD * 2);
            cudaMemset(bq, 0x3C, (size_t) T2 * NH * HD * 4);
            cudaMemset(b8.k, 0x11, (size_t) cells * NKV * HD);
            cudaMemset(b8.v, 0x11, (size_t) cells * NKV * HD);
            cudaMemset(b8.ks, 0x20, (size_t) cells * NKV * HD / 64 * 2);
            cudaMemset(b8.vs, 0x20, (size_t) cells * NKV * HD / 64 * 2);
            double fl = 0;
            for (int64_t t = 0; t < T2; ++t) fl += 4.0 * NH * HD * (double) (pp + t + 1);
            // fp16, int8, int8 with scratch for three key splits
            const size_t sf = basalt::kernels::gqa_prompt_split_floats(T2, NH, 3);
            float* bs = dev<float>(sf);
            for (int run = 0; run < 5; ++run) {   // 3, 4: fp16 and int8 on the tensor cores
                const basalt::kernels::KvInt8 kv = (run == 1 || run == 2 || run == 4) ? b8 : basalt::kernels::KvInt8{};
                float* scr = run == 2 ? bs : nullptr;
                basalt::kernels::gqa_set_prompt_wmma(run >= 3 ? 1 : 2);
                basalt::kernels::gqa_prompt_attn(bq, bk, bv, NH, NKV, pp, T2, bo, nullptr, kv, scr, sf);
                cudaEventRecord(a);
                for (int i = 0; i < 5; ++i) basalt::kernels::gqa_prompt_attn(bq, bk, bv, NH, NKV, pp, T2, bo, nullptr, kv, scr, sf);
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                cudaEventElapsedTime(&ms, a, b);
                static const char* what[5] = {"fp16", "int8", "int8 split scratch", "fp16, tensor cores", "int8, tensor cores"};
                std::printf("bench: prompt chunk 2048 rows at %lld cells, %s cache: %.2f ms (%.1f TFLOP/s)\n", (long long) cells,
                            what[run], ms / 5, fl / (ms / 5) / 1e9);
            }
            basalt::kernels::gqa_set_prompt_wmma(0);
            cudaFree(bs);
            cudaFree(bk); cudaFree(bv); cudaFree(bq); cudaFree(bo); cudaFree(b8.k); cudaFree(b8.v); cudaFree(b8.ks); cudaFree(b8.vs);
        }
        {   // decode on the int8 cache (the 27B's) in a 65536-cell capacity, windows of 1, 5, 8 and 16 rows at 4K to
            // 64K cells: the time of one call (attention and merge) and the K/V bytes it reads per microsecond
            const int64_t cap = 65536;
            basalt::kernels::KvInt8 d8;
            cudaMalloc(&d8.k, (size_t) cap * NKV * HD);
            cudaMalloc(&d8.v, (size_t) cap * NKV * HD);
            cudaMalloc(&d8.ks, (size_t) cap * NKV * HD / 64 * 2);
            cudaMalloc(&d8.vs, (size_t) cap * NKV * HD / 64 * 2);
            cudaMemset(d8.k, 0x11, (size_t) cap * NKV * HD);
            cudaMemset(d8.v, 0x11, (size_t) cap * NKV * HD);
            cudaMemset(d8.ks, 0x20, (size_t) cap * NKV * HD / 64 * 2);
            cudaMemset(d8.vs, 0x20, (size_t) cap * NKV * HD / 64 * 2);
            float* dq = dev<float>((size_t) 16 * NH * HD);
            float* dout = dev<float>((size_t) 16 * NH * HD);
            float* dscr = dev<float>(basalt::kernels::gqa_decode_scratch_floats(cap, 16, NH));
            cudaMemset(dq, 0x3C, (size_t) 16 * NH * HD * 4);
            for (const int64_t cells : {4096, 16384, 32768, 65536 - 16}) {
                std::printf("bench: decode int8 cache, %lld cells:", (long long) cells);
                for (const int T : {1, 5, 8, 16}) {
                    const int64_t p0 = cells - T;
                    for (int i = 0; i < 3; ++i)
                        basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, dout, nullptr, nullptr, d8);
                    cudaEventRecord(a);
                    for (int i = 0; i < 20; ++i)
                        basalt::kernels::gqa_decode_attn(dq, nullptr, nullptr, NH, NKV, p0, T, dscr, cap, dout, nullptr, nullptr, d8);
                    cudaEventRecord(b);
                    cudaEventSynchronize(b);
                    cudaEventElapsedTime(&ms, a, b);
                    const double us = 1000.0 * ms / 20, by = (double) cells * NKV * HD * 2 * (1.0 + 2.0 / 64);
                    std::printf("  %d rows %.1f us (%.0f GB/s)", T, us, by / us / 1e3);
                }
                std::printf("\n");
            }
            cudaFree(dq); cudaFree(dout); cudaFree(dscr);
            cudaFree(d8.k); cudaFree(d8.v); cudaFree(d8.ks); cudaFree(d8.vs);
        }
    }
    basalt::kernels::gqa_set_prompt_wmma(0);
    nvfp4_to_int8_checks(fails, argc, argv);
    decode_frozen_checks(fails);
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
