// src/models/mistral5/kernels/gdp_scan_v70.cuh - (Lapilli, V100) gdp_scan_prompt without the TMA that fills the ring of rows.
// Included inside namespace basalt::models::mistral5's anonymous namespace in ops.cu, after gdp_scan_prompt_kernel.
//
// The arithmetic is that kernel's, operation for operation, so a row's bits are its bits: the lanes of a state row, the three shuffle
// steps of the dots, the steps' coupling from gdp_gram's inner products. Only the inputs come another way: each lane reads its own part of
// a row from global memory into registers (a block's warps read the same lines, which the cache holds), the next row's while this one
// runs. Two rows' registers take turns, so nothing is copied from one to the other.
#pragma once

constexpr int kScanV70Warps = 4;   // a block's: 16 value rows of one head

// One row's inputs for a lane: its 16 values of each step's key and of q, the head's record, its value row's v of each step.
template <int N>
struct PromptRowV70 {
    float4 k[N + 1][4];   // the steps' keys, then q
    float4 rec[kScanRec / 4];
    float v[N];
};

template <int N>
__device__ __forceinline__ void prompt_row_load(PromptRowV70<N>& in, const float* __restrict__ cr, const float* __restrict__ rec, int heads,
                                                int h, int v, int part) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int j = 0; j <= N; ++j) {
        const float* p = cr + (j == N ? h * kGdpK : qc + (h * N + j) * kGdpK);
#pragma unroll
        for (int c = 0; c < 4; ++c) in.k[j][c] = *reinterpret_cast<const float4*>(p + (c * 8 + part) * 4);
    }
#pragma unroll
    for (int i = 0; i < kScanRec / 4; ++i) in.rec[i] = *reinterpret_cast<const float4*>(rec + i * 4);
#pragma unroll
    for (int j = 0; j < N; ++j) in.v[j] = cr[qc + kc + (h * N + j) * kGdpV + v];
}

// The state row `s` over one row of the prompt; returns the row's output before its scale.
template <int N>
__device__ __forceinline__ float prompt_row_step(float (&s)[16], const PromptRowV70<N>& in) {
    float sc[kScanRec];
#pragma unroll
    for (int i = 0; i < kScanRec / 4; ++i)
        sc[4 * i] = in.rec[i].x, sc[4 * i + 1] = in.rec[i].y, sc[4 * i + 2] = in.rec[i].z, sc[4 * i + 3] = in.rec[i].w;
    float x[N + 1];
#pragma unroll
    for (int j = 0; j <= N; ++j) {
        float acc = 0.f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float4 k = in.k[j][c];
            acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
        }
        x[j] = acc;
    }
#pragma unroll
    for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
        for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
    const float decay = sc[0];
    float d[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float sk = decay * x[j];
#pragma unroll
        for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
        d[j] = sc[1 + j] * (in.v[j] - sk);
    }
    float o = decay * x[N];
#pragma unroll
    for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float4 k = in.k[j][c];
            a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
        }
        s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
    }
    return o;
}

template <int N, int Warps>
__global__ void __launch_bounds__(Warps * 32)
gdp_scan_prompt_v70_kernel(const float* __restrict__ conv, int64_t ld, const float* __restrict__ ab, int64_t ld_ab, const float* state,
                           float* state_out, int rows, int heads, float* __restrict__ out) {
    constexpr int kBlkRows = Warps * kScanRowsWarp;
    const int lane = threadIdx.x & 31, part = lane & 7;
    const int h = blockIdx.x / (kGdpV / kBlkRows);
    const int v = blockIdx.x % (kGdpV / kBlkRows) * kBlkRows + (threadIdx.x >> 5) * kScanRowsWarp + (lane >> 3);
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    const float* rec = ab + heads * (1 + N) + h * kScanRec;
    const auto put = [&](int r, float o) {
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
    };
    PromptRowV70<N> even, odd;
    prompt_row_load<N>(even, conv, rec, heads, h, v, part);
    for (int r = 0; r < rows; r += 2) {
        if (r + 1 < rows) prompt_row_load<N>(odd, conv + (size_t) (r + 1) * ld, rec + (size_t) (r + 1) * ld_ab, heads, h, v, part);
        put(r, prompt_row_step<N>(s, even));
        if (r + 1 >= rows) break;
        if (r + 2 < rows) prompt_row_load<N>(even, conv + (size_t) (r + 2) * ld, rec + (size_t) (r + 2) * ld_ab, heads, h, v, part);
        put(r + 1, prompt_row_step<N>(s, odd));
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

/// gdp_scan_prompt on a V100; false on another card, with nothing launched.
bool gdp_scan_prompt_v70(const float* conv, int64_t ld, const float* ab, int64_t ld_ab, const float* state, float* state_out, int rows,
                         const GdpShape& s, float* out, void* stream) {
    if (!basalt::volta::card()) return false;
    const auto launch = [&](auto kernel) {
        const unsigned blocks = (unsigned) (s.heads * (kGdpV / (kScanV70Warps * kScanRowsWarp)));
        kernel<<<blocks, kScanV70Warps * 32, 0, (cudaStream_t) stream>>>(conv, ld, ab, ld_ab, state, state_out, rows, s.heads, out);
    };
    switch (s.n) {
    case 1: launch(gdp_scan_prompt_v70_kernel<1, kScanV70Warps>); break;
    case 2: launch(gdp_scan_prompt_v70_kernel<2, kScanV70Warps>); break;
    case 3: launch(gdp_scan_prompt_v70_kernel<3, kScanV70Warps>); break;
    case 4: launch(gdp_scan_prompt_v70_kernel<4, kScanV70Warps>); break;
    default: basalt::throw_runtime("mistral5 gdp_scan_prompt: 1 to 4 Householder steps");
    }
    check("gdp_scan_prompt");
    return true;
}
