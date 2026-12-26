// src/kernels/cuda/gdn_commit.cu - the plain GDN commit: see include/basalt/kernels/gdn_window.hpp.
#include "basalt/kernels/gdn_commit.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

using namespace gdn_dev;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    gdn_conv_commit_n(hist, qkv, C, *n_keep, blockIdx.x * blockDim.x + threadIdx.x);
}

template <int MAXT>
__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_pipe_kernel(GdnCommitLayers a, int conv_blocks) {
    const int n = min(*a.n_keep, MAXT);
    if (n <= 0) return;
    commit_layers_body<MAXT>(a, n, conv_blocks);
}

// gdn_commit_layers_pipe_kernel on a grid (blocks, sessions).
template <int MAXT>
__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_rows_kernel(GdnCommitLayers a,
                                                                         const GdnCommitRow* __restrict__ rows,
                                                                         int conv_blocks) {
    const GdnCommitRow r = rows[blockIdx.y];
    const int n = min(r.n_keep, MAXT);
    if (n <= 0) return;
    a.state = r.state;
    a.h = r.h;
    a.qkv = r.qkv;
    a.gate = r.gate;
    a.beta = r.beta;
    a.conv_only = r.conv_only;
    commit_layers_body<MAXT>(a, n, conv_blocks);
}

// The conv histories alone, grid (blocks, sessions): each thread takes up to kConvLanes (layer, channel) pairs, all
// their loads in flight before the first store.
constexpr int kConvThreads = 256, kConvLanes = 4;
__global__ void __launch_bounds__(kConvThreads) gdn_conv_commit_rows_kernel(GdnCommitLayers a,
                                                                            const GdnCommitRow* __restrict__ rows) {
    const GdnCommitRow r = rows[blockIdx.y];
    const int n = r.n_keep;
    if (n <= 0) return;
    const int total = a.n_layers * a.C;
    const int first = (int) blockIdx.x * kConvThreads * kConvLanes + (int) threadIdx.x;
    float* hist[kConvLanes];
    float seq[kConvLanes][3];
#pragma unroll
    for (int k = 0; k < kConvLanes; ++k) {
        const int i = first + k * kConvThreads;
        hist[k] = nullptr;
        if (i >= total) continue;
        const int l = i / a.C, c = i - l * a.C;
        hist[k] = r.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S + (size_t) c * 3;
        const float* qkv = r.qkv + (size_t) l * a.h_stride;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int src = n + j;   // as gdn_conv_commit_n
            seq[k][j] = src < 3 ? hist[k][src] : qkv[(size_t) (src - 3) * a.C + c];
        }
    }
#pragma unroll
    for (int k = 0; k < kConvLanes; ++k) {
        if (hist[k] == nullptr) continue;
        hist[k][0] = seq[k][0];
        hist[k][1] = seq[k][1];
        hist[k][2] = seq[k][2];
    }
}

}  // namespace

void gdn_commit_layers(const GdnCommitLayers& a, void* stream, int blocks, int max_n) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1)), block(32, RG);
    // three sizes only: the rows a solo verifier can keep, the segmented kernels' rows, and a wide window's
    if (max_n <= 8) gdn_commit_layers_pipe_kernel<8><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    else if (max_n <= kSegMaxT) gdn_commit_layers_pipe_kernel<kSegMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    else gdn_commit_layers_pipe_kernel<kRecBlockRows><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers");
}

void gdn_commit_layers_rows(const GdnCommitLayers& a, const GdnCommitRow* rows, int n_rows, void* stream, int blocks,
                            int max_n) {
    if (a.n_layers <= 0 || n_rows <= 0) return;
    if (a.conv_only != 0) {
        constexpr int per_block = kConvThreads * kConvLanes;
        const dim3 grid((unsigned) ((a.n_layers * a.C + per_block - 1) / per_block), (unsigned) n_rows);
        gdn_conv_commit_rows_kernel<<<grid, kConvThreads, 0, (cudaStream_t) stream>>>(a, rows);
        check("gdn_conv_commit_rows");
        return;
    }
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1), (unsigned) n_rows), block(32, RG);
    if (max_n <= 8) gdn_commit_layers_rows_kernel<8><<<grid, block, 0, (cudaStream_t) stream>>>(a, rows, conv_blocks);
    else gdn_commit_layers_rows_kernel<kDecMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(a, rows, conv_blocks);
    check("gdn_commit_layers_rows");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

}  // namespace basalt::kernels
