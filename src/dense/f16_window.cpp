// src/dense/f16_window.cpp - (Lapilli, V100) see f16_window.hpp.
#include "f16_window.hpp"

#include "basalt/kernels/decode_f16.hpp"
#include "basalt/kernels/dense_mmvq.hpp"
#include "basalt/log.hpp"
#include "internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdlib>
#include <vector>

namespace basalt::dense {

namespace {

// Each handle's workspace.  With it cuBLAS allocates nothing at a call, so none of a captured graph's nodes is an allocation.
constexpr size_t kWorkspace = 16ull << 20;
// cuBLAS picks the tensor-core kernel by shape
constexpr cublasGemmAlgo_t kAlgo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;

size_t aligned(size_t n) { return (n + 255) & ~(size_t) 255; }

}  // namespace

struct F16Window {
    // [0] the window's stream, [1] ffn_side (null without that stream): the two run at once, so each has its own workspace
    cublasHandle_t blas[2] = {};
    uint8_t* mem = nullptr;   // alpha 1 and beta 0 (device pointers), the workspaces, then the copies
    const float *one = nullptr, *zero = nullptr;
    ~F16Window() {
        for (cublasHandle_t h : blas)
            if (h) cublasDestroy(h);
        if (mem) cudaFree(mem);
    }

    cublasStatus_t product(int side, const uint16_t* w, int64_t rows, int64_t cols, const float* scale, const uint16_t* x, float* y,
                           int T, cudaStream_t s) const {
        cublasHandle_t h = blas[side];
        if (const cublasStatus_t st = cublasSetStream(h, s); st != CUBLAS_STATUS_SUCCESS) return st;
        // column major: Y^T [rows][T] = W [rows][cols] . X^T [cols][T]
        return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) rows, T, (int) cols, scale ? scale : one, w, CUDA_R_16F, (int) cols, x,
                            CUDA_R_16F, (int) cols, zero, y, CUDA_R_32F, (int) rows, CUBLAS_COMPUTE_32F, kAlgo);
    }
};

void F16WindowDeleter::operator()(F16Window* p) const { delete p; }

bool f16_window_load(Model& m, uint64_t room, std::string& err) {
    if (m.f16) return true;
    if (fp4_hardware()) {
        err = m.o.arch + ": --fp16-weights is for cards without FP4 tensor cores";
        return false;
    }
    // the matrices decode windows read, as w and wd hold them: the same weights copied once
    struct Copy {
        const void* w;
        int64_t rows, cols;
        size_t at;
        std::vector<Linear*> users;
    };
    std::vector<Copy> copies;
    const int sides = m.ffn_side != nullptr ? 2 : 1;
    size_t bytes = 256 + (size_t) sides * kWorkspace;
    auto add = [&](Linear& l) {
        if (l.w == nullptr || l.type != kTypeQ8_0 || l.row_scales != nullptr || l.rows <= 0) return;
        for (Copy& c : copies)
            if (c.w == l.w && c.rows == l.rows && c.cols == l.cols) {
                c.users.push_back(&l);
                return;
            }
        copies.push_back({l.w, l.rows, l.cols, bytes, {&l}});
        bytes += aligned((size_t) l.rows * (size_t) l.cols * 2);
    };
    for (Weights* w : {&m.w, &m.wd}) {
        for (Layer& L : w->layers)
            for (Linear* l : {&L.qkv, &L.z, &L.out, &L.q, &L.k, &L.v, &L.o, &L.gate, &L.up, &L.down}) add(*l);
        add(w->head);
    }
    const double mib = (double) bytes / 1048576.0;
    const std::string wanted = m.o.arch + ": --fp16-weights takes " + std::to_string(bytes >> 20) + " MiB";
    if (m.split || m.lb != 0 || m.le != m.g.n_layers) {
        err = m.o.arch + ": --fp16-weights needs every layer on one card";
        return false;
    }
    if (copies.empty()) {
        err = m.o.arch + ": --fp16-weights: the pack has no Q8_0 matrices";
        return false;
    }
    if (bytes > room) {
        err = wanted + ", the card has " + std::to_string(room >> 20) + " MiB to spare; lower --max-context or leave it out";
        return false;
    }
    F16WindowPtr f(new F16Window());
    if (cudaMalloc(&f->mem, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        f->mem = nullptr;
        err = wanted + ": allocating them failed";
        return false;
    }
    f->one = (const float*) f->mem;
    f->zero = f->one + 1;
    const float constants[2] = {1.0f, 0.0f};
    bool ok = cudaMemcpy(f->mem, constants, sizeof constants, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int i = 0; ok && i < sides; ++i)
        ok = cublasCreate(&f->blas[i]) == CUBLAS_STATUS_SUCCESS &&
             cublasSetWorkspace(f->blas[i], f->mem + 256 + (size_t) i * kWorkspace, kWorkspace) == CUBLAS_STATUS_SUCCESS &&
             cublasSetPointerMode(f->blas[i], CUBLAS_POINTER_MODE_DEVICE) == CUBLAS_STATUS_SUCCESS;
    int64_t most_rows = 0, most_cols = 0;
    for (const Copy& c : copies) {
        if (!ok) break;
        kernels::decode_f16(kTypeQ8_0, c.w, c.rows * c.cols, (uint16_t*) (f->mem + c.at), nullptr);
        most_rows = std::max(most_rows, c.rows);
        most_cols = std::max(most_cols, c.cols);
    }
    // every matrix once on every handle, outside a capture: cuBLAS has its kernels loaded and reports a product it cannot run
    void* tmp = nullptr;
    const size_t x_bytes = aligned((size_t) kWindow * (size_t) most_cols * 2);
    const size_t tmp_bytes = x_bytes + (size_t) kWindow * (size_t) most_rows * 4;
    ok = ok && cudaMalloc(&tmp, tmp_bytes) == cudaSuccess && cudaMemset(tmp, 0, tmp_bytes) == cudaSuccess &&
         cudaDeviceSynchronize() == cudaSuccess;
    for (int i = 0; ok && i < sides; ++i)
        for (const Copy& c : copies) {
            ok = ok && f->product(i, (const uint16_t*) (f->mem + c.at), c.rows, c.cols, nullptr, (const uint16_t*) tmp,
                                  (float*) ((uint8_t*) tmp + x_bytes), kWindow, i == 1 ? m.ffn_side : nullptr) == CUBLAS_STATUS_SUCCESS;
        }
    ok = cudaDeviceSynchronize() == cudaSuccess && ok;
    if (tmp) cudaFree(tmp);
    if (!ok) {
        (void) cudaGetLastError();
        err = wanted + ": readying their cuBLAS products failed";
        return false;
    }
    for (const Copy& c : copies)
        for (Linear* l : c.users) l->f16 = (const uint16_t*) (f->mem + c.at);
    m.f16 = std::move(f);
    basalt::log::info("basalt dense", "--fp16-weights: %zu matrices in FP16 on the tensor cores, %.0f MiB", copies.size(), mib);
    return true;
}

bool f16_window_rows(const Model& m, int) { return m.f16 != nullptr; }

void f16_product(Model& m, const Linear& l, const uint16_t* x16, float* y, int T, cudaStream_t s) {
    const int side = m.ffn_side != nullptr && s == m.ffn_side ? 1 : 0;
    const cublasStatus_t st = m.f16->product(side, l.f16, l.rows, l.cols, l.scale, x16, y, T, s);
    if (st != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt dense", "FP16 window product: cublasGemmEx %lld x %d x %lld failed: status %d", (long long) l.rows,
                           T, (long long) l.cols, (int) st);
        std::exit(1);
    }
}

}  // namespace basalt::dense
