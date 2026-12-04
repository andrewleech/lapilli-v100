// src/kernels/head_index_build.cpp - see include/basalt/kernels/head_index_build.hpp.
#include "basalt/kernels/head_index_build.hpp"

#include "basalt/kernels/decode_f16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int64_t kPerCluster = 64;   // rows a cluster has, about
constexpr int kRounds = 6;            // of k-means
constexpr int64_t kSlice = 4096;      // head rows an assignment product takes

size_t q8_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 32) * 34; }
size_t nvfp4_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 64) * 36; }
size_t round_up(size_t n) { return (n + 255) / 256 * 256; }

int64_t clusters(int64_t rows) { return (rows / kPerCluster + 63) / 64 * 64; }
// the most tiles: one part-full a cluster besides the full ones
int64_t most_blocks(int64_t rows) { return (rows / kHeadTile + clusters(rows) + kHeadSlots - 1) / kHeadSlots; }

struct Device {   // device scratch, freed with it
    void* p = nullptr;
    bool get(size_t n) { return cudaMalloc(&p, n) == cudaSuccess; }
    ~Device() {
        if (p) cudaFree(p);
    }
    template<class T> T* as() const { return static_cast<T*>(p); }
};
struct Blas {
    cublasHandle_t h = nullptr;
    ~Blas() {
        if (h) cublasDestroy(h);
    }
};

// the rows by cluster (counting sort: a cluster's rows by id)
void by_cluster(const std::vector<int32_t>& of, int64_t k, std::vector<int32_t>& order, std::vector<int32_t>& off) {
    off.assign((size_t) k + 1, 0);
    for (int32_t c : of) ++off[(size_t) c + 1];
    for (size_t c = 0; c < (size_t) k; ++c) off[c + 1] += off[c];
    order.resize(of.size());
    std::vector<int32_t> at(off.begin(), off.end() - 1);
    for (size_t r = 0; r < of.size(); ++r) order[(size_t) at[(size_t) of[r]]++] = (int32_t) r;
}

}  // namespace

bool head_index_fits(int64_t rows, int64_t cols) {
    return rows >= 16384 && rows <= (int64_t) 1 << 20 && head_index_cols(cols) && most_blocks(rows) <= kHeadMaxBlocks;
}

size_t head_index_bytes(int64_t rows, int64_t cols) {
    const int64_t slots = most_blocks(rows) * kHeadSlots;
    return round_up(nvfp4_bytes(slots, cols)) + round_up((size_t) slots * kHeadTile * 4) + round_up((size_t) most_blocks(rows) * 16) + 256;
}

bool build_head_index(const void* head, int64_t rows, int64_t cols, void* mem, HeadIndex& ix, std::string& why, int recent) {
    const int64_t k = clusters(rows);
    Device inv, cent, slice, y, of_d, order_d, off_d;
    Blas blas;
    if (!inv.get((size_t) rows * 4) || !cent.get((size_t) (k * cols) * 2) || !slice.get((size_t) (kSlice * cols) * 2) ||
        !y.get((size_t) (kSlice * k) * 4) || !of_d.get((size_t) rows * 4) || !order_d.get((size_t) (rows + k) * 4) ||
        !off_d.get((size_t) (most_blocks(rows) * kHeadSlots + 1) * 4)) {
        (void) cudaGetLastError();
        why = "no room for its scratch";
        return false;
    }
    if (cublasCreate(&blas.h) != CUBLAS_STATUS_SUCCESS) {
        (void) cudaGetLastError();
        why = "no cuBLAS handle";
        return false;
    }
    const auto up = [&](void* d, const std::vector<int32_t>& v) {
        return cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    head_inv_norms(head, rows, cols, inv.as<float>(), nullptr);
    // the first centres: rows evenly spread over the ids
    std::vector<int32_t> of((size_t) rows), order((size_t) k), off((size_t) k + 1);
    for (int64_t c = 0; c < k; ++c) {
        order[(size_t) c] = (int32_t) ((2 * c + 1) * rows / (2 * k));
        off[(size_t) c] = (int32_t) c;
    }
    off[(size_t) k] = (int32_t) k;
    bool ok = up(order_d.p, order) && up(off_d.p, off);
    head_unit_means(head, cols, inv.as<float>(), order_d.as<int32_t>(), off_d.as<int32_t>(), (int) k, cent.as<uint16_t>(), nullptr);
    const float one = 1.0f, zero = 0.0f;
    const size_t row_bytes = q8_bytes(1, cols);
    for (int round = 0; ok; ++round) {
        // every row to the centre its direction is nearest to (the row's own length does not change the choice)
        for (int64_t r0 = 0; ok && r0 < rows; r0 += kSlice) {
            const int64_t n = std::min(kSlice, rows - r0);
            decode_f16(kTypeQ8_0, (const uint8_t*) head + (size_t) r0 * row_bytes, n * cols, slice.as<uint16_t>(), nullptr);
            ok = cublasGemmEx(blas.h, CUBLAS_OP_T, CUBLAS_OP_N, (int) k, (int) n, (int) cols, &one, cent.p, CUDA_R_16F, (int) cols,
                              slice.p, CUDA_R_16F, (int) cols, &zero, y.p, CUDA_R_32F, (int) k, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
            if (ok) head_argmax(y.as<float>(), (int) n, (int) k, of_d.as<int32_t>() + r0, nullptr);
        }
        ok = ok && cudaMemcpy(of.data(), of_d.p, (size_t) rows * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!ok) break;
        by_cluster(of, k, order, off);
        if (round == kRounds) break;
        // the centres anew; a cluster no row chose starts over from one row (a fixed draw)
        std::vector<int32_t> o2, f2((size_t) k + 1, 0);
        o2.reserve((size_t) (rows + k));
        for (int64_t c = 0; c < k; ++c) {
            const int32_t a = off[(size_t) c], b = off[(size_t) c + 1];
            if (a == b) o2.push_back((int32_t) (((uint64_t) (c + 1) * 2654435761u + (uint64_t) round * 40503u) % (uint64_t) rows));
            else o2.insert(o2.end(), order.begin() + a, order.begin() + b);
            f2[(size_t) c + 1] = (int32_t) o2.size();
        }
        ok = up(order_d.p, o2) && up(off_d.p, f2);
        head_unit_means(head, cols, inv.as<float>(), order_d.as<int32_t>(), off_d.as<int32_t>(), (int) k, cent.as<uint16_t>(), nullptr);
    }
    if (!ok || cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        why = "its k-means failed";
        return false;
    }
    // the tiles of the rows no block always scores (a cluster's rows by id, so the first ids come first in it), dealt to the
    // blocks in cluster order; fewer blocks always score fewer rows
    std::vector<std::pair<int32_t, int32_t>> tiles;   // the rows order[first .. first + second)
    int64_t hot = most_blocks(rows) * kHeadHot - recent, blocks = 0;
    for (;;) {
        tiles.clear();
        for (int64_t c = 0; c < k; ++c) {
            int32_t a = off[(size_t) c];
            while (a < off[(size_t) c + 1] && order[(size_t) a] < hot) ++a;
            for (; a < off[(size_t) c + 1]; a += kHeadTile) tiles.emplace_back(a, std::min<int32_t>(kHeadTile, off[(size_t) c + 1] - a));
        }
        blocks = ((int64_t) tiles.size() + kHeadSlots - 1) / kHeadSlots;
        if (blocks * kHeadHot >= hot + recent) break;
        hot = blocks * kHeadHot - recent;
        if (hot < 0) {
            why = "too few rows";
            return false;
        }
    }
    const int64_t nt = (int64_t) tiles.size(), slots = blocks * kHeadSlots;
    if (blocks > most_blocks(rows) || blocks > kHeadMaxBlocks) {
        why = std::to_string(nt) + " tiles, too many";
        return false;
    }
    std::vector<int32_t> ids((size_t) (slots * kHeadTile), -1), mo, mf((size_t) slots + 1, 0);
    std::vector<int32_t> tile_at((size_t) slots, -1);
    for (int64_t t = 0; t < nt; ++t) tile_at[(size_t) ((t % blocks) * kHeadSlots + t / blocks)] = (int32_t) t;
    mo.reserve((size_t) rows);
    for (int64_t s = 0; s < slots; ++s) {
        if (const int32_t t = tile_at[(size_t) s]; t >= 0)
            for (int32_t j = 0; j < tiles[(size_t) t].second; ++j) {
                const int32_t id = order[(size_t) (tiles[(size_t) t].first + j)];
                ids[(size_t) (s * kHeadTile + j)] = id;
                mo.push_back(id);
            }
        mf[(size_t) s + 1] = (int32_t) mo.size();
    }
    uint8_t* at = (uint8_t*) mem;
    uint8_t* centres = at;
    at += round_up(nvfp4_bytes(most_blocks(rows) * kHeadSlots, cols));
    int32_t* ids_d = (int32_t*) at;
    at += round_up((size_t) (most_blocks(rows) * kHeadSlots) * kHeadTile * 4);
    float* part = (float*) at;
    at += round_up((size_t) most_blocks(rows) * 16);
    uint32_t* ticket = (uint32_t*) at;
    Device q8, planes, scale;
    if (!q8.get(q8_bytes(slots, cols)) || !planes.get(nvfp4_bytes(slots, cols)) || !scale.get(16)) {
        (void) cudaGetLastError();
        why = "no room for its centres' scratch";
        return false;
    }
    ok = up(order_d.p, mo) && up(off_d.p, mf) && up(ids_d, ids) && cudaMemset(ticket, 0, 4) == cudaSuccess;
    head_means_q8(head, cols, order_d.as<int32_t>(), off_d.as<int32_t>(), (int) slots, q8.p, nullptr);
    nvfp4p::from_q8(q8.p, slots, cols, planes.p, scale.as<float>(), nullptr);
    nvfp4p::to_blocks(planes.p, slots, cols, centres, nullptr);
    if (!ok || cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        why = "laying out its tiles failed";
        return false;
    }
    ix.head = head;
    ix.centres = centres;
    ix.ids = ids_d;
    ix.part = part;
    ix.ticket = ticket;
    ix.blocks = (int) blocks;
    ix.cols = (int) cols;
    ix.hot = (int) hot;
    return true;
}

}  // namespace basalt::kernels
