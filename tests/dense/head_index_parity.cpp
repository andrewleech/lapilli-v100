// tests/dense/head_index_parity.cpp - (Lapilli, V100) the drafter's pick through the index of a Q8_0 head
// (kernels/head_index.hpp) against the index searched on the host:
//   - the build deals every row of the head but the first ones, which every pick scores, to exactly one tile;
//   - a pick is, bit for bit, the best row (ties to the lower id) of the tiles the search keeps: each block's best tiles (head_index_top)
//     by the scores dense_mmvq gives their NVFP4 centres, their rows and the head's first ones by the scores dense_mmvq gives the
//     Q8_0 head; its log probability is that row's among the rows scored; a second search of the same row gives the same four floats;
//   - with the latest tokens (a head of 1,024 columns: every row searched leaves the whole head's best row as the conversation's
//     next token): the list and its bits on the device are the host's, the picks score it and their tiles leave it out;
//   - the share of rows whose pick is the whole head's best row, and the time of a pick against the whole head's product.
// Without arguments: a made-up head of 65,536 x 2,048 (rows around 1,024 directions), 256 rows to search (`- COLS`: of that
// width).  With them: a head's Q8_0 blocks and rows to search, as raw files:
//   head_index_parity HEAD.bin COLS ROWS.bin FLOATS_A_ROW [MOST ROWS]
// Exit 1 on a difference, 77 without a GPU.
#include "basalt/kernels/dense_mmvq.hpp"
#include "basalt/kernels/head_index_build.hpp"
#include "basalt/kernels/head_recent.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

uint16_t half_bits(float v) {   // positive, normal or zero
    if (v <= 0.0f) return 0;
    int e = 0;
    const float m = std::frexp(v, &e);              // v = m 2^e, m in [0.5, 1)
    int ex = e - 1 + 15, f = (int) std::lrint((m * 2.0f - 1.0f) * 1024.0f);
    if (f == 1024) { f = 0; ++ex; }
    if (ex <= 0) return 0;
    return (uint16_t) ((ex << 10) | f);
}
float half_float(uint16_t h) {
    const int e = (h >> 10) & 31, f = h & 1023;
    return e == 0 ? std::ldexp((float) f, -24) : std::ldexp(1.0f + (float) f / 1024.0f, e - 15);
}

template<class T> T* device(size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::printf("no room\n");
        std::exit(1);
    }
    return (T*) p;
}

std::vector<uint8_t> read_file(const char* path, size_t most = 0) {
    std::vector<uint8_t> v;
    if (std::FILE* f = std::fopen(path, "rb")) {
        std::vector<uint8_t> buf(1 << 22);
        for (size_t n; (n = std::fread(buf.data(), 1, buf.size(), f)) > 0 && (most == 0 || v.size() < most);)
            v.insert(v.end(), buf.begin(), buf.begin() + (long) n);
        std::fclose(f);
    }
    if (most > 0 && v.size() > most) v.resize(most);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("no GPU\n"); return 77; }
    const int H = argc > 2 ? std::atoi(argv[2]) : 2048;
    const size_t rb = (size_t) H / 32 * 34;
    std::vector<uint8_t> head;
    std::vector<float> q;
    std::vector<float> chance;
    int64_t V = 0, nq = 0;
    if (argc > 4) {
        head = read_file(argv[1]);
        V = (int64_t) (head.size() / rb);
        const size_t fl = (size_t) std::atoi(argv[4]);
        const size_t most = argc > 5 ? (size_t) std::atoll(argv[5]) : 4000;
        const std::vector<uint8_t> raw = read_file(argv[3]);
        const int64_t have = (int64_t) (raw.size() / (fl * 4));
        nq = std::min<int64_t>(have, (int64_t) most);
        for (int64_t i = 0; i < nq; ++i) {   // spread over the file
            const float* r = (const float*) raw.data() + (size_t) (i * have / nq) * fl;
            q.insert(q.end(), r, r + H);
            chance.push_back(fl >= (size_t) H + 4 ? std::exp(r[H + 3]) : 1.0f);
        }
    } else {
        std::mt19937 rng(5);
        std::normal_distribution<float> g(0.0f, 1.0f);
        V = 65536;
        nq = 256;
        const int nc = 1024;
        std::vector<float> centre((size_t) nc * H), f((size_t) V * H);
        for (float& x : centre) x = g(rng);
        head.resize((size_t) V * rb);
        for (int64_t r = 0; r < V; ++r) {
            const float* c = centre.data() + (size_t) (rng() % nc) * H;
            const float len = 0.5f + 0.5f * (float) (rng() % 1000) / 1000.0f;
            for (int j = 0; j < H; ++j) f[(size_t) (r * H + j)] = len * 0.02f * (c[j] + 0.7f * g(rng));
            for (int b = 0; b < H / 32; ++b) {
                const float* x = f.data() + (size_t) (r * H + b * 32);
                uint8_t* p = head.data() + (size_t) r * rb + (size_t) b * 34;
                float a = 0.0f;
                for (int j = 0; j < 32; ++j) a = std::max(a, std::fabs(x[j]));
                const float d = a / 127.0f;
                const uint16_t h = half_bits(d);
                std::memcpy(p, &h, 2);
                for (int j = 0; j < 32; ++j)
                    ((int8_t*) p)[2 + j] = (int8_t) std::max(-127.0f, std::min(127.0f, std::nearbyint(d > 0 ? x[j] / d : 0.0f)));
            }
        }
        for (int64_t i = 0; i < nq; ++i) {
            const float* r = f.data() + (size_t) (rng() % (uint64_t) V) * H;
            for (int j = 0; j < H; ++j) q.push_back(40.0f * r[j] + 0.5f * g(rng));
            chance.push_back(1.0f);
        }
    }
    if (!k::head_index_fits(V, H)) { std::printf("a head of %lld x %d has no index\n", (long long) V, H); return 1; }
    uint8_t* hd = device<uint8_t>(head.size());
    cudaMemcpy(hd, head.data(), head.size(), cudaMemcpyHostToDevice);
    uint8_t* mem = device<uint8_t>(k::head_index_bytes(V, H));
    k::HeadIndex ix;
    std::string why;
    const auto t0 = std::chrono::steady_clock::now();
    const bool with_recent = H == 1024;
    if (!k::build_head_index(hd, V, H, mem, ix, why, with_recent ? k::kHeadRecent : 0)) { std::printf("BUILD FAILED: %s\n", why.c_str()); return 1; }
    const double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    k::HeadRecent recent;
    std::vector<int32_t> list((size_t) k::kHeadRecent, -1);   // the list as the host keeps it
    std::vector<uint8_t> in_list((size_t) V, 0);
    size_t list_next = 0;
    if (with_recent && !recent.init(device<uint8_t>(k::HeadRecent::bytes(V)), V, ix)) { std::printf("the latest tokens' list failed\n"); return 1; }
    const int slots = ix.blocks * k::kHeadSlots;
    std::vector<int32_t> ids((size_t) slots * k::kHeadTile);
    cudaMemcpy(ids.data(), ix.ids, ids.size() * 4, cudaMemcpyDeviceToHost);
    int bad = 0, tiles = 0;
    std::vector<int> seen((size_t) V, 0);
    for (int s = 0; s < slots; ++s) {
        tiles += ids[(size_t) s * k::kHeadTile] >= 0;
        for (int j = 0; j < k::kHeadTile; ++j)
            if (const int32_t id = ids[(size_t) s * k::kHeadTile + (size_t) j]; id >= 0) {
                if (id >= V) ++bad;
                else ++seen[(size_t) id];
            }
    }
    for (int64_t r = 0; r < V; ++r) bad += seen[(size_t) r] != (r < ix.hot ? 0 : 1);
    std::printf("%lld x %d: %d tiles in %d blocks (%.1f rows a tile), the first %d rows always, %.1f MiB, built in %.2f s, %s\n", (long long) V, H, tiles, ix.blocks,
                (double) (V - ix.hot) / tiles, ix.hot, (double) k::head_index_bytes(V, H) / 1048576.0, build_s,
                bad ? "ROWS MISSING OR TWICE" : "every other row in one tile");

    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    float* x = device<float>((size_t) H);
    uint8_t* xq = device<uint8_t>(k::dense_q8_bytes(H, 1));
    float* yc = device<float>((size_t) slots);
    float* yh = device<float>((size_t) V);
    float* out = device<float>(8);
    float* host = nullptr;   // a mapped host row: the second pick's
    if (cudaHostAlloc((void**) &host, 16, cudaHostAllocMapped) != cudaSuccess) return 1;
    std::vector<float> sc((size_t) slots), sh((size_t) V);
    int64_t hit = 0;
    const float edges[] = {0.3f, 0.5f, 0.7f, 0.8f, 0.9f, 0.95f, 0.98f, 0.995f};
    int64_t bin_n[9] = {}, bin_hit[9] = {}, chance_n[9] = {};
    double chance_over[9] = {};
    std::map<int32_t, int> missed;
    double w_hit = 0, w_all = 0, scored = 0;
    int differ = 0;
    for (int64_t i = 0; i < nq; ++i) {
        cudaMemcpy(x, q.data() + (size_t) (i * H), (size_t) H * 4, cudaMemcpyHostToDevice);
        k::dense_quantize_q8(x, 1, H, xq, st);
        k::dense_mmvq(40, ix.centres, xq, yc, H, slots, 1, st);
        k::dense_mmvq(8, hd, xq, yh, H, (int) V, 1, st);
        if (with_recent) recent.flush(st);
        k::head_index_pick(ix, xq, out, nullptr, st);
        k::head_index_pick(ix, xq, out + 4, host, st);
        cudaStreamSynchronize(st);
        float o[8];
        cudaMemcpy(o, out, sizeof o, cudaMemcpyDeviceToHost);
        cudaMemcpy(sc.data(), yc, (size_t) slots * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(sh.data(), yh, (size_t) V * 4, cudaMemcpyDeviceToHost);
        // the search on the host
        int best = -1;
        std::vector<int32_t> rows;
        for (int b = 0; b < ix.blocks; ++b) {
            std::vector<int> in;
            for (int s = b * k::kHeadSlots; s < (b + 1) * k::kHeadSlots; ++s)
                if (ids[(size_t) s * k::kHeadTile] >= 0) in.push_back(s);
            std::stable_sort(in.begin(), in.end(), [&](int a, int c) { return sc[(size_t) a] > sc[(size_t) c]; });
            for (size_t t = 0; t < in.size() && t < (size_t) k::head_index_top(H); ++t)
                for (int j = 0; j < k::kHeadTile; ++j)
                    if (const int32_t id = ids[(size_t) in[t] * k::kHeadTile + (size_t) j]; id >= 0 && !in_list[(size_t) id]) {
                        rows.push_back(id);
                        if (best < 0 || sh[(size_t) id] > sh[(size_t) best] || (sh[(size_t) id] == sh[(size_t) best] && id < best)) best = id;
                    }
        }
        std::vector<int32_t> always((size_t) ix.hot);
        for (int32_t id = 0; id < ix.hot; ++id) always[(size_t) id] = id;
        for (int32_t id : list)
            if (id >= 0) always.push_back(id);
        for (int32_t id : always) {
            rows.push_back(id);
            if (best < 0 || sh[(size_t) id] > sh[(size_t) best] || (sh[(size_t) id] == sh[(size_t) best] && id < best)) best = id;
        }
        if (with_recent && i % 64 == 0) {   // the list and its bits on the device
            std::vector<int32_t> l(list.size());
            std::vector<uint32_t> bits((size_t) (V + 31) / 32);
            cudaMemcpy(l.data(), ix.recent, l.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(bits.data(), ix.recent_bits, bits.size() * 4, cudaMemcpyDeviceToHost);
            bool ok = l == list;
            for (int64_t r = 0; r < V; ++r) ok = ok && (int) (bits[(size_t) (r >> 5)] >> (r & 31) & 1u) == (int) in_list[(size_t) r];
            if (!ok && ++differ <= 5) std::printf("row %lld: the latest tokens on the device are not the host's\n", (long long) i);
        }
        double sum = 0;
        for (int32_t id : rows) sum += std::exp((double) sh[(size_t) id] - (double) sh[(size_t) best]);
        scored += (double) rows.size();
        int32_t got = 0;
        std::memcpy(&got, o + 2, 4);
        const bool same = got == best && std::fabs(o[0] + std::log(sum)) < 2e-3 && o[3] == o[0] &&
                          std::fabs(o[1] - ((double) sh[(size_t) best] + std::log(sum))) < 4e-3 && std::memcmp(o, o + 4, 16) == 0 &&
                          std::memcmp(o, host, 16) == 0;
        if (!same && ++differ <= 5)
            std::printf("row %lld: pick %d (%.5f, %.5f), host %d (%.5f, %.5f)\n", (long long) i, got, o[0], o[1], best, -std::log(sum),
                        (double) sh[(size_t) best] + std::log(sum));
        if (i % 8 == 0) {   // the pick's chance among the rows scored against its chance among all of them
            double all = 0;
            for (int64_t r = 0; r < V; ++r) all += std::exp((double) sh[(size_t) r] - (double) sh[(size_t) got]);
            const double pf = 1.0 / all, pi = std::exp((double) o[0]);
            int bin = 0;
            while (bin < 8 && pf >= edges[bin]) ++bin;
            ++chance_n[bin];
            chance_over[bin] += pi - pf;
        }
        const bool right = std::max_element(sh.begin(), sh.end()) - sh.begin() == got;
        hit += right;
        if (with_recent) {   // the conversation's next token, and sometimes many at once (a prompt)
            std::vector<int32_t> used{(int32_t) (std::max_element(sh.begin(), sh.end()) - sh.begin())};
            if (argc <= 4 && i % 50 == 49)
                for (int j = 0; j < 700; ++j) used.push_back((int32_t) ((uint64_t) (i * 7919 + j * 104729) % (uint64_t) V));
            recent.note(used.data(), used.size());
            for (int32_t t : used) {
                if (t < ix.hot || in_list[(size_t) t]) continue;
                int32_t& slot = list[list_next];
                list_next = (list_next + 1) % list.size();
                if (slot >= 0) in_list[(size_t) slot] = 0;
                slot = t;
                in_list[(size_t) t] = 1;
            }
        }
        if (!right) ++missed[(int32_t) (std::max_element(sh.begin(), sh.end()) - sh.begin())];
        int bin = 0;
        while (bin < 8 && chance[(size_t) i] >= edges[bin]) ++bin;
        ++bin_n[bin];
        bin_hit[bin] += right;
        w_all += chance[(size_t) i];
        w_hit += right ? chance[(size_t) i] : 0.0;
    }
    std::printf("%lld rows searched: %s; the whole head's best row %.2f %% of the time (%.2f %% weighted by chance), %.0f rows scored a pick\n",
                (long long) nq, differ ? "DIFFERENT FROM THE HOST'S SEARCH" : "as the host's search", 100.0 * (double) hit / (double) nq,
                100.0 * w_hit / w_all, scored / (double) nq);
    std::vector<std::pair<int, int32_t>> most;
    for (const auto& [id, n] : missed) most.emplace_back(-n, id);
    std::sort(most.begin(), most.end());
    std::printf("best rows missed (id x times, rows of its tile):");
    for (size_t i = 0; i < most.size() && i < 12; ++i) {
        int size = 0;
        for (int s = 0; s < slots; ++s)
            for (int j = 0; j < k::kHeadTile; ++j)
                if (ids[(size_t) s * k::kHeadTile + (size_t) j] == most[i].second)
                    for (int l = 0; l < k::kHeadTile; ++l) size += ids[(size_t) s * k::kHeadTile + (size_t) l] >= 0;
        std::printf(" %d x%d (%d)", most[i].second, -most[i].first, size);
    }
    std::printf("\n");
    std::printf("by the recorded chance (below .3, .5, .7, .8, .9, .95, .98, .995, above):");
    for (int b = 0; b < 9; ++b) std::printf(" %.1f", bin_n[b] ? 100.0 * (double) bin_hit[b] / (double) bin_n[b] : 0.0);
    std::printf(" %%\n");
    std::printf("the pick's chance among the rows scored, over its chance among all (by the latter, the same bins):");
    for (int b = 0; b < 9; ++b) std::printf(" %+.4f", chance_n[b] ? chance_over[b] / (double) chance_n[b] : 0.0);
    std::printf("\n");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms = 0;
    cudaEventRecord(e0, st);
    for (int i = 0; i < 500; ++i) k::head_index_pick(ix, xq, out, nullptr, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    const double pick_us = 2.0 * ms;
    cudaEventRecord(e0, st);
    for (int i = 0; i < 50; ++i) k::dense_mmvq(8, hd, xq, yh, H, (int) V, 1, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    std::printf("a pick: %.1f us; the whole Q8_0 head's product alone: %.1f us\n", pick_us, 20.0 * ms);
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }
    std::printf("%s\n", bad || differ ? "FAIL" : "PASS");
    return bad || differ ? 1 : 0;
}
