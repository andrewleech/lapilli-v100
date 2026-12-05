#pragma once
// TEMPORARY - study branch only, reverted before anything is merged.  BASALT_DIAG_FUITE=1 prints FNV-1a hashes of the
// batched prompt path's rows (DIAGPF, one line per chunk) and of a slot's state before and after a batched read
// (DIAGS0 / DIAGS1), to find which state a prompt read depends on from one request to the next.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::diag_fuite {

inline bool on() {
    static const bool v = std::getenv("BASALT_DIAG_FUITE") != nullptr;
    return v;
}

inline uint32_t fold(uint64_t x) { return (uint32_t) (x ^ (x >> 32)); }

inline uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

// device bytes once `s` (null: the whole device) is idle; 0: nothing to read, 1: the copy failed
inline uint32_t dev(const void* p, size_t bytes, cudaStream_t s) {
    if (p == nullptr || bytes == 0) return 0;
    if (s != nullptr) cudaStreamSynchronize(s);
    else cudaDeviceSynchronize();
    std::vector<uint8_t> h(bytes);
    if (cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    return fold(fnv(h.data(), bytes));
}

inline uint32_t dev2d(const void* p, size_t pitch, size_t width, size_t height, cudaStream_t s) {
    if (p == nullptr || width == 0 || height == 0) return 0;
    if (s != nullptr) cudaStreamSynchronize(s);
    else cudaDeviceSynchronize();
    std::vector<uint8_t> h(width * height);
    if (cudaMemcpy2D(h.data(), width, p, pitch, width, height, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return 1;
    }
    return fold(fnv(h.data(), h.size()));
}

struct Line {
    std::string s;
    void add(const char* k, uint32_t v) {
        char b[64];
        std::snprintf(b, sizeof b, " %s=%08x", k, (unsigned) v);
        s += b;
    }
    void addi(const char* k, long long v) {
        char b[64];
        std::snprintf(b, sizeof b, " %s=%lld", k, v);
        s += b;
    }
    void print(const char* tag) {
        std::fprintf(stderr, "%s%s\n", tag, s.c_str());
        std::fflush(stderr);
        s.clear();
    }
};

inline Line& prompt_line() {
    static Line l;
    return l;
}

}  // namespace basalt::diag_fuite
