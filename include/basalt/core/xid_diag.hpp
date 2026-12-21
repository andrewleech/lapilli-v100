// include/basalt/core/xid_diag.hpp - BASALT_XID_DIAG=1 (read once): the address map of the GPU-readable buffers, a
// ring of the last host-side events that shape what the GPU reads, and the fault attribution lines.  Every line is
// `xid-diag: ...`, metadata only.  Off (the default), each site costs one branch on a cached bool.
#pragma once

#include "basalt/log.hpp"
#include "basalt/platform/format_check.hpp"

#include <array>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#include <cuda_runtime.h>

namespace basalt::core::xid {

inline bool on() {
    static const bool v = [] {
        const char* e = std::getenv("BASALT_XID_DIAG");
        return e != nullptr && e[0] == '1' && e[1] == 0;
    }();
    return v;
}

inline void line(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);
inline void line(const char* fmt, ...) {
    std::va_list ap;
    va_start(ap, fmt);
    basalt::log::emit_v(basalt::log::Level::info, "xid-diag", fmt, ap);
    va_end(ap);
}

// One buffer of the address map: [p, p + bytes), allocated with `dev` current.
inline void map(const char* what, int dev, const void* p, uint64_t bytes) {
    if (!on() || p == nullptr) return;
    line("map %s dev %d %p..%p bytes %llu", what, dev, p, (const void*) ((const uint8_t*) p + bytes),
         (unsigned long long) bytes);
}

inline int cur_dev() {
    int dev = -1;
    (void) cudaGetDevice(&dev);
    return dev;
}

inline void map(const char* what, const void* p, uint64_t bytes) {
    if (on()) map(what, cur_dev(), p, bytes);
}

// The rows of the image position table (0: no table), for the out-of-range checks.
inline int64_t& mrope_rows() {
    static int64_t rows = 0;
    return rows;
}

namespace detail {
struct Crumb {
    uint64_t t_ns = 0;
    char text[200] = {};
};
struct Ring {
    std::mutex mu;
    std::array<Crumb, 64> e;
    uint64_t n = 0;
};
inline Ring& ring() {
    static Ring r;
    return r;
}
inline uint64_t now_ns() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace detail

// A breadcrumb; callers test on() first so the arguments are not computed when off.
inline void note(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);
inline void note(const char* fmt, ...) {
    detail::Ring& r = detail::ring();
    const uint64_t t = detail::now_ns();
    std::lock_guard<std::mutex> lk(r.mu);
    detail::Crumb& c = r.e[r.n++ % r.e.size()];
    c.t_ns = t;
    std::va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(c.text, sizeof c.text, fmt, ap);
    va_end(ap);
}

// The ring, oldest first, each with its age in ms.
inline void dump() {
    detail::Ring& r = detail::ring();
    const uint64_t t = detail::now_ns();
    std::lock_guard<std::mutex> lk(r.mu);
    const uint64_t k = r.n < r.e.size() ? r.n : r.e.size();
    line("ring %llu events (last %llu)", (unsigned long long) r.n, (unsigned long long) k);
    for (uint64_t i = r.n - k; i < r.n; ++i) {
        const detail::Crumb& c = r.e[i % r.e.size()];
        line("ring #%llu -%.3f ms %s", (unsigned long long) i, (double) (t - c.t_ns) / 1e6, c.text);
    }
}

// The last breadcrumb's text (the context of an attribution line), "-" when none.
inline std::string last() {
    detail::Ring& r = detail::ring();
    std::lock_guard<std::mutex> lk(r.mu);
    return r.n == 0 ? std::string("-") : std::string(r.e[(r.n - 1) % r.e.size()].text);
}

}  // namespace basalt::core::xid
