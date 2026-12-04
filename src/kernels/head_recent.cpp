// src/kernels/head_recent.cpp - see include/basalt/kernels/head_recent.hpp.
#include "basalt/kernels/head_recent.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::kernels {

namespace {
size_t ids_bytes() { return ((size_t) kHeadRecent * 4 + 255) / 256 * 256; }
}  // namespace

size_t HeadRecent::bytes(int64_t rows) { return ids_bytes() + (size_t) ((rows + 31) / 32) * 4; }

bool HeadRecent::init(void* mem, int64_t rows, HeadIndex& ix) {
    ids_ = static_cast<int32_t*>(mem);
    bits_ = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(mem) + ids_bytes());
    rows_ = rows;
    hot_ = ix.hot;
    next_ = 0;
    now_.assign((size_t) kHeadRecent, -1);
    there_ = now_;
    is_changed_.assign((size_t) kHeadRecent, 0);
    changed_.clear();
    slot_of_.clear();
    if (cudaMemset(ids_, 0xff, (size_t) kHeadRecent * 4) != cudaSuccess || cudaMemset(bits_, 0, bytes(rows) - ids_bytes()) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    ix.recent = ids_;
    ix.recent_bits = bits_;
    return true;
}

void HeadRecent::note(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (t < hot_ || t >= rows_ || slot_of_.count(t)) continue;
        const int s = next_;
        next_ = (next_ + 1) % kHeadRecent;
        if (now_[(size_t) s] >= 0) slot_of_.erase(now_[(size_t) s]);
        now_[(size_t) s] = t;
        slot_of_.emplace(t, s);
        if (!is_changed_[(size_t) s]) {
            is_changed_[(size_t) s] = 1;
            changed_.push_back(s);
        }
    }
}

void HeadRecent::flush(void* stream) {
    if (changed_.empty()) return;
    // a token may leave one slot for another: every slot's old token leaves before any new one comes
    const bool one = changed_.size() <= (size_t) kHeadRecentBatch;
    for (int pass = one ? 1 : 0; pass < 2; ++pass)
        for (size_t at = 0; at < changed_.size(); at += (size_t) kHeadRecentBatch) {
            HeadRecentBatch u;
            u.n = (int) std::min(changed_.size() - at, (size_t) kHeadRecentBatch);
            for (int i = 0; i < u.n; ++i) {
                const int s = changed_[at + (size_t) i];
                u.slot[i] = pass == 1 ? s : -1;
                u.old[i] = pass == 0 || one ? there_[(size_t) s] : -1;
                u.now[i] = now_[(size_t) s];
            }
            head_recent_apply(ids_, bits_, u, stream);
        }
    for (int s : changed_) {
        there_[(size_t) s] = now_[(size_t) s];
        is_changed_[(size_t) s] = 0;
    }
    changed_.clear();
}

}  // namespace basalt::kernels
