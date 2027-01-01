// include/basalt/models/gemma4/context_refusal.hpp - the refusal of a context the card cannot hold, one wording for the
// start and --gpu-plan.
#pragma once

#include "basalt/core/cuda_cc.hpp"
#include "basalt/models/context_room.hpp"
#include "basalt/models/gemma4/kernels.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::gemma4 {

/// `need` bytes, `reserve` of them the VRAM reserve still to be kept free, against the card's `free` bytes.
inline std::string context_refusal(int64_t context, uint64_t need, uint64_t reserve, uint64_t free, KvType kv) {
    const bool v100 = core::kCudaCC == 70;   // (Lapilli) whose decode has no NVFP4 cache of its own: fp8 is the smallest it is told of
    const char* hint = kv == KvType::F4 || (v100 && kv == KvType::F8) ? "" : kv == KvType::F8 ? " or use --kv nvfp4"
                       : v100 ? " or use --kv fp8" : " or use --kv fp8 or --kv nvfp4";
    return context_room_refusal(context, need, reserve, free, hint);
}

/// (Lapilli, V100) What the start of a card without virtual memory management can give up (model.cpp whole_slots_refusal): there each slot
/// holds its whole context, so fewer slots are a way out too.
inline std::string whole_slots_advice(KvType kv) {
    return std::string("a smaller --max-context") + (kv == KvType::F16 ? ", --kv fp8" : "") + " or a lower --max-running";
}

}  // namespace basalt::models::gemma4
