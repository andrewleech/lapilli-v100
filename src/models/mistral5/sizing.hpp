// src/models/mistral5/sizing.hpp - (Lapilli, V100) size_start (model.hpp) told whether the main card has the driver's virtual memory
// management and whether it is a V100, so that a CPU test reads every answer on any machine. The start and its dry run ask the card
// (core::vmm::supported, volta::card). share_prompt likewise: told whether the cards are V100s, or asking them. chunk_idle: what the start and
// its dry run keep there for a picture.
#pragma once

#include "models/mistral5/model.hpp"

#include <cstdint>

namespace basalt::models::mistral5 {

/// With `vmm`, a slot's cells are backed as its conversation grows: the pool holds one whole context, a tier that learns keeps one
/// slot's state free, and one card's copies may use the context's unbacked tail (`lendable`). Without (a V100 under Windows), every
/// slot takes the whole context's cells and its own state when its session opens: `cells`, `pool`, `kv_per_token` and `need` count them
/// all, and nothing is lendable. The same bytes both ways for one slot, `lendable` aside.
///
/// `v100`: one V100 copies the experts it lacks in for a prompt chunk, as every other card does, and the same rules size it. Beside a second one
/// none is copied in: each card computes the ones it holds, so tier_reserve leaves nothing free for the staging of those off the card (`per_off`
/// 0), and a chunk's buffers always have their room beside the homes, which lend none. With an expert in RAM their prompts are read in decode
/// windows (PromptV70::ready): that room is kept only while the cards hold them all (`whole`: chunk_idle).
Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b, bool vmm, bool v100);

/// Whether a start refuses --kv-pool N|full (`kv_floor`): with `vmm` the pool holds one whole context and the slots' state, and no floor.
/// Without, every slot's whole context is taken at the start (size_start): any floor is held already, and the start goes on, as Gemma 4's.
inline bool refuses_floor(int64_t kv_floor, bool vmm) { return vmm && kv_floor != 0; }

/// Of the buffers kept for a prompt chunk, what the homes of two V100s take when an expert is on no card: all of them, or with --vision all but the
/// room of a picture: its encode is refused without ImageEncoder::region_bytes free above the VRAM reserve (Session::encode_image), and homes
/// lend none. That room holds the kernel modules' a second time: on newer cards a start takes some 80 MiB past the first (memory_plan.cpp,
/// kRuntimeBytes), and what cuBLAS loads for one picture stays on the card for the next.
uint64_t chunk_idle(const Geometry& g, int64_t context, bool images);

/// What the refusal of a context the main card cannot hold adds to a lower --max-context (context_room_refusal): without virtual memory
/// management every slot holds its whole context, so fewer slots are a way out too.
inline const char* refusal_way_out(int slots, bool vmm) { return slots > 1 && !vmm ? " or --max-running" : ""; }

/// On two V100s in gpu-mode peer, each card computes the rows of a prompt chunk that choose its own experts: fills `s` with what the
/// tier opens the second card's share by (its `share_` fields, and the experts' shape: core::ExpertTier::share_dims). On any other
/// cards false, and `s` stays as it is.
bool share_prompt(const Geometry& g, const model::GpuCards& gpus, core::ExpertTierSpec& s);
bool share_prompt(const Geometry& g, const model::GpuCards& gpus, bool v100s, core::ExpertTierSpec& s);

/// Whether the experts keep their homes on the cards however much RAM there is (ExpertTierSpec::keep_homes). Without virtual memory
/// management the copies have no segments, and none can be lent to a prompt. With it, where the second card computes its share of a prompt
/// chunk (`shares`, share_prompt): a chunk needs every expert on a card (PromptV70::ready), and copies of the most used leave others in RAM.
constexpr bool keeps_homes(bool vmm, bool shares) { return !vmm || shares; }

}  // namespace basalt::models::mistral5
