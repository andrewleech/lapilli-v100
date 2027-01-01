// tests/models/mistral5/sizing_test.cpp - (Lapilli, V100) the memory a start of the release keeps beside its experts (size_start,
// tier_reserve), on a card with the driver's virtual memory management and on one without (a V100 under Windows).
//
// With it a slot's cells are backed as its conversation grows: the pool holds one whole context whatever the slots, a tier that
// learns keeps one slot's state free, and one card's copies use the context's unbacked tail. Without it core::ElasticArray takes
// each array whole when a session opens, after the tier has taken its slots: what the tier leaves has to hold every slot's whole
// context and state, or the start ends out of memory at its second slot.
//
// One V100 copies the experts it lacks in for a prompt chunk and is sized as any other card. On two of them none is copied in: nothing is left
// free for the staging of those off the main card, and the second one computes the rows of its own, through buffers that come before its slots
// (share_prompt). Their main card's buffers of a chunk are kept only while the cards hold every expert. With --vision the room of a picture
// always is: its encode finds it free or is refused.
//
// The bytes are the published pack's (its geometry below), worked out by hand from the caches' rows and the state's arrays. The
// shared scratch follows the card's multiprocessors: read from the model (batch_bytes), not written here.
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/sizing.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/volta_card.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::mistral5;

namespace {

int g_fail = 0, g_checks = 0;
std::string g_case;
void check(bool ok, const char* what, uint64_t got, uint64_t want) {
    ++g_checks;
    if (ok) return;
    ++g_fail;
    std::printf("FAIL %s: %s: %.2f MiB, want %.2f\n", g_case.c_str(), what, (double) got / 1048576.0, (double) want / 1048576.0);
}
void same(const char* what, uint64_t got, uint64_t want) { check(got == want, what, got, want); }
void count(const char* what, int64_t got, int64_t want) { same(what, (uint64_t) got << 20, (uint64_t) want << 20); }   // (prints as it is)

constexpr uint64_t kGraphs = 64 * kMiB;    // a slot's window graphs, in its state
constexpr uint64_t kModules = 256 * kMiB;  // the kernel modules' room

// Mistral 5 Nano as published: the pack's mistral5.* metadata.
bool release(Geometry& g) {
    std::string err;
    g.pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    if (!parse_pattern(g.pattern, g.blocks, g.n_moe, err)) return false;
    g.n_embd = 3072, g.n_ff = 12288, g.n_vocab = 262144, g.context_length = 1048576;
    g.n_head = 16, g.head_dim = 256, g.idx_heads = 4, g.idx_dim = 128, g.top_k = 2048;
    g.gdp.heads = 24, g.gdp.n = 3, g.gdp.conv = 4;
    g.n_expert = 512, g.n_used = 10, g.n_ff_exp = 4096, g.n_latent = 768;
    g.mtp_layers = 1, g.mtp_depth = 3;
    g.vision = true, g.v_layers = 30, g.v_width = 2048, g.v_ff = 6144, g.v_heads = 16, g.v_patch = 14, g.v_image = 1540, g.v_merge = 2;
    return g.n_moe == 28 && g.sdsa_layers() == 8 && g.gdp_layers() == 32;
}

// One context's length: its cells with a slot's 4 MiB of allocation granules, for one slot and for four, in half MiB. `grown`:
// backed as the conversations grow. `whole`: every slot's from its start.
struct Row {
    bool mtp;
    int64_t context;
    uint64_t one, four_grown, four_whole, tail;
};
// 5,376 bytes a position (8 layers of a 528-byte FP8 row and a 144-byte index row), 6,544 with the drafter's layer
constexpr Row kRowsWant[] = {
    {false, 32768, 344, 368, 1376, 0},
    {false, 262144, 2696, 2720, 10784, 2352},
    {false, 1048576, 10760, 10784, 43040, 10416},
    {true, 32768, 417, 441, 1668, 0},
    {true, 262144, 3280, 3304, 13120, 2863},
    {true, 1048576, 13096, 13120, 52384, 12679},
};
// A slot's fixed region: the DeltaProduct states and records, the logits, the last states, the picks (and the drafter's own rows).
constexpr uint64_t state_bytes(bool mtp, int rows) { return (rows == kSoloRows ? 229585152ull : 143208704ull) + (mtp ? 2048 : 0); }

// size_start for the experts of the release on a card of 32 GB, one of them two cards' when the mode says so.
constexpr uint64_t kSlot = 3342336;   // a 768 x 4,096 MXFP4 expert
Sizing sized(const Geometry& g, bool mtp, int drafts, int64_t context, model::LoadRequest req, bool vmm, bool v100) {
    req.gpus.cards.resize(req.gpus.mode == program::GpuMode::One ? 1 : 2);
    std::vector<ExpertLayer> layers((size_t) (g.n_moe + (mtp ? 1 : 0)));
    for (ExpertLayer& l : layers) l.blob_bytes = kSlot;
    return size_start(g, KvFmt::Fp8, mtp, drafts, context, req, layers, 28ull << 30, vmm, v100);
}

void run(const Geometry& g, const Row& r, int slots, program::GpuMode mode, bool vmm) {
    const int drafts = r.mtp ? kMaxDrafts : 0;
    g_case = std::string(r.mtp ? "drafter, " : "no drafter, ") + std::to_string(r.context) + " tokens, " + std::to_string(slots) +
             (slots > 1 ? " slots, " : " slot, ") + (mode == program::GpuMode::One ? "one card" : "peer") + (vmm ? "" : ", no virtual memory");
    model::LoadRequest req;
    req.sessions = slots;
    req.gpus.mode = mode;
    const Sizing z = sized(g, r.mtp, drafts, r.context, req, vmm, true);
    const int rows = verify_window_rows(req, drafts);
    if (slots > 1 || !r.mtp) count("rows of a window that is not one slot's with the drafter", rows, kRows);
    same("rows of a window", (uint64_t) z.verify_rows * kMiB, (uint64_t) rows * kMiB);
    const uint64_t half = kMiB / 2, state = state_bytes(r.mtp, rows) + kGraphs;
    const uint64_t cells = (slots == 1 ? r.one : vmm ? r.four_grown : r.four_whole) * half;
    const uint64_t scratch = batch_bytes(g, z.batch_rows, z.verify_rows, r.context);
    same("cells", z.cells, cells);
    same("pool", z.pool, cells + (uint64_t) slots * state);
    same("need", z.need, cells + (vmm ? 1 : (uint64_t) slots) * state + scratch + kModules);
    const uint64_t tail = vmm && slots == 1 && mode == program::GpuMode::One ? r.tail * half : 0;
    same("lendable", z.lendable, tail);

    // what the tier keeps free (tier_reserve): the copies' and the homes' reserve
    const core::ExpertTier::Reserve res = tier_reserve(z);
    for (const bool v100 : {false, true}) {
        const Sizing s = sized(g, r.mtp, drafts, r.context, req, vmm, v100);
        const core::ExpertTier::Reserve k = tier_reserve(s);
        const bool one = mode == program::GpuMode::One, v100s = v100 && !one;   // two V100s copy no expert in for a chunk
        same("the same need on any card", s.need, z.need);
        same("free beside copies", k.copies, z.need - tail);
        // (one card's lone text session keeps no room for a chunk when the staging cannot fit beside it)
        same("free beside homes", k.homes, z.need + (v100s ? PromptPath::reserve_bytes(g, r.context) : s.prompt_room));
        same("staging of an expert off the card", k.per_off, v100s || !s.prompt_room ? 0 : 2 * kSlot);
        same("kept while every expert is on a card", k.whole, v100s ? k.homes - k.copies - tail : 0);
        // copies of the experts in RAM fill one card's idle room for a prompt, whose read closes them; beside a second card it stays free
        same("free beside a short prompt", k.beside_homes, (one ? k.copies : k.homes) - kModules);
    }
    if (mode == program::GpuMode::One) {   // one V100 is sized as any other card
        const core::ExpertTier::Reserve other = tier_reserve(sized(g, r.mtp, drafts, r.context, req, vmm, false));
        check(res.copies == other.copies && res.homes == other.homes && res.per_off == other.per_off && res.whole == other.whole &&
                  res.beside_homes == other.beside_homes, "one V100 against another card", res.homes, other.homes);
    }

    // the sessions' own cudaMallocs without virtual memory (Session::init: the cells of every position, then the fixed region)
    // fit what either arrangement leaves them, the shared scratch and the kernel modules aside
    if (!vmm) {
        const uint64_t taken = (uint64_t) slots * (core::cuda_malloc_bytes(cell_bytes(g, KvFmt::Fp8, r.mtp) * (uint64_t) r.context) +
                                                   core::cuda_malloc_bytes(state_bytes(r.mtp, rows)) + kGraphs);
        const uint64_t left = res.copies - std::min(res.copies, scratch + kModules);
        check(left >= taken, "room left for the sessions' arrays", left, taken);
    }
}

}  // namespace

int main() {
    Geometry g;
    if (!release(g)) {
        std::printf("FAIL: the release's layer pattern\n");
        return 1;
    }
    for (const Row& r : kRowsWant)
        for (const int slots : {1, 4})
            for (const program::GpuMode mode : {program::GpuMode::One, program::GpuMode::Peer})
                for (const bool vmm : {true, false}) run(g, r, slots, mode, vmm);

    // a frozen tier gives nothing up later: every slot's state is left free with virtual memory too
    {
        g_case = "frozen tier, four slots";
        model::LoadRequest req;
        req.sessions = 4;
        req.gpus.mode = program::GpuMode::Peer;
        const Sizing learns = sized(g, false, 0, 32768, req, true, true);
        req.diag_tier_frozen = true;
        const Sizing frozen = sized(g, false, 0, 32768, req, true, true), whole = sized(g, false, 0, 32768, req, false, true);
        same("need", frozen.need, learns.need + 3 * (state_bytes(false, kRows) + kGraphs));
        same("cells without virtual memory", whole.cells, 4 * 172 * kMiB);
    }
    // the start and its dry run ask the card
    {
        g_case = "the card's own answer";
        model::LoadRequest req;
        req.sessions = 4;
        req.gpus.mode = program::GpuMode::Peer;
        req.gpus.cards.resize(2);
        std::vector<ExpertLayer> layers((size_t) g.n_moe);
        for (ExpertLayer& l : layers) l.blob_bytes = kSlot;
        const Sizing asked = size_start(g, KvFmt::Fp8, false, 0, 32768, req, layers, 28ull << 30);
        const Sizing told = sized(g, false, 0, 32768, req, core::vmm::supported(), basalt::volta::card());
        same("need", asked.need, told.need);
        const core::ExpertTier::Reserve one = tier_reserve(asked), two = tier_reserve(told);
        same("staging", one.per_off, two.per_off);
        same("a chunk's buffers", one.whole, two.whole);
    }
    // --kv-pool N|full: refused where the pool holds one whole context; without virtual memory each slot's is held from the start already
    {
        g_case = "--kv-pool";
        for (const int64_t floor : {core::kKvFloorFull, (int64_t) 300000}) {
            count("a floor with virtual memory", refuses_floor(floor, true), 1);
            count("a floor without", refuses_floor(floor, false), 0);
        }
        count("no floor asked", refuses_floor(0, true) || refuses_floor(0, false), 0);
    }
    // --vision on a V100: with an expert in RAM the homes take a chunk's buffers, all but the room of a picture
    {
        // 55 x 55 cells of 2 x 2 patches, 2,048 wide: the rows in fp32, four sets of them in fp16, a work buffer of three sets in fp32; then the
        // weights outside the layers, two layers' and cuBLAS's workspace: 873.8 MiB
        constexpr uint64_t kSet = 55 * 55 * 4 * 2048, kOutside = 69844992, kLayer = 109068288;
        constexpr uint64_t kEncode = kSet * (4 + 4 * 2 + 3 * 4) + kOutside + 2 * kLayer + 32 * kMiB;
        g_case = "--vision";
        same("the encoder's weights", ImageEncoder::staged_bytes_full(g), kOutside + 30 * kLayer);
        same("the encoder's buffers", ImageEncoder::region_bytes(g), kEncode);
        for (const Row& r : kRowsWant)
            for (const int slots : {1, 4}) {
                g_case = "--vision, " + std::to_string(r.context) + " tokens, " + std::to_string(slots) + (slots > 1 ? " slots" : " slot");
                model::LoadRequest req;
                req.sessions = slots;
                req.gpus.mode = program::GpuMode::Peer;
                const Sizing blind = sized(g, r.mtp, r.mtp ? kMaxDrafts : 0, r.context, req, false, true);
                req.vision = true;
                const Sizing z = sized(g, r.mtp, r.mtp ? kMaxDrafts : 0, r.context, req, false, true);
                const core::ExpertTier::Reserve k = tier_reserve(z), n = tier_reserve(blind);
                same("need", z.need, blind.need);
                same("free while every expert is on a card", k.homes, n.homes);
                same("free beside homes, an expert in RAM", k.homes - k.whole, z.need + kEncode + kModules);
                same("the same without --vision", n.homes - n.whole, z.need);
                same("on another card", tier_reserve(sized(g, r.mtp, r.mtp ? kMaxDrafts : 0, r.context, req, false, false)).whole, 0);
            }
    }
    // the second card's share of a prompt chunk: two V100s in gpu-mode peer
    {
        g_case = "the second card's share";
        const auto shares = [&](int cards, program::GpuMode mode, bool v100s, core::ExpertTierSpec& s) {
            model::GpuCards c;
            c.mode = mode;
            c.cards.resize((size_t) cards);
            return share_prompt(g, c, v100s, s);
        };
        core::ExpertTierSpec s, none;
        count("two V100s", shares(2, program::GpuMode::Peer, true, s), 1);
        count("two other cards", shares(2, program::GpuMode::Peer, false, none), 0);
        count("one V100", shares(1, program::GpuMode::One, true, none), 0);
        count("three V100s", shares(3, program::GpuMode::Peer, true, none), 0);
        count("a tensor pair", shares(2, program::GpuMode::Tensor, true, none), 0);
        count("no card to ask", share_prompt(g, model::GpuCards{}, none), 0);
        count("and nothing set", none.share_max_tokens + none.share_combine + none.share_v70 + none.n_expert, 0);
        // the experts stay on the cards without virtual memory, and with it where the second card computes its share
        count("homes without virtual memory", keeps_homes(false, false), 1);
        count("homes with it, two V100s", keeps_homes(true, shares(2, program::GpuMode::Peer, true, s)), 1);
        count("homes with it, one V100", keeps_homes(true, shares(1, program::GpuMode::One, true, none)), 0);
        count("homes with it, two other cards", keeps_homes(true, shares(2, program::GpuMode::Peer, false, none)), 0);
        const prefill::PeerShare::Dims d = core::ExpertTier::share_dims(s);
        count("tokens of a chunk", d.max_tokens, PromptPath::kHomeChunk);
        count("rows of a chunk", d.max_rows, 10 * PromptPath::kHomeChunk);
        count("an expert's width", d.n_embd * 65536 + d.n_ff, 768 * 65536 + 4096);
        count("experts of a launch", d.launch_experts, 192);
        count("rows of a launch", d.launch_rows, 16384);
        count("fp16 rows in, fp32 sums out", d.v70 && d.f16 && d.combine && d.acc_fused && !d.sums16 && !d.sums10 && d.pieces == 1, 1);
        same("activations", d.act_bytes, 12 * kMiB);
        // the hidden rows (fp16) and the experts' rows (fp32) of a launch, the activations and the sums of a chunk, then the lists
        const uint64_t peer = prefill::PeerShare::peer_bytes(d), rows = (128 + 48 + 12 + 24) * kMiB;
        check(peer >= rows && peer - rows < 4 * kMiB, "on the second card", peer, rows);
        same("on the main card", prefill::PeerShare::main_bytes(d), 0);
        const uint64_t host = prefill::PeerShare::host_bytes(d);
        check(host >= 36 * kMiB && host < 42 * kMiB, "pinned", host, 36 * kMiB);
        // any other tier's share stages its experts and sends its activations in q8_1
        core::ExpertTierSpec o;
        o.n_embd = 4096, o.n_ff = 2048, o.n_expert = 128, o.top_k = 6;
        o.share_max_tokens = 2048, o.share_stride = 5 * kMiB;
        o.share_combine = o.share_sums16 = true;
        const prefill::PeerShare::Dims k = core::ExpertTier::share_dims(o), plain;
        count("another tier's launches", k.launch_experts == plain.launch_experts && k.launch_rows == plain.launch_rows && !k.v70 && !k.f16, 1);
        count("another tier's sums", k.combine && k.sums16 && k.acc_fused && !k.sums10 && k.pieces == 1, 1);
        same("another tier's staging", k.group_bytes, (uint64_t) plain.launch_experts * 5 * kMiB);
        same("another tier's activations", k.act_bytes, prefill::mmq::q8_bytes(2048, 4096));
        // the dry run counts on a second card what the start takes there before its slots; nothing when the tier opens no share
        const int q4k = 12;   // Q4_K
        o.n_layers = 2, o.layers.resize(2);
        for (core::ExpertTierSpec::Layer& l : o.layers) l.gu_type = l.d_type = q4k;
        same("a share the dry run counts", core::ExpertTier::share_bytes(o), prefill::PeerShare::peer_bytes(k));
        o.layers[1].d_type = kernels::cpu::kStqPairTypeBase;
        same("a pack with STQ experts: no share", core::ExpertTier::share_bytes(o), 0);
        o.layers[1].d_type = q4k, o.layers[0].expert_gu_type = {q4k, kernels::cpu::kExl3TypeBase + 4};
        same("one EXL3 expert: no share", core::ExpertTier::share_bytes(o), 0);
        o.layers[0].expert_gu_type.clear(), o.share_max_tokens = 0;
        same("no prompt chunk: no share", core::ExpertTier::share_bytes(o), 0);
    }
    // a conversation parked with one --kv is read again, not mounted, under the other: the cells have the same size, not the same number
    same("a cell's row in FP8 and INT8", kv_row_bytes(KvFmt::Fp8), kv_row_bytes(KvFmt::Int8));
    count("parked cells name their format", cell_format(KvFmt::Fp8) != cell_format(KvFmt::Int8), 1);
    // the refusal of a context that does not fit names fewer slots only where each one holds its whole context
    count("the way out of one slot", refusal_way_out(1, false)[0] == 0, 1);
    count("of four slots", std::string(refusal_way_out(4, false)) == " or --max-running", 1);
    count("of four slots with virtual memory", refusal_way_out(4, true)[0] == 0, 1);
    std::printf("%s (%d checks, %d failed)\n", g_fail ? "FAILURES" : "ok", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
