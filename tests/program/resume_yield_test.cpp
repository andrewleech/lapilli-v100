// tests/program/resume_yield_test.cpp - a preempted slot's resume offer (CPU only): pool_back's force-yield parks no
// idle conversation when the pool already backs the positions, parks eligible idle conversations one at a time until
// the back fits, next_batch_window offers the pool to a younger swapped slot even when an older one cannot fit, and a
// swapped slot that cannot resume ends its request with `room` after its grace instead of spinning silently. A drained
// batch resets that grace so the next swapped batch gets its own and a pending PFREE inside it can still free room.
#include "session_runtime.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

using namespace basalt::program::serve;

namespace {

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

struct Shared {
    int parks = 0;
    int kv_back_calls = 0;
    int room_take_calls = 0;
    int parks_needed = 0;
    int small_limit = 0;   // >0: kv_back fits only up to this many positions
    bool image_test = false, fail_window = false, window_seen = false, non_oom = false;
    int image_calls = 0;
    int save_calls = 0, image_done_calls = 0;
    bool active_reclaimable = false, beside = true;
    uint64_t free = 0, reclaimable = 0;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int> restore_calls;
};

struct FakeSession final : basalt::model::ModelSession {
    Shared* sh = nullptr;
    int slot = 0;

    FakeSession(Shared* s, int b) : sh(s), slot(b) {}
    basalt::model::Result decode_window(const basalt::model::DecodeRequest&) override { return {}; }
    basalt::model::Result prefill_chunk(const basalt::model::PrefillRequest&) override { return {}; }
    basalt::model::Result kv_back(int64_t positions) override {
        if (sh->fail_window) {
            std::lock_guard<std::mutex> lock(sh->mu);
            sh->window_seen = true;
            sh->cv.notify_one();
            return {basalt::model::Status::Error, "window failed"};
        }
        ++sh->kv_back_calls;
        if (sh->small_limit > 0)
            return positions <= sh->small_limit ? basalt::model::Result{}
                                                : basalt::model::Result{basalt::model::Status::Refused, "no room"};
        return sh->parks >= sh->parks_needed ? basalt::model::Result{}
                                            : basalt::model::Result{basalt::model::Status::Refused, "no room"};
    }
    void kv_trim(int64_t positions) override {
        if (positions == 0) {
            ++sh->parks;
            if (sh->image_test && slot == 1) {
                sh->free += sh->reclaimable;
                sh->reclaimable = 0;
            }
        }
    }
    void kv_room_take() override { ++sh->room_take_calls; }
    basalt::model::Result restore_cells(const std::vector<basalt::core::ConversationKv>&, int64_t) override {
        sh->restore_calls.push_back(slot);
        return {basalt::model::Status::Error, "test seam: stop before the device copy"};
    }
    bool encodes_beside() const override { return sh->image_test && sh->beside; }
    uint64_t image_kv_reclaimable() const override { return slot == 1 ? sh->reclaimable : sh->active_reclaimable ? 64 : 0; }
    bool image_device_free(uint64_t& bytes) const override { bytes = sh->free; return true; }
    void images_done() override { ++sh->image_done_calls; }
    basalt::model::Result running_state(int64_t, bool, basalt::core::RunningState&) override {
        ++sh->save_calls;
        return {basalt::model::Status::Error, "test session cannot save running state"};
    }
    basalt::model::Result encode_image(const uint8_t*, size_t, const basalt::vision::ImageSizing&,
                                       std::vector<float>& rows, int& n, basalt::model::ImageGrid& grid) override {
        ++sh->image_calls;
        if (sh->fail_window) {
            std::unique_lock<std::mutex> lock(sh->mu);
            sh->cv.wait(lock, [&] { return sh->window_seen; });
        }
        if (sh->non_oom) return {basalt::model::Status::Error, "not an allocation failure"};
        if (sh->free < 64) return {basalt::model::Status::ResourceExhausted, "encoder out of memory", 64};
        rows = {1.0f, 2.0f};
        n = 1;
        grid = {1, 1, 32, 32};
        return {};
    }
};

struct FakeModel final : basalt::model::LoadedModel {
    basalt::model::ModelDesc d{};
    const basalt::model::ModelDesc& desc() const override { return d; }
    basalt::model::Result plan(const basalt::model::LoadRequest&, basalt::core::LoadPlan&,
                               std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
    basalt::model::Result attach(const basalt::model::LoadRequest&,
                                 std::vector<std::unique_ptr<basalt::model::ModelSession>>&) override { return {}; }
};

struct Harness {
    basalt::program::CommonOptions opts;
    basalt::core::ModelFile model_file;
    std::string err;
    basalt::model::Started started;
    std::unique_ptr<SessionRuntime> rt;
    std::shared_ptr<Shared> sh = std::make_shared<Shared>();

    explicit Harness(int slots) {
        opts.batch = slots;
        opts.max_context = 4096;
        opts.conversation_cache_mib = 0;
        opts.conversation_cache_slots = 0;
        opts.conversation_cache_min_tokens = 1000;   // keep=false: park drops without touching the RAM/disk tier
        opts.conversation_idle_seconds = 1;
        started.model = std::make_unique<FakeModel>();
        for (int b = 0; b < slots; ++b)
            started.sessions.push_back(std::make_unique<FakeSession>(sh.get(), b));
        rt = std::make_unique<SessionRuntime>(opts, model_file, err, started);
        rt->bs.resize((size_t) slots);
    }

    void idle(int b) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = false;
        sl.swapped = false;
        sl.cached = true;
        sl.partial = false;
        sl.ids = {1, 2};
        sl.idle_busy = -20.0;
        sl.idle_wall = Clock::now() - std::chrono::seconds(20);
    }

    void swapped(int b, int64_t p) {
        Runtime::BSlot& sl = rt->bs[(size_t) b];
        sl.active = true;
        sl.swapped = true;
        sl.p = p;
        sl.ids.assign((size_t) p, 1);
        sl.t0 = Clock::now() - std::chrono::seconds(30 - b);
    }
};

void test_force_yield_no_idle_when_the_back_already_fits() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->room_take_calls == 0);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_force_yield_parks_one_when_one_is_enough() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.rt->bs[2].idle_busy = -10.0;   // slot 1 is the older idle conversation
    h.sh->parks_needed = 1;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 1);
    CHECK(h.sh->kv_back_calls == 2);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached);
    CHECK(h.rt->bs[2].cached);
}

void test_force_yield_parks_two_when_two_are_needed() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 2;
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/true);
    CHECK(r.ok());
    CHECK(h.sh->parks == 2);
    CHECK(h.sh->kv_back_calls == 3);
    CHECK(h.sh->room_take_calls == 1);
    CHECK(!h.rt->bs[1].cached && !h.rt->bs[2].cached);
}

void test_normal_back_does_not_force_idle_when_experts_want_no_room() {
    Harness h(3);
    h.idle(1);
    h.idle(2);
    h.sh->parks_needed = 0;   // kv_back fits; FakeSession::kv_room_wanted stays 0
    const auto r = h.rt->pool_back(0, 100, true, /*force_yield=*/false);
    CHECK(r.ok());
    CHECK(h.sh->parks == 0);
    CHECK(h.sh->kv_back_calls == 1);
    CHECK(h.rt->bs[1].cached && h.rt->bs[2].cached);
}

void test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit() {
    Harness h(2);
    h.swapped(0, 1000);   // cannot fit
    h.swapped(1, 100);    // smaller: the pool can back it
    h.sh->small_limit = 500;
    const bool ok = h.rt->next_batch_window();
    CHECK(ok);
    CHECK(h.sh->restore_calls == std::vector<int>{1});   // slot 1 was offered the pool; slot 0 was refused
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // both wait through the bounded grace
    CHECK(h.rt->bs[1].active && h.rt->bs[1].swapped);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);   // grace over: the escape ends the newest
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);    // slot 0 keeps waiting
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);  // slot 1 could not restore: its request ended with `room`
}

void test_swapped_slot_that_cannot_resume_ends_instead_of_spinning() {
    Harness h(1);
    h.swapped(0, 1000);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);   // bounded grace first, not an immediate `room`
    CHECK(h.sh->restore_calls.empty());                  // the pool refused before the device copy
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());
    CHECK(!h.rt->bs[0].active);
    CHECK(!h.rt->bs[0].swapped);
    CHECK(h.rt->pool_waiting() == 0);
}

void test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());                     // the first batch starts its grace
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->swapped_room_since_ = Clock::now() - std::chrono::seconds(10);
    CHECK(h.rt->next_batch_window());                     // expired grace: newest slot ends with `room` first
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped);
    CHECK(!h.rt->bs[1].active && !h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);   // same batch keeps the expired timer for the cascade
    CHECK(h.rt->next_batch_window());                     // the remaining slot ends with `room` without another grace
    CHECK(!h.rt->bs[0].active && !h.rt->bs[0].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() == 0);   // the drained batch leaves no stale timer
    // New batch on the same runtime, already swapped, with a fresh partial holder and a transient PFREE inside its grace.
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;
    h.rt->bs[2].partial_owner = owner;
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // fresh grace, not the previous batch's expired timer
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.rt->swapped_room_since_.time_since_epoch().count() != 0);
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());                     // the release inside the fresh grace re-offers both slots
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

void test_release_inside_the_grace_offers_the_swapped_slots_again() {
    Harness h(3);
    h.swapped(0, 1000);
    h.swapped(1, 100);
    h.idle(2);
    const uint64_t owner = h.rt->hold_prompt({{1, 2}, false});
    h.rt->bs[2].partial = true;   // a held partial read the pool cannot offer yet
    h.rt->bs[2].partial_owner = owner;
    h.sh->small_limit = 500;
    CHECK(h.rt->next_batch_window());
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
    CHECK(h.sh->restore_calls == std::vector<int>{1});
    // The request that held the partial leaves and its cells free enough room inside the grace.
    h.rt->prompt_command("PFREE " + std::to_string(owner));
    CHECK(!h.rt->bs[2].partial);
    h.sh->small_limit = 5000;
    h.sh->restore_calls.clear();
    CHECK(h.rt->next_batch_window());
    CHECK((h.sh->restore_calls == std::vector<int>{0, 1}));   // both were offered the pool again, not ended with `room`
    CHECK(h.rt->bs[0].active && h.rt->bs[0].swapped && h.rt->bs[1].active && h.rt->bs[1].swapped);
}

// A swapped slot whose request ends leaves its conversation in the RAM tier: the park that gives up its place there goes
// to the disk tier at once, where the next prompt and the next start find it.
void test_ended_swapped_slot_hands_the_park_it_pushes_out_to_the_disk() {
    const std::string dir = basalt::platform::temp_dir() + "/basalt-resume-yield-" +
                            std::to_string((long long) basalt::platform::process_id());
    {
        Harness h(1);
        h.opts.conversation_cache_min_tokens = 0;
        h.opts.conversation_cache_disk_min_tokens = 0;
        h.opts.conversation_cache_disk_queue_mib = 64;
        h.rt->conversations.emplace((size_t) 64 << 20, (size_t) 1, false);   // room for one conversation
        h.rt->conversations->set_spill(true);
        std::string e;
        CHECK(h.rt->disk.open(dir, 1, 64ull << 20, e));
        basalt::core::SavedConversation parked;
        parked.live.ids = {7, 8, 9};
        parked.live.state_a.resize(64, 7);
        CHECK(h.rt->conversations->put(std::move(parked)));
        h.swapped(0, 100);
        h.rt->bs[0].swap_state.resize(64, 5);
        h.rt->end_slot(0, "room");
        CHECK(h.rt->conversations->size() == 1);
        CHECK(h.rt->conversations->take_spilled().empty());
        h.rt->disk.flush();
        const std::vector<int32_t> prompt = {7, 8, 9, 10};
        CHECK(h.rt->disk.best(prompt.data(), prompt.size(), {}, {}).tokens == 3);
    }
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

void test_encoder_recovery() {
    const auto dir = std::filesystem::path(basalt::platform::temp_dir()) /
                     ("basalt-encoder-room-" + std::to_string((long long) basalt::platform::process_id()));
    std::filesystem::create_directories(dir);
    const auto image = dir / "image", output = dir / "rows";
    { std::ofstream file(image); file << "image"; }
    enum class EncoderCase {
        BesideReclaim, BesideNoRoom, BesideNonOom, BesideCancelled, BesideWindowFailure, BesideShortReclaim,
        InlineIdleReclaim, InlineIdleNonOom, InlineActiveReclaim, InlineActiveNoRoom
    };
    using C = EncoderCase;
    for (const C test : {C::BesideReclaim, C::BesideNoRoom, C::BesideNonOom, C::BesideCancelled, C::BesideWindowFailure,
                         C::BesideShortReclaim, C::InlineIdleReclaim, C::InlineIdleNonOom, C::InlineActiveReclaim,
                         C::InlineActiveNoRoom}) {
        const bool inline_idle = test == C::InlineIdleReclaim || test == C::InlineIdleNonOom;
        const bool inline_active = test == C::InlineActiveReclaim || test == C::InlineActiveNoRoom;
        const bool short_reclaim = test == C::BesideShortReclaim;
        const bool parks = test == C::BesideReclaim || short_reclaim || test == C::InlineIdleReclaim || test == C::InlineActiveReclaim;
        const bool succeeds = parks && !short_reclaim;
        std::filesystem::remove(output);
        Harness h(2);
        h.sh->image_test = true;
        h.sh->reclaimable = test == C::BesideNoRoom || test == C::InlineActiveNoRoom ? 0 : short_reclaim ? 32 : 64;
        h.sh->non_oom = test == C::BesideNonOom || test == C::InlineIdleNonOom;
        h.idle(1);
        if (!inline_idle) h.swapped(0, 5);
        if (test == C::BesideCancelled) h.rt->stop_req.store(true);
        if (test == C::BesideWindowFailure) {
            h.rt->bs[0].swapped = false;
            h.sh->fail_window = true;
            h.sh->free = 64;
        }
        if (inline_active) {
            h.rt->bs[0].swapped = false;
            h.sh->beside = false;
            h.sh->active_reclaimable = true;
        }
        std::string command = "ENC " + image.string() + " " + output.string();
        if (test == C::BesideWindowFailure) command += " " + image.string() + " " + (dir / "rows2").string();
        const bool ok = h.rt->enc_command(command);
        CHECK(ok == (test != C::BesideWindowFailure));
        CHECK(h.sh->image_calls == (parks ? 2 : 1));
        CHECK(h.sh->parks == (parks ? 1 : 0));
        CHECK(std::filesystem::exists(output) == succeeds);
        CHECK(h.rt->bs[0].active == !inline_idle);
        if (!inline_idle) CHECK(h.rt->bs[0].p == 5);
        CHECK(h.rt->bs[1].cached == !parks);
        if (inline_idle || inline_active) CHECK(h.sh->image_done_calls == 1);
        if (inline_active) CHECK(!h.rt->bs[0].swapped && h.sh->save_calls == 0);
        if (succeeds) {
            std::ifstream file(output, std::ios::binary);
            int32_t hdr[5] = {};
            float rows[2] = {};
            file.read(reinterpret_cast<char*>(hdr), sizeof hdr);
            file.read(reinterpret_cast<char*>(rows), sizeof rows);
            CHECK(file && hdr[1] == 1 && hdr[2] == 1 && hdr[3] == 1 && hdr[4] == 2);
            CHECK(rows[0] == 1.0f && rows[1] == 2.0f);
        }
    }
    {
        Harness h(2);
        h.sh->image_test = true;
        h.sh->active_reclaimable = true;
        h.sh->reclaimable = 64;
        h.rt->bs[0].active = true;
        h.rt->bs[0].p = 5;
        bool preempted = false, windows_failed = false;
        CHECK(!h.rt->reclaim_image_room(h.rt->session(), 0, true, preempted, windows_failed));
        CHECK(!preempted && !windows_failed && h.sh->save_calls == 0 && h.sh->parks == 0);
        CHECK(h.rt->bs[0].active && !h.rt->bs[0].swapped && h.rt->bs[0].p == 5);
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}

}  // namespace

int main() {
    test_force_yield_no_idle_when_the_back_already_fits();
    test_force_yield_parks_one_when_one_is_enough();
    test_force_yield_parks_two_when_two_are_needed();
    test_normal_back_does_not_force_idle_when_experts_want_no_room();
    test_younger_swapped_slot_is_offered_after_an_older_one_cannot_fit();
    test_swapped_slot_that_cannot_resume_ends_instead_of_spinning();
    test_new_batch_gets_a_fresh_grace_after_the_previous_batch_drains();
    test_release_inside_the_grace_offers_the_swapped_slots_again();
    test_ended_swapped_slot_hands_the_park_it_pushes_out_to_the_disk();
    test_encoder_recovery();
    if (g_fail) return 1;
    std::printf("resume_yield_test: ok\n");
    return 0;
}
