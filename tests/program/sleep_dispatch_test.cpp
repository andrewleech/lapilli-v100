// Exercise the production command dispatcher without creating a model or using a GPU.
#include "state.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

using namespace basalt::program::serve;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

struct TempDirectory {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
        ("basalt-sleep-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

class TestRuntime final : public Runtime {
public:
    TestRuntime(basalt::program::CommonOptions& o, basalt::core::ModelFile& f, std::string& e,
                const int64_t& vocab, std::optional<basalt::program::grammar::PackVocab>& tables)
        : Runtime(o, f, e, vocab, tables) {}

    bool fail_sleep = false, fail_wake = false;
    int sleeps = 0, wakes = 0, ceiling = 0, parks = 0, spills = 0, maps = 0, cards = 0, requests = 0;
    bool end_idle_on_park = false;
    bool held_in_sleep_callback = false, held_in_wake_callback = false;

    int init_before_input() override { return 0; }
    int init_after_input() override { return 0; }
    void print_info() override {}
    bool next_batch_window() override { std::abort(); }
    void probe_command(const std::string&, std::string&) override { std::abort(); }
    bool vram_command(const std::string&, std::string&, bool, std::string*) override { std::abort(); }
    void sleep_command(bool down, std::string& e) override {
        if (down) {
            ++sleeps;
            held_in_sleep_callback = sleeping;
            if (fail_sleep) e = "sleep refused";
        } else {
            ++wakes;
            held_in_wake_callback = sleeping;
            if (fail_wake) e = "wake failed";
        }
    }
    void between_requests(const std::string&) override {}
    Flow run_request() override { ++requests; return Flow::next; }
    bool park_current(size_t, int64_t) override { std::abort(); }
    bool copy_from_slot(int, const ConvCheckpoint*, std::string&) override { std::abort(); }
    int64_t slot_context(int) const override { std::abort(); }
    bool copy_to_slot(int, const std::vector<int32_t>&, std::string&) override { std::abort(); }
    bool slot0_solo() const override { return false; }
    void enc_command(const std::string&) override { std::abort(); }
    size_t spill_to_disk(bool, size_t) override { ++spills; return 0; }
    bool park_idle_engine(std::string&) override {
        ++parks;
        if (end_idle_on_park) {
            std::lock_guard<std::mutex> lock(in_mu);
            in_lines.emplace_back("BYIELD");
            in_cv.notify_one();
        }
        return false;
    }
    void kv_ceiling_note() override { ++ceiling; }
    int64_t disk_min_tokens() const override { return 0; }
    basalt::model::ModelSession& slot_session(int) override { std::abort(); }
    bool expert_map(int64_t&, std::vector<uint8_t>&, std::vector<uint32_t>&) override { ++maps; return false; }
    std::vector<CardFacts> card_facts() override { ++cards; return {}; }

    Flow command(const char* text) {
        in_lines.emplace_back(text);
        return dispatch();
    }
};

int main() {
    std::FILE* output = std::tmpfile();
    if (!output) return 1;
#ifdef _WIN32
    const int stdout_fd = _fileno(stdout);
    const int saved_stdout = _dup(stdout_fd);
    if (saved_stdout < 0 || _dup2(_fileno(output), stdout_fd) < 0) return 1;
#else
    const int stdout_fd = fileno(stdout);
    const int saved_stdout = dup(stdout_fd);
    if (saved_stdout < 0 || dup2(fileno(output), stdout_fd) < 0) return 1;
#endif

    TempDirectory temp;
    basalt::program::CommonOptions options;
    basalt::core::ModelFile file;
    std::string error;
    int64_t vocab = 0;
    std::optional<basalt::program::grammar::PackVocab> tables;
    TestRuntime r(options, file, error, vocab, tables);
    if (!r.disk.open(temp.path.string(), 1, 1 << 20, error)) {
        std::fprintf(stderr, "disk store: %s\n", error.c_str());
        return 1;
    }
    r.end_idle_on_park = true;
    CHECK(r.dispatch() == Flow::next);
    CHECK(r.parks == 1 && r.spills == 1);
    r.end_idle_on_park = false;

    CHECK(r.command("STATS") == Flow::next);
    CHECK(r.stats.on && r.maps == 1 && r.cards == 1);
    r.fail_sleep = true;
    CHECK(r.command("SLEEP") == Flow::next);
    CHECK(!r.sleeping && r.sleeps == 1 && r.held_in_sleep_callback);
    r.fail_sleep = false;
    CHECK(r.command("SLEEP") == Flow::next);
    CHECK(r.sleeping && r.sleeps == 2);

    r.stats.on = false;
    const int ceiling = r.ceiling, parks = r.parks, spills = r.spills, maps = r.maps, cards = r.cards;
    CHECK(r.command("STATS") == Flow::next);
    CHECK(r.stats.on);
    r.stats.start(0);
    CHECK(r.stats.slot(0)->changed);
    r.in_eof = true;
    CHECK(r.dispatch() == Flow::quit);
    r.in_eof = false;
    CHECK(r.ceiling == ceiling && r.parks == parks && r.maps == maps && r.cards == cards);
    std::thread input([&r] {
        std::this_thread::sleep_for(std::chrono::milliseconds(1300));
        std::lock_guard<std::mutex> lock(r.in_mu);
        r.in_lines.emplace_back("BYIELD");
        r.in_cv.notify_one();
    });
    CHECK(r.dispatch() == Flow::next);
    input.join();
    CHECK(r.ceiling == ceiling && r.parks == parks && r.spills == spills && r.maps == maps && r.cards == cards);
    CHECK(r.command("GEN 1 1") == Flow::next);
    CHECK(r.sleeping && r.requests == 0);
    CHECK(r.ceiling == ceiling && r.parks == parks && r.maps == maps && r.cards == cards);
    r.fail_wake = true;
    CHECK(r.command("WAKE") == Flow::next);
    CHECK(r.sleeping && r.wakes == 1 && r.held_in_wake_callback);
    CHECK(r.ceiling == ceiling && r.parks == parks && r.maps == maps && r.cards == cards);
    CHECK(r.stats.slot(0)->changed);
    CHECK(r.command("GEN 1 1") == Flow::next);
    CHECK(r.sleeping && r.requests == 0);
    r.fail_wake = false;
    CHECK(r.command("WAKE") == Flow::next);
    CHECK(!r.sleeping && r.wakes == 2 && r.held_in_wake_callback);
    CHECK(r.cards == cards + 1);
    CHECK(!r.stats.slot(0)->changed);
    CHECK(r.command("GEN 1 1") == Flow::next);
    CHECK(r.requests == 1 && r.ceiling == ceiling + 1);

    r.bs.resize(1);
    r.bs[0].active = true;
    CHECK(r.command("SLEEP") == Flow::next);
    CHECK(!r.sleeping && r.sleeps == 2);
    r.bs[0].active = false;
    CHECK(r.command("SLEEP") == Flow::next);
    CHECK(r.sleeping);
    CHECK(r.command("QUIT") == Flow::quit);

    std::fflush(stdout);
    std::rewind(output);
    std::string text;
    char buffer[256];
    while (const size_t n = std::fread(buffer, 1, sizeof buffer, output)) text.append(buffer, n);
#ifdef _WIN32
    _dup2(saved_stdout, stdout_fd);
    _close(saved_stdout);
#else
    dup2(saved_stdout, stdout_fd);
    close(saved_stdout);
#endif
    std::fclose(output);
    CHECK(text.find("XSLOT 0 0 0 0 0 0 0 -\n") != std::string::npos);
    CHECK(text.find("ERR sleep refused\n") != std::string::npos);
    CHECK(text.find("ERR wake failed\n") != std::string::npos);
    CHECK(text.find("ERR engine is asleep\n") != std::string::npos);
    CHECK(text.find("ERR SLEEP: not while batch slots are decoding\n") != std::string::npos);
    if (failures) return 1;
    std::puts("sleep_dispatch_test: ok");
    return 0;
}
