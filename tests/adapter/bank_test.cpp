// tests/adapter/bank_test.cpp - (Lapilli) what a start asks of each card before it serves adapters: a card that runs layers holds
// all their factors; a card that only runs routed experts (--gpu-mode peer) holds the experts' alone, and nothing is missing from
// it when no adapter has any (Basalt #5223: the start was refused). Files written here; needs a card (exit 77 without).
#include "basalt/adapter/bank.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace ad = basalt::adapter;
namespace fs = std::filesystem;

namespace {

constexpr int kIn = 8, kOut = 16, kRank = 2, kExperts = 3;

int g_fail = 0;
/// `run` gives its verdict and leaves its line in `err`, which a failure prints.
template <class Run> void check(const char* what, const Run& run) {
    std::string err;
    const bool ok = run(err);
    if (!ok) ++g_fail;
    std::printf("  %-90s %s%s\n", what, ok ? "ok" : "FAIL ", ok ? "" : err.c_str());
}
bool has(const std::string& err, const char* line) { return err.find(line) != std::string::npos; }

template <class V> void put(std::string& b, V v) { b.append(reinterpret_cast<const char*>(&v), sizeof v); }
void put(std::string& b, const char* s) { const std::string t = s; put<uint64_t>(b, t.size()); b += t; }

/// A LoRA GGUF of rank 2: the dense projection of layer 0, and with `experts` every routed expert's down projection of layer 1.
std::string file(const fs::path& p, bool experts) {
    struct Tensor { std::string name; std::vector<uint64_t> dims; };
    std::vector<Tensor> ts{{"blk.0.attn_q.weight.lora_a", {kIn, kRank}}, {"blk.0.attn_q.weight.lora_b", {kRank, kOut}}};
    if (experts) {
        ts.push_back({"blk.1.ffn_down_exps.weight.lora_a", {kIn, kRank, kExperts}});
        ts.push_back({"blk.1.ffn_down_exps.weight.lora_b", {kRank, kOut, kExperts}});
    }
    std::string b = "GGUF", data;
    put<uint32_t>(b, 3);
    put<uint64_t>(b, ts.size());
    put<uint64_t>(b, 4);
    for (const auto& [key, value] : {std::pair{"general.architecture", "tiny"}, std::pair{"general.type", "adapter"}, std::pair{"adapter.type", "lora"}}) {
        put(b, key);
        put<uint32_t>(b, 8);   // a string
        put(b, value);
    }
    put(b, "adapter.lora.alpha");
    put<uint32_t>(b, 6);   // FP32
    put<float>(b, 2.0f);
    for (const Tensor& t : ts) {
        put(b, t.name.c_str());
        put<uint32_t>(b, (uint32_t) t.dims.size());
        uint64_t n = 1;
        for (const uint64_t d : t.dims) { put<uint64_t>(b, d); n *= d; }
        put<uint32_t>(b, 0);   // FP32
        put<uint64_t>(b, data.size());
        for (uint64_t i = 0; i < n; ++i) put<float>(data, 0.25f + (float) (i % 7));
        data.resize((data.size() + 31) / 32 * 32, '\0');
    }
    b.resize((b.size() + 31) / 32 * 32, '\0');
    std::ofstream(p, std::ios::binary) << b << data;
    return p.string();
}

ad::Places places() {
    ad::Places p;
    p.archs = {"tiny"};
    p.list.resize(2);
    for (int l = 0; l < 2; ++l) {
        ad::Place& q = p.list[(size_t) l];
        q.layer = l;
        q.in = kIn;
        q.out = kOut;
        q.experts = l == 0 ? 0 : kExperts;
        q.gguf = {{l == 0 ? "blk.0.attn_q.weight" : "blk.1.ffn_down_exps.weight", 0, 0, 0, 0, {}, {}}};
    }
    return p;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return 77;
    const fs::path dir = fs::temp_directory_path() / ("adapter_bank_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const std::string dense = file(dir / "dense.gguf", false), all = file(dir / "all.gguf", true);
    using Err = std::string&;
    {
        ad::Bank bank;
        check("an adapter without factors for routed experts", [&](Err e) { return bank.read(places(), {{"d", {{dense}}}}, e) && !bank.experts(); });
        check("a card that runs the layers lacks its factors before they are there",
              [&](Err e) { return !bank.holds(0, 2, true, e) && has(e, "runs layer 0 without the factors of adapter d"); });
        check("a card that only runs routed experts lacks nothing", [&](Err e) { return bank.holds_experts(0, 2, e); });
        check("nor once a start has given it what it runs", [&](Err e) { return bank.upload_experts(0, 2, e) && bank.holds_experts(0, 2, e); });
        check("the first card, with its factors", [&](Err e) { return bank.upload(e) && bank.holds(0, 2, true, e); });
    }
    {
        ad::Bank bank;
        check("beside one with factors for them", [&](Err e) { return bank.read(places(), {{"d", {{dense}}}, {"e", {{all}}}}, e) && bank.experts(); });
        check("the card that runs them lacks them before they are there",
              [&](Err e) { return !bank.holds_experts(0, 2, e) && has(e, "runs layer 1 without the factors of adapter e"); });
        check("only those of the layers it runs", [&](Err e) { return bank.holds_experts(0, 1, e); });
        check("and holds them after", [&](Err e) { return bank.upload_experts(0, 2, e) && bank.holds_experts(0, 2, e); });
    }
    std::error_code gone;
    fs::remove_all(dir, gone);
    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}
