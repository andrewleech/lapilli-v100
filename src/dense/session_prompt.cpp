// src/dense/session_prompt.cpp - a dense session's prompt: its chunks, an image's encoding and its rows.
#include "session_internal.hpp"
#ifdef BASALT_ENCODER_TEST_BARRIER
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#endif

namespace basalt::dense {

#ifdef BASALT_ENCODER_TEST_BARRIER
// the test holds a prepared image while it measures this session's releasable physical KV.
static void encoder_test_barrier(size_t need, const core::PooledKv& kv, const core::SharedKvPool& pool) {
    const char* path = std::getenv("BASALT_TEST_ENCODER_BARRIER");
    if (!path || !*path) return;
    const std::string ready = std::string(path) + ".ready", temp = ready + ".tmp", go = std::string(path) + ".go";
    if (std::FILE* f = std::fopen(go.c_str(), "r")) { std::fclose(f); return; }
    if (std::FILE* f = std::fopen(temp.c_str(), "wx")) {
        std::fprintf(f, "%zu %llu\n", need, (unsigned long long) kv.device_reclaimable(pool));
        if (std::fclose(f) != 0 || std::rename(temp.c_str(), ready.c_str()) != 0) return;
    } else return;
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(300);
    while (std::chrono::steady_clock::now() < until) {
        if (std::FILE* f = std::fopen(go.c_str(), "r")) { std::fclose(f); return; }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}
#endif

Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens == 0) return {};
    const core::OnDevice on(m_.dev);   // the read may run on a worker thread (beside other sessions' windows)
    if (Result b = kv_back(r.pos + r.n_tokens); !b.ok()) return b;
    if (r.n_tokens < 0 || r.pos < 0 || r.pos + r.n_tokens > m_.o.max_context) return fail(m_.o.arch + ": the prompt passes the context");
    if (Result s = settle(r.pos); !s.ok()) return s;
    if (m_.split && !drafter_) {   // the layer split: the chunks pipelined over the two cards
        std::string err;
        if (!split_read(m_, st_, r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) return fail(err);
        return {};
    }
    if (m_.prompt_split) {   // a long prompt across the cards (the prompt split)
        std::string err;
        if (prompt_split_read(*m_.prompt_split, m_, st_, r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) return {};
        if (!err.empty()) return fail(err);
    }
    // the chunks run on the model's prompt stream (the lowest priority: decode windows of other sessions may run beside
    // them), after whatever the session queued; the session's own stream waits for them
    const cudaStream_t ps = m_.pre_stream;
    cudaEventRecord(m_.pre_in, st_.stream);
    cudaStreamWaitEvent(ps, m_.pre_in, 0);
    struct OnPrompt {
        SessionState& st;
        Model& m;
        cudaStream_t own, ps;
        ~OnPrompt() {
            cudaEventRecord(m.pre_out, ps);
            cudaStreamWaitEvent(own, m.pre_out, 0);
            st.stream = own;
        }
    } on_prompt{st_, m_, st_.stream, ps};
    st_.stream = ps;
    std::vector<int32_t> pos3;
    if (std::string e; !m_.ensure_chunk(e)) return fail(e);   // sets m_.chunk
    for (int at = 0; at < r.n_tokens;) {
        // the canonical chunk grid: a chunk ends at the next multiple of the chunk of the absolute position, or at the end of
        // the read, so a prompt's chunks are the same however its reads are cut (a resumed read, a batch admission's)
        const int64_t p = r.pos + at;
        const int n = (int) std::min<int64_t>(m_.chunk - p % m_.chunk, r.n_tokens - at);
        pos3.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) pos3[(size_t) t * 3] = pos3[(size_t) t * 3 + 1] = pos3[(size_t) t * 3 + 2] = (int32_t) (p + t + st_.rope_delta);
        std::string err;
        if (!forward_chunk(m_, st_, r.tokens + at, nullptr, n, p, pos3.data(), err, r.beside)) return fail(err);
        if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        at += n;
        if (r.progress) r.progress(at);
        if (at < r.n_tokens && r.stop && r.stop()) break;
    }
    return {};
}

Result Session::encode_image(const uint8_t* data, size_t bytes, const vision::ImageSizing& sizing, std::vector<float>& rows, int& n_rows,
                             model::ImageGrid& grid) {
    if (!m_.encoder) return {Status::NotImplemented, m_.o.arch + ": started without --vision"};
    const core::OnDevice on(m_.dev);   // the encode may run on a worker thread (beside the slots' windows)
    vision::Geometry geo;
    if (g_.n_embd == 1024) geo.max_tokens = 16384;   // OvisOCR (Qwen3.5-0.8B): its processor's 16,777,216 pixels
    vision::Image canvas;
    std::string err;
    if (!vision::read_canvas(data, bytes, geo, sizing, canvas, err)) return fail(err);
    const vision::Size sz{canvas.w, canvas.h};
    std::vector<float> patches;
    vision::patchify(canvas, geo, patches);
    if (Result r = encode_patches(patches, sz.w, sz.h, rows); !r.ok()) return r;
    n_rows = (int) (rows.size() / (size_t) g_.n_embd);
    grid = {sz.w / (geo.patch * geo.merge), sz.h / (geo.patch * geo.merge), sz.w, sz.h};
    return {};
}

Result Session::encode_patches(const std::vector<float>& patches, int w, int h, std::vector<float>& rows) {
    if (!m_.encoder) return {Status::NotImplemented, m_.o.arch + ": started without --vision"};
    std::string err;
    const int tokens = (w / 16) * (h / 16) / 4;
#ifdef BASALT_ENCODER_TEST_BARRIER
    const size_t need = m_.encoder->arena_bytes(tokens);
    if (!m_.enc_arena || m_.enc_bytes < need) encoder_test_barrier(need, st_.pooled, m_.kv_pool);
#endif
    bool out_of_memory = false;
    if (!m_.vision_attach(tokens, err, out_of_memory))
        return {out_of_memory ? Status::ResourceExhausted : Status::Error, err,
                out_of_memory ? m_.encoder->arena_bytes(tokens) : 0};
    if (!m_.encoder->encode(patches, vision::Size{w, h}, rows)) return fail("the vision encoder failed: " + m_.encoder->last_error());
    return {};
}

Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid image_grid,
                                   const model::PrefillCallbacks&) {
    if (n_rows == 0) return {};
    if (n_rows < 0 || pos < 0 || pos + n_rows > m_.o.max_context) return fail(m_.o.arch + ": the image passes the context");
    if (Result b = kv_back(pos + n_rows); !b.ok()) return b;
    if (Result s = settle(pos); !s.ok()) return s;
    // one grid of merged rows: row j at (t, h, w) = (p, p + j / nx, p + j % nx), the text after it at p + max(nx, ny)
    const int64_t p = pos + st_.rope_delta;
    const int nx = image_grid.nx > 0 ? image_grid.nx : 0, ny = image_grid.ny > 0 ? image_grid.ny : 0;
    const bool grid = nx > 0 && ny > 0 && (int64_t) nx * ny == n_rows;
    std::vector<int32_t> pos3;
    if (std::string e; !m_.ensure_chunk(e)) return fail(e);   // sets m_.chunk
    for (int at = 0; at < n_rows;) {
        const int n = std::min(m_.chunk, n_rows - at);
        pos3.resize((size_t) n * 3);
        for (int t = 0; t < n; ++t) {
            const int j = at + t;
            pos3[(size_t) t * 3] = (int32_t) (grid ? p : p + j);
            pos3[(size_t) t * 3 + 1] = (int32_t) (grid ? p + j / nx : p + j);
            pos3[(size_t) t * 3 + 2] = (int32_t) (grid ? p + j % nx : p + j);
        }
        std::string err;
        if (!forward_chunk(m_, st_, nullptr, rows + (size_t) at * g_.n_embd, n, pos + at, pos3.data(), err)) return fail(err);
        if (cudaStreamSynchronize(st_.stream) != cudaSuccess) return fail(m_.o.arch + ": " + cudaGetErrorString(cudaGetLastError()));
        at += n;
    }
    if (grid) st_.rope_delta += std::max(nx, ny) - n_rows;
    return {};
}

size_t Session::running_bytes() const {
    size_t ng = (size_t) m_.n_gdn;
    for (const Model* c = m_.split_model; c != nullptr; c = c->split_model) ng += (size_t) c->n_gdn;
    return kHeadBytes + ng * st_.gdn_floats * 4 + (drafter_ ? (size_t) g_.n_embd * 4 : 0) +
           (block_ ? st_.dk.size() * 2 * block_ring_bytes() : 0);
}

}  // namespace basalt::dense
