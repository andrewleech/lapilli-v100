// src/dense/session_batch_pick.cpp - a batch window's picks and recurrent-state commits, one launch each for its sessions.
#include "session_internal.hpp"

namespace basalt::dense {

void commit_windows(Model& m, const CommitJob* jobs, int n_jobs, kernels::GdnCommitRow* table, cudaStream_t s) {
    if (m.n_gdn == 0 || n_jobs <= 0) return;
    kernels::GdnCommitRow rows[kernels::kWindowSegsMax];
    int max_n = 0;
    bool conv_only = true;
    for (int i = 0; i < n_jobs; ++i) {
        const kernels::GdnCommitLayers a = commit_args(m, *jobs[i].st);
        rows[i] = {a.state, a.h, a.qkv, a.gate, a.beta, jobs[i].n, jobs[i].conv_only ? 1 : 0};
        max_n = std::max(max_n, jobs[i].n);
        conv_only = conv_only && jobs[i].conv_only;
    }
    cudaMemcpyAsync(table, rows, (size_t) n_jobs * sizeof(kernels::GdnCommitRow), cudaMemcpyHostToDevice, s);
    kernels::GdnCommitLayers a = commit_args(m, *jobs[0].st);
    a.conv_only = conv_only ? 1 : 0;
    kernels::gdn_commit_layers_rows(a, table, n_jobs, s, 64, max_n);
    record_commit(m, s);
}

// The tables of a batch this session leads: its commit rows, pick rows and picks on the card, the picks on the host.
// False when they cannot be had: each session then commits and draws on its own.
bool Session::batch_tables() {
    if (d_commit_) return true;
    const core::OnDevice on(m_.dev);
    const size_t rows = (size_t) m_.rows;
    const size_t commit_bytes = (size_t) kernels::kWindowSegsMax * sizeof(kernels::GdnCommitRow);
    void* v = nullptr;
    if (h_batch_picks_ == nullptr &&
        cudaHostAlloc((void**) &h_batch_picks_, rows * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMalloc(&v, commit_bytes + rows * (sizeof(float*) + sizeof(int32_t))) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    owned_.emplace_back(v);
    d_commit_ = (kernels::GdnCommitRow*) v;
    d_pick_rows_ = (const float**) ((uint8_t*) v + commit_bytes);
    d_batch_picks_ = (int32_t*) (d_pick_rows_ + rows);
    return true;
}

// Draws greedily with nothing that changes a row's logits first (no tree, penalties, bias or mask).
bool Session::plain_greedy() const {
    return !batch_use_tree_ && (sampling_.greedy || sampling_.temperature <= 0.0f) && history_len_ == 0 &&
           sampling_.logit_bias == nullptr && sampling_.allow_mask == nullptr;
}

// The greedy segments' picks in one launch over their rows; the others draw on their own.
bool Session::batch_draw_all(const model::BatchView& v, const int32_t** picks, std::string& err) {
    pick_rows_.clear();
    for (int i = 0; i < v.n; ++i) {
        Session& se = *static_cast<Session*>(v.ss[i]);
        const int head = v.head[i];
        if (head == 0) continue;
        if (se.plain_greedy()) {
            picks[i] = h_batch_picks_ + pick_rows_.size();
            for (int t = v.reqs[i].n_tokens - head; t < v.reqs[i].n_tokens; ++t)
                pick_rows_.push_back(se.st_.logits + (size_t) t * g_.n_vocab);
        } else if ((picks[i] = se.batch_draw(v, i, err)) == nullptr) {
            return false;
        }
    }
    if (pick_rows_.empty()) return true;
    const int rows = (int) pick_rows_.size();
    cudaMemcpyAsync(d_pick_rows_, pick_rows_.data(), (size_t) rows * sizeof(float*), cudaMemcpyHostToDevice, v.stream);
    kernels::sample_greedy_rows(d_pick_rows_, rows, g_.n_vocab, d_batch_picks_, v.stream);
    cudaMemcpyAsync(h_batch_picks_, d_batch_picks_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, v.stream);
    return true;
}

// This card's commit of the last window's first n rows, on its side stream.
void Session::launch_commit(int n, bool conv_only) {
    cudaEventRecord(st_.fork, st_.stream);
    cudaStreamWaitEvent(st_.side, st_.fork, 0);
    commit_window(m_, st_, n, st_.side, conv_only);
    cudaEventRecord(st_.join, st_.side);
    commit_pending_ = true;
}

// The commits of k sessions as one launch on the first one's side stream, each joined by its own event.
void Session::commit_due(Session* const* due, const CommitJob* jobs, int k) {
    if (k == 1 || !due[0]->batch_tables()) {
        for (int i = 0; i < k; ++i) due[i]->launch_commit(jobs[i].n, jobs[i].conv_only);
        return;
    }
    const cudaStream_t side = due[0]->st_.side;
    for (int i = 0; i < k; ++i) {
        cudaEventRecord(due[i]->st_.fork, due[i]->st_.stream);
        cudaStreamWaitEvent(side, due[i]->st_.fork, 0);
    }
    commit_windows(due[0]->m_, jobs, k, due[0]->d_commit_, side);
    for (int i = 0; i < k; ++i) {
        cudaEventRecord(due[i]->st_.join, side);
        due[i]->commit_pending_ = true;
    }
}

}  // namespace basalt::dense
