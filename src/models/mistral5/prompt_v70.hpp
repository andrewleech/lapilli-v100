// src/models/mistral5/prompt_v70.hpp - (Lapilli, V100) the prompt path's products and routed experts on V100s.
//
// Volta's tensor cores multiply fp16 only, so every product of a chunk takes its rows in fp16 (kernels::f16_row), rounded once from the
// fp32 a norm gives, and its matrix as it lies on the card: the MXFP8 ones through prefill::v70::direct_products, the bf16 ones through
// narrow_product, the experts' MXFP4 through prefill::v70::experts.  The router reads its rows in two parts, near fp32.  A row's numbers
// depend on nothing beside it: neither the chunk's width, nor the card's tile, nor the other rows.
//
// Two V100s stage no expert: each computes the ones it holds, the second one through the tier's share (prefill::PeerShare), whose rows come back
// summed by token.  A chunk needs them all on the cards (ready()); else the prompt is read in decode windows.  One V100 reads those it holds in
// place, and those in RAM where PromptPath copies them, in two halves of a staging buffer, a layer ahead of the one that runs.
//
// A block takes them in four steps, its mixer and its shared MLP between them, so that this card waits neither for the host to sort the router's
// choices nor for the second card: route, the mixer, hand_out, own, the MLP, finish.
//
// The buffers are the path's own (Work, laid out as upstream shares them), an fp16 row in place of an MXFP8 one: twice as wide, but for
// the experts' hidden rows, of which a launch takes as many as fit.
#pragma once

#include "models/mistral5/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::mistral5 {

struct Work;
class PromptPath;

class PromptV70 {
public:
    PromptV70(Mistral5Model& m, PromptPath* path);
    ~PromptV70();
    PromptV70(const PromptV70&) = delete;
    PromptV70& operator=(const PromptV70&) = delete;

    /// The rows of a chunk at most: PromptPath::kHomeChunk, or fewer by --exp prompt_chunk_rows_v70.
    static int widest();
    /// The pinned lists of a chunk of `rows` rows.
    bool init(int rows, std::string& err);
    /// Every expert is on a card that computes it, or comes to the only card for the chunk (stages()).
    bool ready() const;
    /// One card, with experts in RAM: a chunk copies them in, however many rows it has.
    bool stages() const;
    /// The path's buffers are laid out: `act` for a product's input rows when it does not write the update, `out_act` when it does; `tok`
    /// and `map` hold a chunk's (row, slot) pairs.  False: the layout has no room for fp16 rows.
    bool open(const Work& w, uint16_t* act, uint16_t* out_act, int32_t* tok, int32_t* map);

    /// PromptPath's entries of the same names.
    void mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st);
    void gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld, cudaStream_t st);
    void mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st);
    /// The routed experts of the rows' normed inputs `x` into `out` [rows][n_embd], which is theirs from route to finish.
    /// The router's choices, on their way to the host, and the experts' input, on its way to the second card.
    void route(const MoeWeights& mw, const float* x, int rows, float* out, cudaStream_t st);
    /// The host waits for the choices and lists each card's rows; the second card starts on its own.
    void hand_out(cudaStream_t st);
    /// This card's experts, summed by token.  They take the room of `proj` and, on the shared layout, of the update.
    void own(cudaStream_t st);
    /// With the second card's sums: their norm and the projection back.
    void finish(cudaStream_t st);

private:
    struct Lists;
    Mistral5Model& m_;
    PromptPath* path_ = nullptr;
    std::unique_ptr<Lists> l_;
    const Work* w_ = nullptr;
    uint16_t *act_ = nullptr, *out_act_ = nullptr;
    int32_t *tok_ = nullptr, *map_ = nullptr;
    int64_t hidden_rows_ = 0;   // the experts' hidden rows a launch has room for
    bool told_ = false;         // the log has said that a prompt is read in chunks
};

}  // namespace basalt::models::mistral5
