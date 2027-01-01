// include/basalt/core/capture_or_direct.hpp - work captured as a CUDA graph, or launched without one when the card has no memory for it.
//
// (Lapilli) A graph takes device memory of its own, a few MiB a window on a V100, and a card filled to its reserve can have none left. The
// capture then fails with cudaErrorMemoryAllocation, and nothing of the captured work has run: the same launches made one by one give the
// same numbers, a little later. A window that failed there instead ended the engine with every request it ran.
#pragma once

#include <cuda_runtime.h>

#include <string>

#include "basalt/core/window_sync.hpp"

namespace basalt::core {

/// Captured: the graph holds the work. Direct: the card has no memory for the graph. Failed: `err` says why.
enum class CaptureRun { Captured, Direct, Failed };

/// Captures what `body` launches into `stream` as `graph`, for later launches: nothing of it runs. Direct: the capture found no device
/// memory at its start or end; `recover` cleared up (the error is still the thread's last one, and a later check would take it for its own).
template <class Graph, class Stream, class Body, class Recover>
CaptureRun capture_only(Graph& graph, Stream stream, Body&& body, Recover&& recover, std::string& err) {
    bool captured = graph.begin(stream, err);
    if (captured) {
        body();
        captured = graph.end(stream, err);
    }
    if (captured) return CaptureRun::Captured;
    if (graph.status() != cudaErrorMemoryAllocation) return CaptureRun::Failed;
    err.clear();
    return recover(err) ? CaptureRun::Direct : CaptureRun::Failed;
}

/// The same for work to run now. Captured: `graph` has run. Direct: `body` ran without a graph. A launch that fails stays a failure,
/// whatever its code: its work may have been submitted.
template <class Graph, class Stream, class Body, class Recover>
CaptureRun capture_or_direct(Graph& graph, Stream stream, Body&& body, Recover&& recover, std::string& err) {
    const CaptureRun made = capture_only(graph, stream, body, recover, err);
    if (made == CaptureRun::Captured) return graph.launch(stream, err) ? made : CaptureRun::Failed;
    if (made == CaptureRun::Direct) body();
    return made;
}

/// The usual `recover`: the error taken back and the stream drained; false when the stream itself failed.
inline bool capture_dropped(cudaStream_t stream, std::string& err) {
    (void) cudaGetLastError();
    const cudaError_t rc = cudaStreamSynchronize(stream);
    if (rc != cudaSuccess) err = cudaGetErrorString(rc);
    return rc == cudaSuccess;
}

/// The launches that go without a try at a capture once one found no memory: a try costs the host the launches a second time, and room
/// that comes back (a conversation that ended, a buffer given back) is used again when they have passed.
class GraphPause {
public:
    explicit GraphPause(int launches) : launches_(launches) {}
    /// Whether this launch goes without a try (one fewer left).
    bool take() { return left_ > 0 && left_-- > 0; }
    /// A capture found no memory. True the first time, for the owner's one warning.
    bool start() {
        left_ = launches_;
        const bool first = !told_;
        told_ = true;
        return first;
    }
    /// Graphs were given back: the next launch may try again.
    void reset() { left_ = 0; }

private:
    int launches_, left_ = 0;
    bool told_ = false;
};

/// A bare `cudaGraphExec_t` as the graph of the two calls above; null after a capture that failed.
class ExecCapture {
public:
    explicit ExecCapture(cudaGraphExec_t& exec) : exec_(exec) {}
    bool begin(cudaStream_t s, std::string& err) {
        return took("begin a graph capture", cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed), err);
    }
    bool end(cudaStream_t s, std::string& err) {
        cudaGraph_t graph = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &graph);
        if (e == cudaSuccess) e = cudaGraphInstantiateWithFlags(&exec_, graph, 0);
        if (graph) cudaGraphDestroy(graph);
        if (e != cudaSuccess) exec_ = nullptr;
        return took("graph capture", e, err);
    }
    bool launch(cudaStream_t s, std::string& err) const {
        const cudaError_t e = window_sync::timed_graph_launch(exec_, s);
        if (e != cudaSuccess) err = std::string("graph launch: ") + cudaGetErrorString(e);
        return e == cudaSuccess;
    }
    /// The CUDA status `begin` or `end` last failed in.
    cudaError_t status() const { return status_; }

private:
    bool took(const char* what, cudaError_t e, std::string& err) {
        status_ = e;
        if (e != cudaSuccess) err = std::string(what) + ": " + cudaGetErrorString(e);
        return e == cudaSuccess;
    }
    cudaGraphExec_t& exec_;
    cudaError_t status_ = cudaSuccess;
};

}  // namespace basalt::core
