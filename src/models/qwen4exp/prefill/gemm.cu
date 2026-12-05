// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/f16_bits.hpp"   // f16_from_f32
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>


#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <vector>
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"


namespace basalt::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void note(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, (int) s);
}


// BF16 bits to FP16 through Basalt's own f16_from_f32 (f16_bits.hpp): a finite value saturated at +-65504 (exact for |x|
// in [2^-14, 65504]; smaller ones become subnormal), a NaN or an inf kept as is
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = __uint_as_float((uint32_t) in[i] << 16);
        out[i] = basalt::kernels::f16_from_f32(isfinite(v) ? fminf(fmaxf(v, -65504.0f), 65504.0f) : v);
    }
}
void bf16_to_f16(const uint16_t* in, void* out, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    bf16_to_f16_kernel<<<(unsigned) (b < 4096 ? b : 4096), 256, 0, (cudaStream_t) stream>>>(in, (uint16_t*) out, n);
}
// a Volta card (sm_70 to sm_74, no BF16 tensor cores) and BASALT_BF16_F16 is not 0; read once per device
bool bf16_as_f16_here() {
    static const bool off = [] {
        const char* e = std::getenv("BASALT_BF16_F16");
        return e != nullptr && e[0] == '0';
    }();
    if (off) return false;
    static std::atomic<int> cc[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        cudaGetLastError();
        return false;
    }
    int c = cc[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        c = 10 * major + minor;
        cc[dev].store(c, std::memory_order_release);
    }
    return c >= 70 && c < 75;
}
constexpr int64_t kF16RowElems = (int64_t) 1 << 23;   // X's FP16 image: 8 Mi elements (16 MiB) per block of rows

// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  A shape whose algorithm is not valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

// (Lapilli) The pinned algorithm fixes a token's bits; it need not be the only kernel that gives them.  Chosen for 512 rows,
// its tile is slow at other widths, and a V100 reads a prompt in chunks of 1 to 32768 rows: at 64 rows the output projection
// (2048 x 4096) takes 97 us pinned against 63 us for a smaller tile, at 16384 rows 4.1 ms against 3.2 ms for a larger one.
// So each width class (the next power of two) may run another algorithm: the first split-K 1 algorithm cuBLAS ranks for the
// class's widest launch, when it gives the pinned one's bits and is faster at the class's narrowest launch.  Both are checked
// once, at the class's first launch, on that launch's own rows: the bits word for word on the card (its first rows, at most
// 256, into the workspace), the time by running both over the narrowest width into the launch's own output, which the launch
// then writes again.  On a Volta card every split-K 1 tensor-core kernel sums K in the same order: the tile changes, the bits
// do not.  An algorithm whose bits differ, that is not faster, or that a width rejects, leaves the pinned one there.  Gates,
// read once (--exp): prefill_width_algo=0 runs the pinned algorithm at every width, as upstream; prefill_pin=0 runs
// cublasGemmEx at every width, as before #132 (a token's bits then depend on its chunk's width).
bool pin_on() {
    static const bool on = basalt::core::exp_flag("prefill_pin", 1) != 0;
    return on;
}
bool width_algo_on() {
    static const bool on = basalt::core::exp_flag("prefill_width_algo", 1) != 0;
    return on;
}
constexpr int64_t kCompareRows = 256;   // the rows both algorithms run to compare their bits
constexpr float kFasterBy = 0.97f;       // a class's algorithm runs only at 3 % or more under the pinned one's time

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<int64_t, std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t>> bc;   // T -> (X, Y)
    // (Lapilli) the algorithms cuBLAS ranked first for a width class, compared once with the pinned one; and for each class
    // the one it runs (an index into `alts`, -1: the pinned algorithm)
    struct Alt {
        cublasLtMatmulAlgo_t algo{};
        size_t need_ws = 0;
        bool same = false;            // the pinned algorithm's bits, word for word
    };
    std::vector<Alt> alts;
    std::map<int64_t, int> by_class;
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) PIN_T, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) PIN_T, ldy) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    bool found = false;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    for (int i = 0; ok && i < got && !found; i++) {    // the best that keeps the K reduction in one pass
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1) {
            p.algo = rs[i].algo;
            p.need_ws = rs[i].workspaceSize;
            found = true;
        }
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    ok = ok && found;                       // no split-K 1 candidate: every width takes cublasGemmEx
    for (int64_t t : PIN_PROBE) {           // the same algorithm has to be valid at every width
        if (!ok) break;
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        if (cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) != CUBLAS_STATUS_SUCCESS) {
            ok = false;
        } else {
            cublasLtMatmulHeuristicResult_t chk{};
            ok = cublasLtMatmulAlgoCheck(g_pin_lt, p.op, p.a, bt, ct, ct, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS;
        }
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
    }
    p.ok = ok;
    if (!ok)
        basalt::log::warn("basalt", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts of one width of a shape, made once.
std::pair<cublasLtMatrixLayout_t, cublasLtMatrixLayout_t> pinned_layouts(Pinned& p, int type, int64_t N, int64_t K, int64_t T,
                                                                        int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (const auto it = p.bc.find(T); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {nullptr, nullptr};
    }
    return p.bc.emplace(T, std::make_pair(b, c)).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

// (Lapilli) A launch's width class: the next power of two, up to 65536 rows (a class c holds the launches of c/2 + 1 to c rows).
int64_t width_class(int64_t T) {
    int64_t c = 1;
    while (c < T && c < 65536) c <<= 1;
    return c;
}

__global__ void words_differ_kernel(const uint32_t* __restrict__ a, const uint32_t* __restrict__ b, int64_t n, int* flag) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        if (a[i] != b[i]) {
            atomicOr(flag, 1);
            return;
        }
}

// (Lapilli) Does `alt` give the pinned algorithm's bits?  Both run this launch's first rows (its W and X) into the workspace,
// past what either algorithm asks of it, and the two outputs are compared word for word on the card; the answer comes back
// in one wait on the stream.  Any doubt (a stream being captured, outputs the workspace cannot hold, a status, a CUDA error)
// answers no.
bool same_bits(cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, const Pinned& p, const Pinned::Alt& alt,
               int type, const void* X, const void* W, int64_t T, int64_t N, int64_t K) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    const int64_t R = std::min<int64_t>(T, kCompareRows);
    const size_t need = std::max(p.need_ws, alt.need_ws);
    const size_t off = (need + 255) & ~(size_t) 255;
    const size_t y_bytes = (size_t) R * (size_t) N * sizeof(float);
    if (ws == nullptr || off + 2 * y_bytes + sizeof(int) > ws_bytes) return false;
    float* y0 = (float*) (ws + off);
    float* y1 = y0 + (size_t) R * (size_t) N;
    int* flag = (int*) (y1 + (size_t) R * (size_t) N);
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmulHeuristicResult_t chk{};
    bool ok = cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) R, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) R, N) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, &alt.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmul(lt, p.op, &alpha, W, p.a, X, b, &beta, y0, c, y0, c, &p.algo, ws, need, st) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmul(lt, p.op, &alpha, W, p.a, X, b, &beta, y1, c, y1, c, &alt.algo, ws, need, st) ==
                  CUBLAS_STATUS_SUCCESS &&
              cudaMemsetAsync(flag, 0, sizeof(int), st) == cudaSuccess;
    int differ = 1;
    if (ok) {
        const int64_t n = R * N;
        const int64_t blocks = std::min<int64_t>((n + 255) / 256, 1024);
        words_differ_kernel<<<(unsigned) blocks, 256, 0, st>>>((const uint32_t*) y0, (const uint32_t*) y1, n, flag);
        ok = cudaGetLastError() == cudaSuccess &&
             cudaMemcpyAsync(&differ, flag, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
             cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    if (!ok) (void) cudaGetLastError();
    return ok && differ == 0;
}

// (Lapilli) Keeps the stream busy for `cycles` while the host queues a timed launch, so its first event marks the launch's
// start, not the host's time to queue it.
__global__ void hold_kernel(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
}
constexpr long long kHoldCycles = 200000;   // about 130 us at a V100's clock: longer than the host takes to queue the launch

// (Lapilli) The time of each algorithm over R rows of X into Y (Y's rows ldy apart): one launch each to warm them, then three
// each in turn, each behind hold_kernel, the least kept (ms[0] the pinned one's, ms[1] alt's).  `need` bytes of the workspace
// are the algorithms'.  False on any doubt (a status, a CUDA error).
bool time_both(cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t need, const Pinned& p, const Pinned::Alt& alt, int type,
               const void* X, const void* W, float* Y, int64_t R, int64_t N, int64_t K, int64_t ldy, float ms[2]) {
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmulHeuristicResult_t chk{};
    const cublasLtMatmulAlgo_t* algo[2] = {&p.algo, &alt.algo};
    bool ok = cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) R, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) R, ldy) == CUBLAS_STATUS_SUCCESS &&
              cudaEventCreate(&e0) == cudaSuccess && cudaEventCreate(&e1) == cudaSuccess;
    for (int i = 0; ok && i < 2; ++i)
        ok = cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, algo[i], &chk) == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= need;
    for (int r = 0; ok && r < 4; ++r)   // round 0 warms both
        for (int i = 0; ok && i < 2; ++i) {
            float t = 0.0f;
            hold_kernel<<<1, 1, 0, st>>>(kHoldCycles);
            ok = cudaGetLastError() == cudaSuccess && cudaEventRecord(e0, st) == cudaSuccess &&
                 cublasLtMatmul(lt, p.op, &alpha, W, p.a, X, b, &beta, Y, c, Y, c, algo[i], ws, need, st) ==
                     CUBLAS_STATUS_SUCCESS &&
                 cudaEventRecord(e1, st) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
                 cudaEventElapsedTime(&t, e0, e1) == cudaSuccess;
            if (ok && r > 0) ms[i] = r == 1 ? t : std::min(ms[i], t);
        }
    if (e0 != nullptr) cudaEventDestroy(e0);
    if (e1 != nullptr) cudaEventDestroy(e1);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    if (!ok) (void) cudaGetLastError();
    return ok;
}

// (Lapilli) Is `alt` faster than the pinned algorithm at both ends of the class `cls`, this launch's T rows among them?  Its
// narrowest launch (cls/2 + 1 rows) runs on this launch's own rows (its X, into its own output Y, which the launch writes
// again right after: the caller keeps beta at 0); its widest (cls rows) on them too when the launch has them all, else on
// rows carved from the workspace past what the algorithms ask of it (their values do not change a tensor-core launch's time)
// when they fit there, else at the launch's own width.  At each end `alt` must take at most kFasterBy of the pinned one's
// time.  ms: the pinned and alt times at the narrowest end, then at the widest.  Any doubt (a stream being captured, a
// status, a CUDA error) answers no.
bool faster_there(cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, const Pinned& p, const Pinned::Alt& alt,
                  int type, const void* X, const void* W, float* Y, int64_t cls, int64_t T, int64_t N, int64_t K, int64_t ldy,
                  float ms[4], int64_t ends[2]) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }
    const size_t need = std::max(p.need_ws, alt.need_ws);
    ends[0] = std::min<int64_t>(cls / 2 + 1, T);
    ends[1] = T;
    const void* xw = X;
    float* yw = Y;
    int64_t ldw = ldy;
    if (T < cls) {   // the widest end in the workspace, when it fits there
        const size_t off = (need + 255) & ~(size_t) 255;
        const size_t xb = ((size_t) cls * (size_t) K * 2 + 255) & ~(size_t) 255;
        const size_t yb = (size_t) cls * (size_t) N * sizeof(float);
        if (ws != nullptr && off + xb + yb <= ws_bytes) {
            xw = ws + off;
            yw = (float*) (ws + off + xb);
            ldw = N;
            ends[1] = cls;
        }
    }
    if (!time_both(lt, st, ws, need, p, alt, type, X, W, Y, ends[0], N, K, ldy, ms) ||
        !time_both(lt, st, ws, need, p, alt, type, xw, W, yw, ends[1], N, K, ldw, ms + 2))
        return false;
    return ms[1] <= ms[0] * kFasterBy && ms[3] <= ms[2] * kFasterBy;
}

// (Lapilli) The algorithm a launch of T rows runs instead of the pinned one, decided at its width class's first launch:
// cuBLAS's ranking for the class's widest launch on the card that defines the bits, its first split-K 1 algorithm; taken when
// it is not the pinned one, gives the pinned one's bits (said once if not) and is faster at both ends of the class.
// true: `out` runs the launch.  A stream being captured decides nothing (the pinned algorithm runs, the class stays open).
bool width_choice(Pinned& p, cublasLtHandle_t lt, cudaStream_t st, uint8_t* ws, size_t ws_bytes, int type, const void* X,
                  const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, cublasLtMatmulAlgo_t& out) {
    const int64_t cls = width_class(T);
    std::lock_guard<std::mutex> lk(g_pin_mu);
    auto it = p.by_class.find(cls);
    if (it == p.by_class.end()) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
        int pick = -1;
        int cur = 0;
        cudaGetDevice(&cur);
        cudaSetDevice(0);
        cublasLtMatrixLayout_t b = nullptr, c = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulHeuristicResult_t rs[16]{};
        int got = 0;
        const bool ok =
            g_pin_lt != nullptr &&
            cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) cls, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) cls, ldy) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
        if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        cudaSetDevice(cur);
        int first = -1;   // the first split-K 1 algorithm cuBLAS ranks there
        for (int i = 0; ok && i < got && first < 0; i++) {
            int sp = 0;
            size_t ret = 0;
            if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws_bytes &&
                cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                    CUBLAS_STATUS_SUCCESS &&
                sp == 1)
                first = i;
        }
        if (first >= 0 && std::memcmp(&rs[first].algo, &p.algo, sizeof p.algo) != 0) {   // the pinned one leads: nothing to do
            size_t j = 0;
            while (j < p.alts.size() && std::memcmp(&p.alts[j].algo, &rs[first].algo, sizeof rs[first].algo) != 0) j++;
            if (j == p.alts.size()) {
                Pinned::Alt a;
                a.algo = rs[first].algo;
                a.need_ws = rs[first].workspaceSize;
                a.same = same_bits(lt, st, ws, ws_bytes, p, a, type, X, W, T, N, K);
                if (!a.same)
                    basalt::log::warn("basalt", "prefill gemm: cuBLAS's algorithm for launches of %lld rows of a %lld x %lld "
                                                "product does not give the pinned algorithm's bits: the pinned one runs there",
                                      (long long) cls, (long long) N, (long long) K);
                p.alts.push_back(a);
            }
            float ms[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            int64_t ends[2] = {0, 0};
            if (p.alts[j].same && faster_there(lt, st, ws, ws_bytes, p, p.alts[j], type, X, W, Y, cls, T, N, K, ldy, ms, ends))
                pick = (int) j;
            if (p.alts[j].same)
                basalt::log::info("basalt", "prefill gemm: %lld x %lld product, launches of %lld to %lld rows: %s (over %lld "
                                            "rows %.1f us against %.1f us pinned, over %lld rows %.1f us against %.1f us)",
                                  (long long) N, (long long) K, (long long) (cls / 2 + 1), (long long) cls,
                                  pick >= 0 ? "cuBLAS's algorithm for them" : "the pinned algorithm", (long long) ends[0],
                                  (double) ms[1] * 1000.0, (double) ms[0] * 1000.0, (long long) ends[1],
                                  (double) ms[3] * 1000.0, (double) ms[2] * 1000.0);
        }
        (void) cudaGetLastError();
        it = p.by_class.emplace(cls, pick).first;
    }
    if (it->second < 0) return false;
    out = p.alts[(size_t) it->second].algo;
    return true;
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    return true;
}

Gemm::~Gemm() {
    const core::OnDevice od(device_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (wh_) cudaFree(wh_);   // the FP16 images (Volta)
    if (xh_) cudaFree(xh_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    // the main card's pinned algorithm runs through this handle; a peer takes it under --diag-main-card-bits
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // every failure names the call and the real status, so "no VRAM" can be told from a broken install
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    ws_bytes_ = ws;
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

// the two FP16 images, made at their first use and grown when a product needs more; false: keep BF16
bool Gemm::f16_images(int64_t w_elems, int64_t x_elems) {
    if (f16_failed_) return false;
    if (w_elems > wh_elems_) {
        if (wh_) cudaFree(wh_);
        wh_ = nullptr;
        wh_elems_ = 0;
        if (cudaMalloc(&wh_, (size_t) w_elems * 2) != cudaSuccess) { cudaGetLastError(); wh_ = nullptr; f16_failed_ = true; }
        else wh_elems_ = w_elems;
    }
    if (!f16_failed_ && x_elems > xh_elems_) {
        if (xh_) cudaFree(xh_);
        xh_ = nullptr;
        xh_elems_ = 0;
        if (cudaMalloc(&xh_, (size_t) x_elems * 2) != cudaSuccess) { cudaGetLastError(); xh_ = nullptr; f16_failed_ = true; }
        else xh_elems_ = x_elems;
    }
    if (f16_failed_) basalt::log::warn("basalt", "prefill gemm: no room for the FP16 images (Volta): the BF16 products stay on SIMT");
    return !f16_failed_;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (K > 0 && bf16_as_f16_here()) {   // Volta: the tensor cores, through FP16 images of W and of X's row blocks
        const int64_t rb = std::max<int64_t>(1, std::min<int64_t>(T, kF16RowElems / K));
        if (f16_images(N * K, rb * K)) {
            bf16_to_f16(W, wh_, N * K, stream_);
            for (int64_t r0 = 0; r0 < T; r0 += rb) {
                const int64_t tb = std::min<int64_t>(rb, T - r0);
                bf16_to_f16(X + (size_t) r0 * (size_t) K, xh_, tb * K, stream_);
                f16((const uint16_t*) xh_, (const uint16_t*) wh_, Y + (size_t) r0 * (size_t) ldy, tb, N, K, ldy, beta);
            }
            return;
        }
    }
    product(CUDA_R_16BF, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, const char* what) {
    const float alpha = 1.0f;
    if (lt_ != nullptr && pin_on() && (device_ == 0 || basalt::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            const auto bc = pinned_layouts(p, type, N, K, T, ldy);
            cublasLtMatmulHeuristicResult_t chk{};
            // (Lapilli) the width class's algorithm when it has the pinned one's bits and is faster there; a width that
            // rejects it, or a status, leaves the launch to the pinned algorithm
            cublasLtMatmulAlgo_t alt{};
            if (bc.first != nullptr && beta == 0.0f && width_algo_on() &&
                width_choice(p, (cublasLtHandle_t) lt_, (cudaStream_t) stream_, (uint8_t*) workspace_, ws_bytes_, type, X, W,
                             Y, T, N, K, ldy, alt) &&
                cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, p.op, p.a, bc.first, bc.second, bc.second, &alt, &chk) ==
                    CUBLAS_STATUS_SUCCESS &&
                chk.workspaceSize <= ws_bytes_ &&
                cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, bc.first, &beta, Y, bc.second, Y, bc.second,
                               &alt, workspace_, ws_bytes_, (cudaStream_t) stream_) == CUBLAS_STATUS_SUCCESS)
                return;
            if (bc.first != nullptr &&
                cublasLtMatmulAlgoCheck((cublasLtHandle_t) lt_, p.op, p.a, bc.first, bc.second, bc.second, &p.algo, &chk) ==
                    CUBLAS_STATUS_SUCCESS) {
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, bc.first, &beta, Y, bc.second, Y, bc.second,
                                  &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
            bf16(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    basalt::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

}  // namespace basalt::prefill
