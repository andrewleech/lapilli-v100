// src/kernels/cuda/dequant_bf16.cu - see include/basalt/kernels/dequant_bf16.hpp.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "dequant_blocks.cuh"

namespace basalt::kernels {

bool dequant_bf16_supported(int ggml_type) noexcept {
    int a, b;
    return geometry(ggml_type, a, b);
}

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (iq_only(ggml_type)) {
        iq_dequant_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows * cols,
                       out, stream);
        return;
    }
    if (ggml_type == 8 && volta_card() && cols % 32 == 0 && rows > 0 && ((uintptr_t) blocks & 7) == 0 &&
        ((uintptr_t) out & 15) == 0) {
        const int64_t n = rows * (cols / 32);
        dequant_q8_0_words_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
            (const uint8_t*) blocks, row0 * (cols / 32), n, reinterpret_cast<uint4*>(out));
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { basalt::log::error("basalt", "dequant launch: %s", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream);
}

}  // namespace basalt::kernels
