// src/kernels/cpu/ggml/ggml_cpu_dots_avx1.cpp - the AVX1 (SSE4.2 + AVX, no AVX2/FMA/F16C) ggml CPU traits
// table for an AVX-only CPU.
//
// The AVX2 / AVX-512 tables (ggml_cpu_dots.c) are built only for CPUs with those features; without a table here
// ggml_get_type_traits_cpu returns nullptr and native_fmt refuses every native expert.  This mirrors Strata,
// where ggml-cpu is built at the ISA floor: the vec_dot entries route to the iq_avx1 kernels and the from_float
// entries to the scalar reference quantizers in ggml_quants.c.
//
// Compiled without AVX (the wrappers only forward), so this TU is safe anywhere; callers reach it only behind
// cpu_avx1_ok().
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/iq_avx1.hpp"

#include <cstddef>
#include <cstdint>

extern "C" {
// The scalar reference activation quantizers (ggml_quants.c): the same bytes the AVX2 table uses.
void quantize_row_q8_0_ref(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);
void quantize_row_q8_K_ref(const float* GGML_RESTRICT x, void* GGML_RESTRICT y, int64_t k);
}

namespace basalt::kernels::cpu {
namespace {

// ggml's vec_dot shape over the iq_avx1 rows: one weight row (or nrc rows, stride bx) against the activation.
template <int TY, bool DOWN>
void vec_dot_iq(int n, float* GGML_RESTRICT s, size_t /*bs*/, const void* GGML_RESTRICT x, size_t bx,
                const void* GGML_RESTRICT y, size_t /*by*/, int nrc) {
    const size_t row_bytes = ggml_row_size((ggml_type) TY, n);
    const size_t stride = bx != 0 ? bx : row_bytes;
    const uint8_t* w = (const uint8_t*) x;
    for (int r = 0; r < nrc; ++r) {
        const void* act[1] = { y };
        float* out[1] = { s + r };
        if constexpr (DOWN) iq128_down_rows(TY, w + (size_t) r * stride, row_bytes, n, act, 1, out, 0, 1);
        else iq128_rows(TY, w + (size_t) r * stride, row_bytes, n, act, 1, out, 0, 1);
    }
}

}  // namespace
}  // namespace basalt::kernels::cpu

extern "C" const struct ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx1(enum ggml_type type) {
    using namespace basalt::kernels::cpu;
    static struct ggml_type_traits_cpu t[GGML_TYPE_COUNT];
    static const bool init = [] {
        t[GGML_TYPE_Q8_0]    = { quantize_row_q8_0_ref, nullptr, GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_Q8_K]    = { quantize_row_q8_K_ref, nullptr, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ3_XXS] = { nullptr, vec_dot_iq<18, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ3_S]   = { nullptr, vec_dot_iq<21, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ2_S]   = { nullptr, vec_dot_iq<22, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ4_XS]  = { nullptr, vec_dot_iq<23, false>, GGML_TYPE_Q8_K, 1 };
        t[GGML_TYPE_IQ4_NL]  = { nullptr, vec_dot_iq<20, true>,  GGML_TYPE_Q8_0, 1 };
        t[GGML_TYPE_Q2_0]    = { nullptr, vec_dot_iq<42, true>,  GGML_TYPE_Q8_0, 1 };
        return true;
    }();
    (void) init;
    const int i = (int) type;
    if (i < 0 || i >= (int) GGML_TYPE_COUNT) return nullptr;
    const ggml_type_traits_cpu* e = &t[i];
    return (e->from_float != nullptr || e->vec_dot != nullptr) ? e : nullptr;
}
