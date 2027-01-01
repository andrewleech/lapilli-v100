# cmake/tests_prefill_cpu.cmake - tests: the prompt-path GEMMs, the expert parity programs, the real-weight checks and the CPU kernels.
# Included from the top-level CMakeLists.txt at its place in the order.

if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  # the fused int8 experts against a double-precision reference and the MMQ path (exit 77 without int8 tensor cores)
  add_executable(prefill_fused_moe_test tests/models/qwen4exp/prefill/prefill_fused_moe_test.cpp)
  target_link_libraries(prefill_fused_moe_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_fused_moe_test COMMAND prefill_fused_moe_test)
  set_tests_properties(prefill_fused_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the same for the native packs' formats (IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL)
  add_executable(prefill_fused_iq_test tests/models/qwen4exp/prefill/prefill_fused_iq_test.cpp)
  target_link_libraries(prefill_fused_iq_test PRIVATE model_qwen4exp_moe_fused ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_fused_iq_test COMMAND prefill_fused_iq_test)
  set_tests_properties(prefill_fused_iq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  endif()
  # a small chunk's experts on the CPU pool against MMQ and a double-precision reference
  add_executable(prefill_cpu_share_test tests/cuda/prefill_cpu_share_test.cpp)
  target_link_libraries(prefill_cpu_share_test PRIVATE mmq kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_cpu_share_test COMMAND prefill_cpu_share_test)
  set_tests_properties(prefill_cpu_share_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # (Lapilli, V100) every weight format's expert products on the tensor cores against their dp4a version, bitwise, through
  # the prompt path's own entry
  add_executable(mmq_volta_parity tests/prefill/mmq_volta_parity.cu)
  target_link_libraries(mmq_volta_parity PRIVATE mmq ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME mmq_volta_parity COMMAND mmq_volta_parity --no-bench)
  set_tests_properties(mmq_volta_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1200)
  # (Lapilli) what the prompt products say they take, asked without a card
  add_executable(mmq_fits_test tests/prefill/mmq_fits_test.cpp)
  target_link_libraries(mmq_fits_test PRIVATE mmq ${_gpu_runtime_target})
  basalt_cpu_test(NAME mmq_fits_test COMMAND mmq_fits_test)
  # and against ggml's path with its emulated instruction, a program a format: minutes of compilation each, so only on request
  option(BASALT_MMQ_EMULATED_TESTS "Build the tests of the MMQ products against ggml's emulated mma path (slow)" OFF)
  if(BASALT_MMQ_EMULATED_TESTS)
    foreach(_t Q2_0 Q5_0 Q2_K Q3_K Q6_K IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS MXFP4)
      add_executable(mmq_emulated_parity_${_t} tests/prefill/mmq_emulated_parity.cu)
      target_link_libraries(mmq_emulated_parity_${_t} PRIVATE mmq ggml_quants ${_gpu_runtime_target})
      target_compile_definitions(mmq_emulated_parity_${_t} PRIVATE MMQ_TYPE=GGML_TYPE_${_t})
      target_compile_options(mmq_emulated_parity_${_t} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
      basalt_gpu_test(NAME mmq_emulated_parity_${_t} COMMAND mmq_emulated_parity_${_t})
      set_tests_properties(mmq_emulated_parity_${_t} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
    endforeach()
  endif()
  # Shared MMQ parity and alignment coverage, independent of the selected model.
  add_executable(prefill_mmq_iq1s_test tests/cuda/prefill_mmq_iq1s_test.cpp)
  target_link_libraries(prefill_mmq_iq1s_test PRIVATE mmq kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_iq1s_test COMMAND prefill_mmq_iq1s_test)
  set_tests_properties(prefill_mmq_iq1s_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a second card's share of a chunk's experts against the main card's MMQ and a double-precision reference (two GPUs)
  add_executable(peer_share_parity tests/prefill/peer_share_parity.cu)
  target_link_libraries(peer_share_parity PRIVATE peer_share core ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME peer_share_parity COMMAND peer_share_parity)
  set_tests_properties(peer_share_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  if(BASALT_PEER_ARCH_FLAGS)
    # its SwiGLU runs on the second card, which may be an older peer
    set_property(SOURCE tests/prefill/peer_share_parity.cu APPEND PROPERTY COMPILE_OPTIONS
                 ${BASALT_PEER_ARCH_FLAGS})
  endif()
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(prefill_pinned_copy_test tests/models/qwen4exp/prefill/prefill_pinned_copy_test.cpp)
  target_include_directories(prefill_pinned_copy_test PRIVATE src)
  basalt_cpu_test(NAME prefill_pinned_copy_test COMMAND prefill_pinned_copy_test)
  add_executable(kv_disk_async_flush_test tests/models/qwen4exp/prefill/kv_disk_async_flush_test.cpp)
  target_link_libraries(kv_disk_async_flush_test PRIVATE model_qwen4exp_kernels platform ${_gpu_runtime_target})
  basalt_gpu_test(NAME kv_disk_async_flush_test COMMAND kv_disk_async_flush_test)
  set_tests_properties(kv_disk_async_flush_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  add_executable(prefill_cancel_stream_sync_test tests/models/qwen4exp/prefill/prefill_cancel_stream_sync_test.cpp)
  target_include_directories(prefill_cancel_stream_sync_test PRIVATE src)
  target_link_libraries(prefill_cancel_stream_sync_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_cancel_stream_sync_test COMMAND prefill_cancel_stream_sync_test)
  set_tests_properties(prefill_cancel_stream_sync_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  # the prompt path's routed-entry histogram against a host count
  add_executable(prefill_route_count_test tests/models/qwen4exp/prefill/prefill_route_count_test.cpp)
  target_link_libraries(prefill_route_count_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_route_count_test COMMAND prefill_route_count_test)
  set_tests_properties(prefill_route_count_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  # the prompt path's buffer layout against its sizing (no device memory), once per expert layout
  # (Lapilli) what the prompt path's products may read again: the kept matrices' places, the rows known as FP16 images (no GPU)
  add_executable(kept_weights_test tests/models/qwen4exp/prefill/kept_weights_test.cpp)
  target_include_directories(kept_weights_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  basalt_cpu_test(NAME kept_weights_test COMMAND kept_weights_test)
  add_executable(prefill_layout_test tests/models/qwen4exp/prefill/prefill_layout_test.cpp)
  target_include_directories(prefill_layout_test PRIVATE src)
  target_link_libraries(prefill_layout_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  foreach(_mode nvfp4 mixed kquant fused q2)
    basalt_gpu_test(NAME prefill_layout_${_mode} COMMAND prefill_layout_test ${_mode})
    set_tests_properties(prefill_layout_${_mode} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  endforeach()
  # an adapter's places in a Qwen4-Exp model, and what a start without one takes
  add_executable(qwen4exp_adapters_test tests/models/qwen4exp/adapters_test.cpp)
  target_include_directories(qwen4exp_adapters_test PRIVATE src)
  target_link_libraries(qwen4exp_adapters_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_embed_manifest(qwen4exp_adapters_test)
  basalt_cpu_test(NAME qwen4exp_adapters_test COMMAND qwen4exp_adapters_test)
  # (Lapilli) upstream's prefill_fused_refusal_test and prefill_hc_up_mix_q_test read upstream's split Qwen4 prefill (Prefill::Run's
  # experts, gr_up_mix_q / gr_up_mix_f8); Lapilli keeps its own prefill (v0.17's merge of Basalt 0.8.0): not built, as long as
  # upstream's prefill commits are not ported
  if(FALSE)
  # a stale residency entry in each fused path: the refusal, in the streamed walk's words
  add_executable(prefill_fused_refusal_test tests/models/qwen4exp/prefill/prefill_fused_refusal_test.cpp)
  target_include_directories(prefill_fused_refusal_test PRIVATE src)
  target_link_libraries(prefill_fused_refusal_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_fused_refusal_test COMMAND prefill_fused_refusal_test)
  set_tests_properties(prefill_fused_refusal_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  add_executable(prefill_mmq_kq_test tests/models/qwen4exp/prefill/prefill_mmq_kq_test.cpp)
  target_link_libraries(prefill_mmq_kq_test PRIVATE model_qwen4exp_prefill mmq model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_kq_test COMMAND prefill_mmq_kq_test)
  set_tests_properties(prefill_mmq_kq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # a token's dense prompt product at its full window width against the same rows in narrower and wider batches (#132)
  add_executable(prefill_width_test tests/cuda/prefill_width_test.cpp)
  target_link_libraries(prefill_width_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_width_test COMMAND prefill_width_test)
  set_tests_properties(prefill_width_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # (Lapilli, V100) the products by matrices of few rows: a row's bits at every width, the error, the engine's entries
  add_executable(narrow_product_v70_parity tests/models/qwen4exp/prefill/narrow_product_v70_parity.cpp)
  target_include_directories(narrow_product_v70_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(narrow_product_v70_parity PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels cublas_library ${_gpu_runtime_target})
  basalt_gpu_test(NAME narrow_product_v70_parity COMMAND narrow_product_v70_parity)
  set_tests_properties(narrow_product_v70_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # (Lapilli, V100) the product that reads Q8_0 blocks itself against the one on their fp16 image, bit for bit, alone and as Gemm::native picks it
  add_executable(direct_product_v70_parity tests/models/qwen4exp/prefill/direct_product_v70_parity.cpp)
  target_link_libraries(direct_product_v70_parity PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME direct_product_v70_parity COMMAND direct_product_v70_parity)
  set_tests_properties(direct_product_v70_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
endif()
if(BUILD_TESTING)
  # NVFP4 experts through MMQ (tile loader, per-16-scale dot, scale tail in SwiGLU) against CPU references, with a
  # microbench line
  add_executable(prefill_mmq_nvfp4_test tests/cuda/prefill_mmq_nvfp4_test.cpp)
  target_link_libraries(prefill_mmq_nvfp4_test PRIVATE mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_nvfp4_test COMMAND prefill_mmq_nvfp4_test --no-bench)
  set_tests_properties(prefill_mmq_nvfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_mmq_mxfp4_test tests/cuda/prefill_mmq_mxfp4_test.cpp)
  target_link_libraries(prefill_mmq_mxfp4_test PRIVATE mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_mxfp4_test COMMAND prefill_mmq_mxfp4_test --no-bench)
  set_tests_properties(prefill_mmq_mxfp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
  # every MMQ kernel a launch can pick (20 formats, each tile width, plain and fallback tiles, both launch shapes, both
  # ways to address the weights) against a double-precision reference
  add_executable(prefill_mmq_tiles_test tests/cuda/prefill_mmq_tiles_test.cpp)
  target_link_libraries(prefill_mmq_tiles_test PRIVATE mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_mmq_tiles_test COMMAND prefill_mmq_tiles_test)
  set_tests_properties(prefill_mmq_tiles_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)
endif()
if(BUILD_TESTING)
  # NVFP4 block decode against the E2M1/UE4M3 spec (exhaustive) and ggml's row dequantizer; with an experts.bin,
  # a real NVFP4 expert's blocks and scale tail
  add_executable(nvfp4_format_test tests/core/nvfp4_format_test.cpp)
  target_link_libraries(nvfp4_format_test PRIVATE artifact ggml_quants)
  basalt_cpu_test(NAME nvfp4_format_test COMMAND nvfp4_format_test)
  set_tests_properties(nvfp4_format_test PROPERTIES TIMEOUT 60)
endif()
if(BASALT_MODEL_QWEN4EXP)
if(BUILD_TESTING)
  # the hc up product fused with the mix against cuBLAS + gr_mix_r (bitwise) and a double-precision reference
  # (Lapilli) the second card's sums in 10 bits a value, there and back
  add_executable(b10_rows_test tests/kernels/b10_rows_test.cu)
  target_link_libraries(b10_rows_test PRIVATE kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME b10_rows_test COMMAND b10_rows_test)
  set_tests_properties(b10_rows_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # (Lapilli, V100) the hyper-connection's write and next norm with the FP16 image, against the BF16 pass, bitwise
  add_executable(gr_write_norm_test tests/models/qwen4exp/prefill/gr_write_norm_test.cu)
  target_link_libraries(gr_write_norm_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME gr_write_norm_test COMMAND gr_write_norm_test)
  set_tests_properties(gr_write_norm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_hc_up_mix_test tests/models/qwen4exp/prefill/prefill_hc_up_mix_test.cpp)
  target_link_libraries(prefill_hc_up_mix_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_hc_up_mix_test COMMAND prefill_hc_up_mix_test --no-bench)
  set_tests_properties(prefill_hc_up_mix_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  if(FALSE)   # (Lapilli) upstream's split prefill: see prefill_fused_refusal_test above
  add_executable(prefill_hc_combine_test tests/models/qwen4exp/prefill/prefill_hc_combine_test.cpp)
  target_link_libraries(prefill_hc_combine_test PRIVATE model_qwen4exp_prefill ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_hc_combine_test COMMAND prefill_hc_combine_test)
  set_tests_properties(prefill_hc_combine_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
  # (Lapilli) Basalt 0.11.0's tests of its own prefill (native BF16 products, norm and rope fused, the A3B shape of the
  # hc mix): off while the prefill folder stays ours; on with the functions they call
  add_executable(prefill_native_bf16_test tests/models/qwen4exp/prefill/prefill_native_bf16_test.cpp)
  target_link_libraries(prefill_native_bf16_test PRIVATE model_qwen4exp_prefill artifact ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_native_bf16_test COMMAND prefill_native_bf16_test)
  set_tests_properties(prefill_native_bf16_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  basalt_gpu_test(NAME prefill_hc_up_mix_a3b_test COMMAND prefill_hc_up_mix_test --a3b --no-bench)
  set_tests_properties(prefill_hc_up_mix_a3b_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_norm_rope_test tests/models/qwen4exp/prefill/prefill_norm_rope_test.cpp)
  target_link_libraries(prefill_norm_rope_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_norm_rope_test COMMAND prefill_norm_rope_test)
  set_tests_properties(prefill_norm_rope_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(prefill_moe_combine_peer_test tests/models/qwen4exp/prefill/prefill_moe_combine_peer_test.cpp)
  target_link_libraries(prefill_moe_combine_peer_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_moe_combine_peer_test COMMAND prefill_moe_combine_peer_test --no-bench)
  set_tests_properties(prefill_moe_combine_peer_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the hc up product on 8-bit rows (FP8 and int8) fused with the mix, against a double-precision reference
  add_executable(prefill_hc_up_mix_q_test tests/models/qwen4exp/prefill/prefill_hc_up_mix_q_test.cpp)
  target_link_libraries(prefill_hc_up_mix_q_test PRIVATE model_qwen4exp_prefill model_qwen4exp_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_hc_up_mix_q_test COMMAND prefill_hc_up_mix_q_test --no-bench)
  set_tests_properties(prefill_hc_up_mix_q_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  add_executable(prefill_fp4_test tests/models/qwen4exp/prefill/prefill_fp4_test.cpp)
  target_link_libraries(prefill_fp4_test PRIVATE prefill_fp4 mmq ${_gpu_runtime_target})
  basalt_gpu_test(NAME prefill_fp4_test COMMAND prefill_fp4_test --no-bench)
  set_tests_properties(prefill_fp4_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
endif()
if(BUILD_TESTING)
  # the TMA dense W4A4 product against a double reference, rows bitwise at any chunk length; --bench for TFLOP/s
  add_executable(fp4_dense_tma_test tests/kernels/fp4_dense_tma_test.cpp)
  target_link_libraries(fp4_dense_tma_test PRIVATE prefill_fp4 kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME fp4_dense_tma_test COMMAND fp4_dense_tma_test)
  set_tests_properties(fp4_dense_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the NVFP4 expert batch on the TMA kernels at 2048 / 512 against CPU references, rows bitwise under another routing
  add_executable(moe_fp4_tma_test tests/kernels/moe_fp4_tma_test.cpp)
  target_link_libraries(moe_fp4_tma_test PRIVATE prefill_fp4 ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME moe_fp4_tma_test COMMAND moe_fp4_tma_test)
  set_tests_properties(moe_fp4_tma_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the SwiGLU epilogue's branch-free SiLU quotient against the plain expression on every float (built as the product is)
  add_executable(silu_parity tests/kernels/silu_parity.cu)
  set_target_properties(silu_parity PROPERTIES CUDA_ARCHITECTURES ${BASALT_CUDA_ARCH_A})
  target_include_directories(silu_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(silu_parity PRIVATE ${_gpu_runtime_target})
  basalt_gpu_test(NAME silu_parity COMMAND silu_parity)
  set_tests_properties(silu_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(native_expert_parity
    tests/kernels/native_expert_parity.cpp
    tests/kernels/native_expert_parity_cpu.cpp
    tests/kernels/native_expert_parity_gpu_pair.cpp
    tests/kernels/native_expert_parity_mxfp4.cpp
    tests/kernels/native_expert_parity_gateless.cpp
    tests/kernels/native_expert_parity_lead_peer.cpp)
  target_include_directories(native_expert_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(native_expert_parity PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  if(BASALT_BUILD_BENCH)
    add_executable(native_expert_bench tests/kernels/native_expert_bench.cpp)
    target_include_directories(native_expert_bench PRIVATE ${_gpu_include_directories})
    target_link_libraries(native_expert_bench PRIVATE kernels kernels_cpu artifact ${_gpu_runtime_target})
  endif()
  # the router's logits for a prompt chunk against the same call a few tokens at a time, bitwise (GPU, synthetic; --bench T)
  add_executable(router_logits_parity tests/kernels/router_logits_parity.cpp)
  target_include_directories(router_logits_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(router_logits_parity PRIVATE kernels warnings ${_gpu_runtime_target})
  basalt_gpu_test(NAME router_logits_parity COMMAND router_logits_parity)
  # (Lapilli) and with the launches a V100 does not take by default
  basalt_gpu_test(NAME router_logits_parity_3072 COMMAND router_logits_parity --exp router_3072=1)
  set_tests_properties(router_logits_parity router_logits_parity_3072 PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # IQ1_S and the limited-SwiGLU expert pairs at the DeepSeek geometry, GPU and CPU tiers against a double reference
  add_executable(iq1s_parity tests/kernels/iq1s_parity.cpp)
  target_include_directories(iq1s_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(iq1s_parity PRIVATE BASALT_IQ1S_GPU)
  target_link_libraries(iq1s_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(ds41_peer_parity tests/kernels/ds41_peer_parity.cpp)
  target_include_directories(ds41_peer_parity PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(ds41_peer_parity PRIVATE model_qwen4exp_engine kernels kernels_cpu core ${_gpu_runtime_target})
  basalt_gpu_test(NAME ds41_peer_parity COMMAND ds41_peer_parity)
  endif()
  basalt_gpu_test(NAME iq1s_parity COMMAND iq1s_parity)
  set_tests_properties(iq1s_parity PROPERTIES TIMEOUT 300)
  basalt_cpu_test(NAME iq1s_parity_cpu COMMAND iq1s_parity --cpu)
  # the EXL3 experts' CPU rows (scalar, AVX2) against the format's decoder in double
  add_executable(exl3_cpu_parity tests/kernels/exl3_cpu_parity.cpp)
  target_link_libraries(exl3_cpu_parity PRIVATE kernels_cpu)
  basalt_cpu_test(NAME exl3_cpu_parity COMMAND exl3_cpu_parity)
  # the STQ-Trellis (PAIR1) codec and experts: the shipped fixture tiles, every ISA bit for bit, a double reference
  add_executable(stq_pair1_parity tests/kernels/stq_pair1_parity.cpp)
  target_link_libraries(stq_pair1_parity PRIVATE kernels_cpu)
  basalt_cpu_test(NAME stq_pair1_parity COMMAND stq_pair1_parity)
  set_tests_properties(stq_pair1_parity PROPERTIES TIMEOUT 300)
  # the EXL3 experts' GPU decode and the prompt path's dequantizer against the same reference (--bench: timings)
  add_executable(exl3_gpu_parity tests/kernels/exl3_gpu_parity.cpp tests/kernels/exl3_gpu_parity_softcap.cpp)
  target_include_directories(exl3_gpu_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_gpu_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_gpu_parity COMMAND exl3_gpu_parity)
  set_tests_properties(exl3_gpu_parity PROPERTIES TIMEOUT 300)
  # multi-rate PAIR1 band-pair kernels (LOW_RATE / FULL, NWARP=4/5/6/8, NARROW/WIDE/multi-chunk, extreme scales)
  add_executable(exl3_band_pair_parity tests/kernels/exl3_band_pair_parity.cpp)
  target_include_directories(exl3_band_pair_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_band_pair_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_band_pair_parity COMMAND exl3_band_pair_parity)
  set_tests_properties(exl3_band_pair_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(exl3_mul1_bp_parity tests/kernels/exl3_mul1_bp_parity.cpp)
  target_include_directories(exl3_mul1_bp_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_mul1_bp_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_mul1_bp_parity COMMAND exl3_mul1_bp_parity)
  set_tests_properties(exl3_mul1_bp_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  if(BASALT_MODEL_QWEN4EXP)
  # the peer window kernel's work items as a kernel of their own, for the tests that compare them with the grouped path
  add_library(dec_moe_peer_math STATIC tests/models/qwen4exp/kernels/dec_moe_peer_math.cu)
  target_include_directories(dec_moe_peer_math PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(dec_moe_peer_math PUBLIC model_qwen4exp_kernels)
  # DEC_MOE's kernels on real GGUF experts, bitwise vs the path they replace (--bench: timings)
  add_executable(dec_moe_parity
    tests/models/qwen4exp/kernels/dec_moe_parity.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_support.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_two_card.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_window.cpp
    tests/models/qwen4exp/kernels/dec_moe_parity_exl3.cpp)
  target_include_directories(dec_moe_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_parity PRIVATE dec_moe_peer_math artifact ggml_quants ${_gpu_runtime_target})
  basalt_gpu_test(NAME dec_moe_parity_nvfp4 COMMAND dec_moe_parity --nvfp4)   # synthetic experts: no GGUF needed
  basalt_gpu_test(NAME dec_moe_parity_a3b COMMAND dec_moe_parity --a3b)   # the same at Qwen4-35B-A3B's widths, peer kernel included
  basalt_gpu_test(NAME dec_moe_parity_a3b_mxfp8 COMMAND dec_moe_parity --a3b-mxfp8)   # MXFP8 experts at Qwen4-35B-A3B's widths, peer kernel included
  basalt_gpu_test(NAME dec_moe_parity_kq COMMAND dec_moe_parity --kq)   # synthetic K-quant and i-quant experts at the real geometry
  basalt_gpu_test(NAME dec_moe_parity_a3b_kq COMMAND dec_moe_parity --a3b-kq)   # the K-quant pairs of the Unsloth Qwen4-35B-A3B files, CUDA0's tail
  basalt_gpu_test(NAME dec_moe_parity_a3b_exl3 COMMAND dec_moe_parity --a3b-exl3)   # the peer's EXL3/STQ product vs the grouped kernels and a CPU reference
  set_tests_properties(dec_moe_parity_a3b_exl3 PROPERTIES SKIP_RETURN_CODE 77)   # (Lapilli) a V100 has no such kernel
  # the peer window kernel's tensor-core experts (the f16 rows CUDA0 publishes) bitwise vs the main card's tile call
  add_executable(dec_moe_peer_tile_parity tests/models/qwen4exp/kernels/dec_moe_peer_tile_parity.cpp)
  target_include_directories(dec_moe_peer_tile_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(dec_moe_peer_tile_parity PRIVATE model_qwen4exp_kernels kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME dec_moe_peer_tile_parity COMMAND dec_moe_peer_tile_parity)
  set_tests_properties(dec_moe_peer_tile_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  endif()
  # native expert pairs on synthetic ggml-quantized weights at 2560/640: GPU and CPU experts against the float
  # reference, GPU dequantizers against to_float.
  foreach(_pair q4_K/q5_1 q4_K/q8_0 q5_K/q8_0 q6_K/q8_0 q8_0/q8_0 q4_K/q5_0 q5_0/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    basalt_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic ${_pair})
    set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
  endforeach()
  # Check both scale-tail layouts at the two expert geometries, including the guard on streamed down.
  foreach(_pair nvfp4/q8_0 q8_0/nvfp4)
    string(REPLACE "/" "_" _name "${_pair}")
    basalt_gpu_test(NAME native_expert_parity_${_name} COMMAND native_expert_parity --synthetic
                    ${_pair}@2560:640 ${_pair}@2304:1152)
    set_tests_properties(native_expert_parity_${_name} PROPERTIES TIMEOUT 120)
  endforeach()
  # GLM-5.3-Flash's own expert geometry: IQ1_S gate/up and IQ3_XXS down at 4096x2048 with the SwiGLU clamp 10.
  # The tier sends a routed expert either to these device kernels or to the CPU pool's vec_dots, each over the
  # activation its own quantizer makes, so this pair's spread is how far the tier's choice can move a window.
  basalt_gpu_test(NAME native_expert_parity_glm5next COMMAND native_expert_parity --synthetic "iq1_s/iq3_xxs@4096:2048#c10")
  set_tests_properties(native_expert_parity_glm5next PROPERTIES TIMEOUT 300)
  foreach(_pair q6_K/q8_0 q2_K/q8_0 q3_K/q8_0)
    string(REPLACE "/" "_" _name "${_pair}")
    basalt_cpu_test(NAME native_expert_parity_cpu_${_name} COMMAND native_expert_parity --cpu-synthetic ${_pair})
  endforeach()
  basalt_gpu_test(NAME native_expert_parity_q5_1_min COMMAND native_expert_parity --q5_1-min)
  # Gemma 4's GELU experts, NVFP4 and MXFP8 (the padded down), CPU tier and GPU against a double reference
  basalt_gpu_test(NAME native_expert_parity_gemma4 COMMAND native_expert_parity --gemma4)
  basalt_gpu_test(NAME native_expert_parity_gateless COMMAND native_expert_parity --gateless)   # gateless squared-ReLU MXFP4 experts, CPU tier and GPU
  # a second card's activation quantizer against the main card's, and the expert's rows from each
  basalt_gpu_test(NAME native_expert_parity_lead_peer COMMAND native_expert_parity --lead-peer)
  set_tests_properties(native_expert_parity_lead_peer PROPERTIES TIMEOUT 300)
  # the AVX-512 Q8_K activation quantizer bit for bit against ggml's reference
  basalt_cpu_test(NAME native_expert_parity_q8k_quant COMMAND native_expert_parity --q8k-quant)
  # MXFP4 down experts at the deepseek41 geometry: dequantizer, the AVX-2/AVX-512 dots and one native expert
  basalt_cpu_test(NAME native_expert_parity_mxfp4 COMMAND native_expert_parity --mxfp4)
  # the BF16 token embedding gathered and dequantized bit for bit
  basalt_gpu_test(NAME native_expert_parity_bf16_embd COMMAND native_expert_parity --bf16-embd)
  # the Q6_K token embedding dequantized against ggml's reference
  basalt_gpu_test(NAME native_expert_parity_q6k_embd COMMAND native_expert_parity --q6k-embd)
  # the Q8_0 token embedding with its hot rows in VRAM, bit for bit against the mapped-only gather and ggml's reference
  basalt_gpu_test(NAME native_expert_parity_q8_embd_hot COMMAND native_expert_parity --q8-embd-hot)
  # NVFP4 on the CPU tier: AVX2/AVX-512 dots vs plain C, the expert with its tail scales vs a double reference
  basalt_gpu_test(NAME native_expert_parity_nvfp4 COMMAND native_expert_parity --synthetic nvfp4/nvfp4 nvfp4/nvfp4)
  set_tests_properties(native_expert_parity_nvfp4 PROPERTIES TIMEOUT 120)
  # A different shape exercises the requested row strides in the generator and the reference paths.
  basalt_gpu_test(NAME native_expert_parity_nvfp4_1536 COMMAND native_expert_parity --synthetic nvfp4/nvfp4@1536:1536)
  set_tests_properties(native_expert_parity_nvfp4_1536 PROPERTIES TIMEOUT 120)
  add_executable(exl3_rows_parity tests/kernels/exl3_rows_parity.cpp)
  target_include_directories(exl3_rows_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_rows_parity PRIVATE kernels kernels_cpu ${_gpu_runtime_target})
  basalt_gpu_test(NAME exl3_rows_parity COMMAND exl3_rows_parity)
  set_tests_properties(exl3_rows_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  add_executable(expert_tier_fetch_rows_parity tests/kernels/expert_tier_fetch_rows_parity.cpp)
  target_include_directories(expert_tier_fetch_rows_parity PRIVATE include ${_gpu_include_directories})
  target_compile_definitions(expert_tier_fetch_rows_parity PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries(expert_tier_fetch_rows_parity PRIVATE expert_tier kernels kernels_cpu ${_gpu_runtime_target})
  basalt_embed_manifest(expert_tier_fetch_rows_parity)
  basalt_gpu_test(NAME expert_tier_fetch_rows_parity COMMAND expert_tier_fetch_rows_parity)
  set_tests_properties(expert_tier_fetch_rows_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
endif()
# real-weight checks: test programs, not part of a release
if(BUILD_TESTING)
  if(BASALT_MODEL_QWEN4EXP)
  add_executable(ple_q5_parity tests/kernels/ple_q5_parity.cpp)
  target_link_libraries(ple_q5_parity PRIVATE model_qwen4exp_kernels kernels artifact ggml_quants ${_gpu_runtime_target})
  # a synthetic BF16 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent field-by-field decode (host, synthetic, no model)
  add_executable(ple_bf16_parity tests/kernels/ple_bf16_parity.cpp)
  target_include_directories(ple_bf16_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_bf16_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_embed_manifest(ple_bf16_parity)
  basalt_cpu_test(NAME ple_bf16_parity COMMAND ple_bf16_parity)
  add_executable(ple_f8_parity tests/kernels/ple_f8_parity.cpp)
  target_include_directories(ple_f8_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_f8_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_embed_manifest(ple_f8_parity)
  basalt_cpu_test(NAME ple_f8_parity COMMAND ple_f8_parity)
  # the gather pool under concurrent load: eight threads through gather_rows (ram/locked, n >= 1024) against the
  # single-row oracle, the capture-delay seam widening the cross-generation window (host, synthetic, no model).
  # The test compiles ngram.cpp itself with the seam macro set, the way basalt-dequant compiles dequant.cpp with
  # its own: the executable's objects satisfy the symbols, the library's copy is never pulled in, and the shipping
  # build carries no seam state and no per-wake branch.
  add_executable(ple_gather_pool_test tests/kernels/ple_gather_pool_test.cpp
    src/models/qwen4exp/kernels/ngram.cpp)
  target_compile_definitions(ple_gather_pool_test PRIVATE BASALT_PLE_CAPTURE_SEAM)
  target_include_directories(ple_gather_pool_test PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_gather_pool_test PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_embed_manifest(ple_gather_pool_test)
  basalt_cpu_test(NAME ple_gather_pool_test COMMAND ple_gather_pool_test)
  set_tests_properties(ple_gather_pool_test PROPERTIES TIMEOUT 120 SKIP_RETURN_CODE 77)
  # a synthetic Q5_1 PLE table through PleTable: single reads, the batched issue/collect path and the Direct
  # reader, every element against an independent decode of the logical codes on the d/m grid (host, synthetic)
  add_executable(ple_q5_1_parity tests/kernels/ple_q5_1_parity.cpp)
  target_include_directories(ple_q5_1_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(ple_q5_1_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_cpu_test(NAME ple_q5_1_parity COMMAND ple_q5_1_parity)
  # the n-gram table's EXL3 rows (types 180 + K) against the format's decoder, through PleTable (host, synthetic)
  add_executable(exl3_ngram_parity tests/kernels/exl3_ngram_parity.cpp)
  target_include_directories(exl3_ngram_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(exl3_ngram_parity PRIVATE model_qwen4exp_kernels kernels core ${_gpu_runtime_target})
  basalt_cpu_test(NAME exl3_ngram_parity COMMAND exl3_ngram_parity)
  endif()
  add_executable(q5_projection_parity tests/kernels/q5_projection_parity.cpp)
  target_include_directories(q5_projection_parity PRIVATE ${_gpu_include_directories})
  target_link_libraries(q5_projection_parity PRIVATE dequant_forms artifact ggml_quants ${_gpu_runtime_target})
endif()

if(BUILD_TESTING)
  # Both programs test a Linux-only surface: the cgroup quota files and the Linux affinity backend's headers.
  # Neither exists on Windows, so neither is built or run there.
  if(NOT WIN32)
    add_executable(cpu_quota_test tests/kernels/cpu/cpu_quota_test.cpp)
    target_link_libraries(cpu_quota_test PRIVATE kernels_cpu)
    basalt_cpu_test(NAME cpu_quota_test COMMAND cpu_quota_test)
    add_executable(pool_affinity_test tests/platform/affinity_linux_test.cpp)
    target_include_directories(pool_affinity_test PRIVATE src/platform)
    target_link_libraries(pool_affinity_test PRIVATE kernels_cpu)
    basalt_cpu_test(NAME pool_affinity_test COMMAND pool_affinity_test)
  endif()
  # one expert applied to several tokens, bitwise vs the single-token kernel (synthetic, CPU only).
  # the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the full model; run it by hand)
  add_executable(dequant_bf16_test tests/kernels/dequant_bf16_test.cpp)
  target_link_libraries(dequant_bf16_test PRIVATE dequant_forms artifact ${_gpu_runtime_target})

  # the CPU expert kernels on each instruction set side by side (timing; the parity checks are native_expert_parity)
  if(BASALT_BUILD_BENCH)
    add_executable(avx_bench tests/kernels/cpu/avx_bench.cpp)
    target_link_libraries(avx_bench PRIVATE kernels_cpu)
  endif()

  # needs the AVX-512 VNNI and VBMI instruction sets, which not every host has

  add_executable(nvfp4_cpu_rows_test tests/kernels/cpu/nvfp4_cpu_rows_test.cpp)
  target_link_libraries(nvfp4_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME nvfp4_cpu_rows_test COMMAND nvfp4_cpu_rows_test)
  set_tests_properties(nvfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  add_executable(mxfp4_cpu_rows_test tests/kernels/cpu/mxfp4_cpu_rows_test.cpp)
  target_link_libraries(mxfp4_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME mxfp4_cpu_rows_test COMMAND mxfp4_cpu_rows_test)
  if(BASALT_ARM64)
    set_tests_properties(mxfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;neon")
  else()
    set_tests_properties(mxfp4_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  endif()

  # the MXFP8 CPU dot on each instruction set, bit for bit against the scalar row (the AVX-512 rows run where the host has them)
  add_executable(mxfp8_cpu_rows_test tests/kernels/cpu/mxfp8_cpu_rows_test.cpp)
  target_link_libraries(mxfp8_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME mxfp8_cpu_rows_test COMMAND mxfp8_cpu_rows_test)
  if(BASALT_ARM64)
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;neon")
  else()
    set_tests_properties(mxfp8_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  endif()

  add_executable(kq_cpu_rows_test tests/kernels/cpu/kq_cpu_rows_test.cpp)
  target_link_libraries(kq_cpu_rows_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME kq_cpu_rows_test COMMAND kq_cpu_rows_test)
  set_tests_properties(kq_cpu_rows_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")

  # Both tests run on a synthetic expert fixture by default; --file experts.bin (the pack's experts section) checks real blobs.

  # tiny batches with sleeping workers, as on a big-VRAM card; a hang fails it
  add_executable(pool_stress tests/kernels/cpu/pool_stress.cpp)
  target_link_libraries(pool_stress PRIVATE kernels_cpu)
  basalt_cpu_test(NAME pool_stress COMMAND pool_stress 20)
  # one pool driven by several threads at once (the layer split's shared CPU budget); a hang fails it
  add_executable(pool_shared_test tests/kernels/cpu/pool_shared_test.cpp)
  target_link_libraries(pool_shared_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME pool_shared_test COMMAND pool_shared_test)
  # the multi-token native path against a serial reference, bitwise, at several worker counts
  add_executable(pool_native_test tests/kernels/cpu/pool_native_test.cpp)
  target_link_libraries(pool_native_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME pool_native_test COMMAND pool_native_test)
  # the AVX1 i-quant rows (for AVX-only CPUs): the rows against a double reference, token-count independence, row
  # ranges of any length, and the AVX1 Q8_K quantizer byte for byte against ggml's
  add_executable(iq_avx1_test tests/kernels/cpu/iq_avx1_test.cpp)
  target_link_libraries(iq_avx1_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME iq_avx1_test COMMAND iq_avx1_test)
  set_tests_properties(iq_avx1_test PROPERTIES SKIP_RETURN_CODE 77)
  set_tests_properties(pool_stress pool_shared_test pool_native_test PROPERTIES SKIP_RETURN_CODE 77)
  # Inkling 2's GSQ-RCO and mixed i-quant/NVFP4 expert types (IQ gate/up over Q2_0 / IQ4_NL / NVFP4 down, softcapped
  # SwiGLU) on the pool against a double reference of the dequantized blob, and batch independence
  add_executable(inkling2_native_expert_cpu_parity tests/models/inkling2/native_expert_cpu_parity.cpp)
  target_link_libraries(inkling2_native_expert_cpu_parity PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME inkling2_native_expert_cpu_parity COMMAND inkling2_native_expert_cpu_parity)
  set_tests_properties(inkling2_native_expert_cpu_parity PROPERTIES SKIP_RETURN_CODE 77)
  # the AVX2 i-quant rows: the madd build against the AVX-VNNI build (bitwise) and a double reference
  add_executable(iq_avx2_test
    tests/kernels/cpu/iq_avx2_test.cpp
    tests/kernels/cpu/iq_avx2_checks.cpp
    tests/kernels/cpu/iq_avx2_rows.cpp)
  target_link_libraries(iq_avx2_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME iq_avx2_test COMMAND iq_avx2_test)
  # single-token gate/up dispatch at the DeepSeek geometry, including clamped IQ layers and scalar guards
  add_executable(iq_single_token_gu_test tests/kernels/cpu/iq_single_token_gu_test.cpp)
  target_include_directories(iq_single_token_gu_test PRIVATE src)   # it compiles native_expert.cpp with its calls counted
  target_link_libraries(iq_single_token_gu_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME iq_single_token_gu_test COMMAND iq_single_token_gu_test)
  set_tests_properties(iq_single_token_gu_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  add_executable(iq1_avx2_test tests/kernels/cpu/iq1_avx2_test.cpp)
  target_link_libraries(iq1_avx2_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME iq1_avx2_test COMMAND iq1_avx2_test)
  set_tests_properties(iq1_avx2_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  add_executable(native_down_single_token_test tests/kernels/cpu/native_down_single_token_test.cpp)
  target_link_libraries(native_down_single_token_test PRIVATE kernels_cpu)
  basalt_cpu_test(NAME native_down_single_token_test COMMAND native_down_single_token_test --parity-only)
  set_tests_properties(native_down_single_token_test PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;avx2")
  # the AVX-512 i-quant rows: frozen output hashes, token-count independence and a double reference
  add_executable(iq_avx512_test tests/kernels/cpu/iq_avx512_test.cpp)
  target_link_libraries(iq_avx512_test PRIVATE kernels_cpu platform)
  basalt_cpu_test(NAME iq_avx512_test COMMAND iq_avx512_test)
  set_property(TEST iq_avx512_test APPEND PROPERTY LABELS avx512)

  # DirectFile has a Linux backend and a Windows backend, and this test covers those two; macOS is not a platform
  # the engine builds for.
  if((UNIX AND NOT APPLE) OR WIN32)
    add_executable(direct_file_async_test tests/platform/direct_file_async.cpp)
    target_include_directories(direct_file_async_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_compile_definitions(direct_file_async_test PRIVATE BASALT_TEST_TMPDIR="${CMAKE_CURRENT_BINARY_DIR}")
    target_link_libraries(direct_file_async_test PRIVATE platform Threads::Threads)
    basalt_embed_manifest(direct_file_async_test)
    basalt_cpu_test(NAME direct_file_async_test COMMAND direct_file_async_test)
  endif()
endif()
