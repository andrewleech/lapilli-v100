# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  120 (discrete Blackwell) or 121 (the integrated Blackwell of a system-on-chip); 70 for Lapilli (V100).
#                   It follows CMAKE_CUDA_ARCHITECTURES, which defaults to 121 on Arm64 and 120 elsewhere. The two are
#                   independent: -DCMAKE_CUDA_ARCHITECTURES=120 on Arm64 builds for a discrete card in an Arm machine.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  if(BASALT_ARM64)
    set(CMAKE_CUDA_ARCHITECTURES 121 CACHE STRING "CUDA architectures" FORCE)
  else()
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures" FORCE)
  endif()
endif()

set(BASALT_CUDA_CC "")
foreach(_a IN LISTS CMAKE_CUDA_ARCHITECTURES)
  string(REGEX REPLACE "[-a].*$" "" _base "${_a}")     # 120-real / 121a are still 120 / 121
  # (Lapilli) 70: Volta, the V100
  if(NOT _base MATCHES "^(70|120|121)$" OR (BASALT_CUDA_CC AND NOT _base STREQUAL BASALT_CUDA_CC))
    message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is '${CMAKE_CUDA_ARCHITECTURES}': this build is for one compute capability, 7.0, 12.0 or 12.1 (peer-arch kernels are compiled separately)")
  endif()
  set(BASALT_CUDA_CC ${_base})
endforeach()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions
if(BASALT_CUDA_CC STREQUAL "70")
  # (Lapilli) a V100 build never launches them: CUDA 12.6 and 12.7 do not know sm_120a, so they build for sm_70 there (their
  # Blackwell instructions sit behind __CUDA_ARCH__ guards); a newer toolkit builds them for sm_120a, as Lapilli did before
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    set(BASALT_CUDA_ARCH_A "70")
  else()
    set(BASALT_CUDA_ARCH_A "120a-real")
  endif()
else()
  set(BASALT_CUDA_ARCH_A "${BASALT_CUDA_CC}a-real")
endif()
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
