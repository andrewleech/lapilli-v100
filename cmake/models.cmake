# The models a build contains. Adding a model is one word in BASALT_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace basalt::models::<arch>, with make_adapter()), gated by
# `if(BASALT_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(BASALT_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next mistral5 museglimmer)

# Deprecated architectures remain available by explicit selection. Give each a successor for the loader diagnostic.
set(BASALT_DEPRECATED_MODELS qwen35moe)
set(BASALT_SUCCESSOR_qwen35moe "Qwen4-35B-A3B (qwen4exp)")

# BASALT_MODELS defaults to "all", which picks up new non-deprecated models automatically.
# The cache keeps the word, not the list: a list would stay in the folder and leave every newer model out. A folder that
# already holds a value keeps it.
set(BASALT_MODELS all CACHE STRING
    "Models to build: all (the default), or a semicolon list from: ${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" ", " _basalt_valid "${BASALT_BUILTIN_MODELS}")
if(NOT BASALT_MODELS)
  message(FATAL_ERROR "BASALT_MODELS is empty: leave it out to build the default models, or give a semicolon list from: "
                      "${_basalt_valid} (quote the list, as in \"-DBASALT_MODELS=qwen4exp;deepseek41\")")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(BASALT_MODELS STREQUAL "all")
  set(BASALT_MODELS ${BASALT_BUILTIN_MODELS})
  # (Lapilli) For a V100, `all` is the models Lapilli runs there, the Qwen3.6-35B-A3B (qwen35moe, which Basalt 0.12.0 left out of
  # its default build) included. Left out: ernie55, which does not compile for one (a kernel of mla_dsa_indexer.cuh that the
  # host compiler never sees, issue 47); glm5next, never tried on one; museglimmer, whose kernels are Blackwell's (attn_mma.cu,
  # attn_prompt.cu, vision/kernels.cu: instructions a V100 does not have, not ported yet). Naming one takes BASALT_UNPORTED_MODELS.
  if(BASALT_CUDA_CC EQUAL 70)
    list(REMOVE_ITEM BASALT_MODELS ernie55 glm5next museglimmer)
  else()
    list(REMOVE_ITEM BASALT_MODELS ${BASALT_DEPRECATED_MODELS})
  endif()
endif()

# (Lapilli) Why a model that `all` leaves out does not run on a V100. Naming one stops here, with its reason, rather than halfway
# through the build with an error of the compiler; whoever ports it adds the option.
set(BASALT_NO_V100_ernie55 "it does not compile for one (issue 47)")
set(BASALT_NO_V100_glm5next "it was never tried on one")
set(BASALT_NO_V100_museglimmer "its kernels use instructions that a V100 does not have")
option(BASALT_UNPORTED_MODELS "(Lapilli) Build the models named in BASALT_MODELS even when no V100 runs them: to port one" OFF)

list(REMOVE_DUPLICATES BASALT_MODELS)
foreach(_m IN LISTS BASALT_MODELS)
  if(NOT _m IN_LIST BASALT_BUILTIN_MODELS)
    message(FATAL_ERROR "BASALT_MODELS names '${_m}', which is not a Basalt model. Valid: all, ${_basalt_valid}")
  endif()
  if(BASALT_CUDA_CC EQUAL 70 AND DEFINED BASALT_NO_V100_${_m} AND NOT BASALT_UNPORTED_MODELS)
    message(FATAL_ERROR "BASALT_MODELS names '${_m}', a model of Basalt that Lapilli does not run on a V100 yet: ${BASALT_NO_V100_${_m}}. "
                        "Give -DBASALT_MODELS=all to build every model it runs there, or a list without '${_m}'. "
                        "To port it, add -DBASALT_UNPORTED_MODELS=ON.")
  endif()
endforeach()

foreach(_m IN LISTS BASALT_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST BASALT_MODELS)
    set(BASALT_MODEL_${_up} ON)
  else()
    set(BASALT_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "basalt: models ${BASALT_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_basalt_registrations "")
foreach(_m IN LISTS BASALT_MODELS)
  string(APPEND _basalt_registrations "BASALT_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_basalt_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _basalt_known "${BASALT_BUILTIN_MODELS}")
string(REPLACE ";" "," _basalt_built "${BASALT_MODELS}")

set(_basalt_successors "")
foreach(_m IN LISTS BASALT_DEPRECATED_MODELS)
  if(NOT _m IN_LIST BASALT_BUILTIN_MODELS OR NOT BASALT_SUCCESSOR_${_m})
    message(FATAL_ERROR "Deprecated model '${_m}' needs a built-in architecture and successor")
  endif()
  string(APPEND _basalt_successors "{\"${_m}\", \"${BASALT_SUCCESSOR_${_m}}\"},\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/deprecated_models.inc CONTENT "${_basalt_successors}" @ONLY)
