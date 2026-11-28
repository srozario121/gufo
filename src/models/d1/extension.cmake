# d1-Omni-2B decision extension, text only: the LFM3 backbone under lfm3/ and
# the d1 prompt, packing and readout. Ported from upstream gufo's lfm3 branch.

gufo_extension_target(
  NAME gufo_d1
  SOURCES
    lfm3/config.cpp
    lfm3/weights.cpp
    lfm3/tokenizer.cpp
    prompt.cpp
    packing.cpp
    extension.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_core
    gufo_qwen_control_tokens
    gufo_qwen_text
    ICU::uc
    ICU::i18n
)

if(TARGET gufo_d1)
  target_include_directories(gufo_d1 PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()

# FP32 CPU oracle of the backbone, built only for the d1_lfm3_probe tool.
if(TARGET gufo_d1)
  add_library(gufo_d1_reference STATIC EXCLUDE_FROM_ALL
    ${GUFO_EXTENSION_BUILD_ROOT}/lfm3/reference.cpp)
  target_link_libraries(gufo_d1_reference PUBLIC gufo_d1)
  target_compile_options(gufo_d1_reference PRIVATE -O2)
endif()

gufo_extension_target(
  NAME gufo_d1_hip
  SOURCES
    lfm3/engine.cpp
    model.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_d1
    gufo_qwen_hip_common
    gufo_qwen_kernels
    hip::host
)

if(TARGET gufo_d1_hip)
  gufo_extension_hip_sources(gufo_d1_hip
    SOURCES
      lfm3/hip/ops.hip
  )
  target_compile_definitions(gufo_d1_hip PUBLIC ENGINE_ENABLE_HIP=1)
  # Upstream compiles the LFM3 operators at -O3 and nothing else: no fast-math
  # and the compiler's default FP contraction, like gufo_qwen_kernels.
  target_compile_options(gufo_d1_hip PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3>)
  target_include_directories(gufo_d1_hip PUBLIC
    ${PROJECT_SOURCE_DIR}
    ${GUFO_EXTENSION_BUILD_ROOT}
  )
endif()
