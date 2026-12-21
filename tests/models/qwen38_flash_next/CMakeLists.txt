# Pre-migration serialization check needs neither HIP nor model weights:
# it compiles continuation_identity.cpp itself for its own fixture path and
# a HIP-free compile, instead of linking gufo_serving.
add_executable(qwen38_flash_next_continuation_identity_test continuation_identity_test.cpp
  ${PROJECT_SOURCE_DIR}/src/families/qwen/qwen4exp_engine/continuation_identity.cpp
  ${PROJECT_SOURCE_DIR}/src/models/qwen38_flash_next/traits.cpp)
target_include_directories(qwen38_flash_next_continuation_identity_test PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(qwen38_flash_next_continuation_identity_test PRIVATE
  gufo_qwen_qwen4exp_model)
target_compile_definitions(qwen38_flash_next_continuation_identity_test PRIVATE
  GUFO_IDENTITY_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures/continuation_identity")
add_test(NAME qwen38_flash_next_continuation_identity_test COMMAND qwen38_flash_next_continuation_identity_test)
set_tests_properties(qwen38_flash_next_continuation_identity_test PROPERTIES LABELS "cpu;qwen38_flash_next;cache;correctness")

# Flash-Next's own checks and its model-backed engine qualification. The shared
# engine's operator and CPU tests, its benches and the gpu_probe /
# reference_probe tools are in tests/families/qwen/qwen4exp/.
add_custom_target(qwen38_flash_next_tests)

function(add_qwen38_flash_next_test name library labels)
  set(target qwen38_flash_next_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_link_libraries(${target} PRIVATE ${library})
  add_test(NAME qwen38_flash_next.${name} COMMAND ${target})
  set_tests_properties(qwen38_flash_next.${name} PROPERTIES
    LABELS "qwen38_flash_next;${labels}")
  add_dependencies(qwen38_flash_next_tests ${target})
endfunction()

add_qwen38_flash_next_test(probe gufo_qwen38_flash_next "cpu")
add_qwen38_flash_next_test(config gufo_qwen38_flash_next "cpu")
# The MTP draft policy priced with this model's measured costs.
add_qwen38_flash_next_test(mtp_sampling
  "gufo_qwen38_flash_next;gufo_qwen_qwen4exp_engine_host" "cpu")
# The depth-14 limit: at seven every policy decision is v0.41.0's
# (tests/families/qwen/qwen4exp/upstream_mtp_policy.hpp).
add_qwen38_flash_next_test(mtp_depth
  "gufo_qwen38_flash_next;gufo_qwen_qwen4exp_engine_host" "cpu")
# The trimmed head's plan and fallback rules (head_trim.hpp).
add_qwen38_flash_next_test(head_trim
  "gufo_qwen38_flash_next;gufo_qwen_qwen4exp_engine_host" "cpu")
# GUFO_DISABLE_DECODE_* parsing and the startup line (decode_switches.hpp).
add_qwen38_flash_next_test(decode_switches gufo_qwen_qwen4exp_engine_host "cpu")

if (ENGINE_ENABLE_HIP)
  add_library(qwen38_flash_next_test_hip INTERFACE)
  target_link_libraries(qwen38_flash_next_test_hip INTERFACE
    gufo_qwen38_flash_next_hip gufo_qwen_qwen4exp_engine hip::host)

  add_executable(qwen38_flash_next_host_pressure_probe EXCLUDE_FROM_ALL
    host_pressure_probe.cpp)
  target_link_libraries(qwen38_flash_next_host_pressure_probe PRIVATE
    gufo_serving qwen38_flash_next_test_hip)
  add_executable(qwen38_flash_next_session_test EXCLUDE_FROM_ALL session_test.cpp)
  target_link_libraries(qwen38_flash_next_session_test PRIVATE gufo_serving
    qwen38_flash_next_test_hip)
  add_executable(qwen38_flash_next_snapshot_test EXCLUDE_FROM_ALL snapshot_test.cpp
    device_headroom_fault.cpp)
  target_link_libraries(qwen38_flash_next_snapshot_test PRIVATE
    qwen38_flash_next_test_hip ${CMAKE_DL_LIBS})
  add_executable(qwen38_flash_next_continuation_adapter_test EXCLUDE_FROM_ALL
    continuation_adapter_test.cpp reset_submission_fault.cpp
    device_headroom_fault.cpp)
  target_link_libraries(qwen38_flash_next_continuation_adapter_test PRIVATE
    qwen38_flash_next_test_hip ${CMAKE_DL_LIBS})
  # In-pass checkpoints through the component path against split passes, in
  # AR and MTP modes. Build it with qwen38_flash_next_model_tests. It needs
  # the model: QWEN38_FLASH_NEXT_MODEL names the first GGUF shard and
  # QWEN38_FLASH_NEXT_MTP_MODEL the MTP head. Without them it is skipped.
  add_test(NAME qwen38_flash_next.in_pass_checkpoints
    COMMAND qwen38_flash_next_continuation_adapter_test --in-pass-only)
  set_tests_properties(qwen38_flash_next.in_pass_checkpoints PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;rdna35;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # A DFlash2 snapshot beside a peer's decode graph capture on the shared
  # execution stream. QWEN38_FLASH_NEXT_DFLASH_MODEL names the drafter.
  add_test(NAME qwen38_flash_next.dflash2_peer_graph_capture
    COMMAND qwen38_flash_next_continuation_adapter_test --peer-capture-only)
  set_tests_properties(qwen38_flash_next.dflash2_peer_graph_capture PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;rdna35;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 600)
  # Layered prefill (SetPrefillYield) against lone runs, in AR and MTP modes.
  # Built with qwen38_flash_next_model_tests; needs the same model variables
  # and is skipped without them.
  add_executable(qwen38_flash_next_layered_prefill_test EXCLUDE_FROM_ALL
    layered_prefill_test.cpp)
  target_link_libraries(qwen38_flash_next_layered_prefill_test PRIVATE
    gufo_test_support qwen38_flash_next_test_hip)
  add_test(NAME qwen38_flash_next.layered_prefill
    COMMAND qwen38_flash_next_layered_prefill_test)
  set_tests_properties(qwen38_flash_next.layered_prefill PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;rdna35;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # Stages and a weight source that tag projections with a format_state,
  # against the default model (stage_seam_test.cpp).
  add_executable(qwen38_flash_next_stage_seam_test EXCLUDE_FROM_ALL
    stage_seam_test.cpp)
  target_link_libraries(qwen38_flash_next_stage_seam_test PRIVATE
    qwen38_flash_next_test_hip)
  add_test(NAME qwen38_flash_next.stage_seam
    COMMAND qwen38_flash_next_stage_seam_test)
  set_tests_properties(qwen38_flash_next.stage_seam PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;rdna35;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  # Planned decoding (PlanDecode, PlanBatch), as a TP=2 runner runs it,
  # against unplanned decoding on one host with MTP. Built with
  # qwen38_flash_next_model_tests; needs the same model variables and is
  # skipped without them.
  add_executable(qwen38_flash_next_planned_decode_test EXCLUDE_FROM_ALL
    planned_decode_test.cpp)
  target_link_libraries(qwen38_flash_next_planned_decode_test PRIVATE
    qwen38_flash_next_test_hip)
  add_test(NAME qwen38_flash_next.planned_decode
    COMMAND qwen38_flash_next_planned_decode_test)
  set_tests_properties(qwen38_flash_next.planned_decode PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;rdna35;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 600)
  # What TP=2 refuses (world size, DFlash2, LoRA, steering), and that a long
  # prefill reaches its first exchange, with a stub communicator on one
  # host. Needs the model variables; skipped without.
  add_executable(qwen38_flash_next_tp_refusal_test EXCLUDE_FROM_ALL
    tp_refusal_test.cpp)
  target_link_libraries(qwen38_flash_next_tp_refusal_test PRIVATE
    qwen38_flash_next_test_hip)
  add_test(NAME qwen38_flash_next.tp_refusal
    COMMAND qwen38_flash_next_tp_refusal_test)
  set_tests_properties(qwen38_flash_next.tp_refusal PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;rdna35;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 600)
  add_executable(qwen38_flash_next_continuation_probe EXCLUDE_FROM_ALL
    continuation_probe.cpp)
  target_link_libraries(qwen38_flash_next_continuation_probe PRIVATE
    qwen38_flash_next_test_hip)
  # Depth-14 probe build: every limit 7..14 against ordinary decoding, chains
  # past eight rows through ForwardWide (needs the model files; run by hand,
  # see the file's usage).
  add_executable(qwen38_flash_next_depth_session_test EXCLUDE_FROM_ALL
    depth_session_test.cpp)
  target_link_libraries(qwen38_flash_next_depth_session_test PRIVATE
    qwen38_flash_next_test_hip)
  # Item 283: draft limits 1, 2, 3, 4 and 6 decode copy-heavy prompts without a
  # wide copy, exactly as ordinary decoding and limit 7 (needs the model
  # files; run by hand, see the file's usage).
  add_executable(qwen38_flash_next_wide_copy_cap_test EXCLUDE_FROM_ALL
    wide_copy_cap_test.cpp)
  target_link_libraries(qwen38_flash_next_wide_copy_cap_test PRIVATE
    qwen38_flash_next_test_hip)
  # GUFO_DISABLE_DECODE_GRAPHS / GUFO_DISABLE_DECODE_OVERLAP leave decoding
  # exact at limits 7 and 14 (decode_switches.hpp). Built with
  # qwen38_flash_next_model_tests; needs the same model variables and is
  # skipped without them.
  add_executable(qwen38_flash_next_decode_switch_session_test EXCLUDE_FROM_ALL
    decode_switch_session_test.cpp)
  target_link_libraries(qwen38_flash_next_decode_switch_session_test PRIVATE
    qwen38_flash_next_test_hip)
  add_test(NAME qwen38_flash_next.decode_switch_session
    COMMAND qwen38_flash_next_decode_switch_session_test)
  set_tests_properties(qwen38_flash_next.decode_switch_session PROPERTIES
    LABELS "qwen38_flash_next;hip;gpu;rdna35;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE
    TIMEOUT 1800)
  add_custom_target(qwen38_flash_next_model_tests
    DEPENDS qwen38_flash_next_session_test qwen38_flash_next_snapshot_test
      qwen38_flash_next_text_lora_test
      qwen38_flash_next_continuation_adapter_test
      qwen38_flash_next_layered_prefill_test
      qwen38_flash_next_stage_seam_test
      qwen38_flash_next_planned_decode_test qwen38_flash_next_tp_refusal_test
      qwen38_flash_next_depth_session_test
      qwen38_flash_next_wide_copy_cap_test
      qwen38_flash_next_decode_switch_session_test)

endif()
