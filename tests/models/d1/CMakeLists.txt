# d1-Omni-2B text decisions. The CPU tests need no weights; the HIP operator
# tests need gfx1151; the two probes need the d1 GGUF and are built explicitly.
add_custom_target(d1_tests)

function(add_d1_test name source library labels)
  set(target d1_${name}_test)
  add_executable(${target} ${source})
  target_link_libraries(${target} PRIVATE ${library})
  add_test(NAME d1.${name} COMMAND ${target})
  set_tests_properties(d1.${name} PROPERTIES LABELS "d1;${labels}")
  add_dependencies(d1_tests ${target})
endfunction()

add_d1_test(contract contract_test.cpp gufo_d1 "cpu")
add_d1_test(lfm3_config lfm3_config_test.cpp gufo_d1 "cpu")
add_d1_test(prompt prompt_test.cpp gufo_d1 "cpu")

if (ENGINE_ENABLE_HIP AND TARGET gufo_d1_hip)
  add_d1_test(ops ops_test.cpp gufo_d1_hip "hip;gpu;gfx1151")
  add_d1_test(lfm3_ops lfm3_ops_test.cpp gufo_d1_hip "hip;gpu;gfx1151")
  # Decision logits of packed fixtures from tools/d1/reference.py, read back
  # for comparison with the teacher (see tools/d1/README.md).
  add_executable(d1_forward_probe EXCLUDE_FROM_ALL forward_probe.cpp)
  target_link_libraries(d1_forward_probe PRIVATE gufo_d1_hip)
  # Causal backbone logits on the GPU against the FP32 CPU oracle.
  add_executable(d1_lfm3_probe EXCLUDE_FROM_ALL lfm3_probe.cpp)
  target_link_libraries(d1_lfm3_probe PRIVATE gufo_d1_reference gufo_d1_hip)
  # gufo_d1_hip links hip::host privately, so the GPU tests and probes take
  # it themselves for the HIP platform definitions and runtime API.
  foreach(target d1_ops_test d1_lfm3_ops_test d1_forward_probe d1_lfm3_probe)
    target_link_libraries(${target} PRIVATE hip::host)
  endforeach()
endif()
