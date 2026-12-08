# Qwen4-35B-A3B's own checks. The shared engine's tests are in
# tests/families/qwen/qwen4exp/; the probe test is in the extension
# (src/models/qwen4_35b_a3b/tests/).
add_custom_target(qwen4_35b_a3b_tests)

# The MTP draft policy priced with this model's measured costs.
add_executable(qwen4_35b_a3b_mtp_sampling_test mtp_sampling_test.cpp)
target_link_libraries(qwen4_35b_a3b_mtp_sampling_test PRIVATE
  gufo_qwen4_35b_a3b gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4_35b_a3b.mtp_sampling COMMAND qwen4_35b_a3b_mtp_sampling_test)
set_tests_properties(qwen4_35b_a3b.mtp_sampling PROPERTIES
  LABELS "qwen4_35b_a3b;cpu")
add_dependencies(qwen4_35b_a3b_tests qwen4_35b_a3b_mtp_sampling_test)

# The fork's shared-engine hooks stay at their upstream defaults for this
# model (fork_defaults_test.cpp).
add_executable(qwen4_35b_a3b_fork_defaults_test fork_defaults_test.cpp)
target_link_libraries(qwen4_35b_a3b_fork_defaults_test PRIVATE
  gufo_qwen4_35b_a3b gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4_35b_a3b.fork_defaults
  COMMAND qwen4_35b_a3b_fork_defaults_test)
set_tests_properties(qwen4_35b_a3b.fork_defaults PROPERTIES
  LABELS "qwen4_35b_a3b;cpu")
add_dependencies(qwen4_35b_a3b_tests qwen4_35b_a3b_fork_defaults_test)

# The trimmed head's plan, compact copy runs and fallback references
# (qwen4exp_engine/head_trim.hpp) on Qwen4's Q6_K and Q8_0 heads.
add_executable(qwen4_35b_a3b_head_trim_test head_trim_test.cpp)
target_link_libraries(qwen4_35b_a3b_head_trim_test PRIVATE
  gufo_qwen_qwen4exp_engine_host)
add_test(NAME qwen4_35b_a3b.head_trim COMMAND qwen4_35b_a3b_head_trim_test)
set_tests_properties(qwen4_35b_a3b.head_trim PROPERTIES
  LABELS "qwen4_35b_a3b;cpu")
add_dependencies(qwen4_35b_a3b_tests qwen4_35b_a3b_head_trim_test)
