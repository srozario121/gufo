// The fork's shared-engine hooks leave Qwen4-35B-A3B on upstream behaviour.
// Every fork feature in the shared qwen4exp engine is gated by a ModelTraits
// hook (or an option that defaults off); this model must keep each hook at
// its family default, so its engine runs exactly as upstream's.

#include <iostream>
#include <stdexcept>

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"

namespace {

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

}  // namespace

int main() {
  try {
    const auto& traits = gufo::models::qwen4_35b_a3b::Traits();
    // Blocking compute streams, as upstream (executor Options default).
    Require(!traits.non_blocking_compute_streams(),
            "Qwen4 compute streams must stay blocking");
    // No drafter timing on the completed log line, as upstream.
    Require(!traits.reports_drafter_timing(),
            "Qwen4 must not report drafter timing");
    // At most seven MTP drafts, as upstream.
    Require(traits.max_mtp_draft_tokens() == 7,
            "Qwen4 MTP limit must stay at seven");
    std::cout << "qwen4_35b_a3b fork defaults: upstream behaviour\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
