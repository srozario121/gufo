#pragma once

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>
#include <string_view>

namespace gufo::models::d1 {

inline constexpr std::string_view kProviderId = "d1-omni-2b";

// A d1-Omni GGUF: LFM3 architecture, bidirectional full attention and the
// lfm3-d1-omni decision type.
[[nodiscard]] bool ProbeD1(std::string_view model_root);
[[nodiscard]] bool ResolveD1Artifacts(std::string_view model_root,
                                      std::string* error);

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::unique_ptr<ext::DecisionRunner> CreateD1Runner(
    const ext::DecisionRunnerOptions& options, std::string* error);
#endif

}  // namespace gufo::models::d1
