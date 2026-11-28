#include <exception>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/d1_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <memory>
#include <string>

#include "src/models/d1/model.hpp"
#include "src/models/d1/probe.hpp"

namespace gufo::models::d1 {

#if defined(ENGINE_ENABLE_HIP)
namespace {
class D1Runner : public ext::DecisionRunner {
public:
  explicit D1Runner(std::unique_ptr<Model> model) : model_(std::move(model)) {}
  json::Value Decide(const json::Value& request) override {
    return model_->Decide(request);
  }
  // Text only: the vision and audio encoders are not part of this build.
  bool Multimodal() const override { return false; }
  std::string ModelId() const override { return std::string(kProviderId); }

private:
  std::unique_ptr<Model> model_;
};
}  // namespace

std::unique_ptr<ext::DecisionRunner> CreateD1Runner(
    const ext::DecisionRunnerOptions& options, std::string* error) {
  if (!options.projector_path.empty()) {
    *error = "d1 answers text only in this build; --mmproj is not supported";
    return nullptr;
  }
  if (options.maximum_context_tokens == 0 ||
      options.maximum_context_tokens > 16384) {
    *error = "d1 decision context must be 1..16384";
    return nullptr;
  }
  try {
    return std::make_unique<D1Runner>(Model::Load(
        options.model_root, unsigned(options.maximum_context_tokens)));
  } catch (const std::exception& e) {
    *error = e.what();
    return nullptr;
  }
}
#endif

}  // namespace gufo::models::d1

void d1_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_d1::kProvider_d1_omni_2b);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::d1;
  registry.AddDecisionProvider({
      .id = std::string(kProviderId),
      .probe = &ProbeD1,
      .resolve = &ResolveD1Artifacts,
      .create = &CreateD1Runner,
  });
#endif
}
