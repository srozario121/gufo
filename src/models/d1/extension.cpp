#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/registry.hpp>
#include <string>
#include <string_view>

#include "src/models/d1/lfm3/config.hpp"
#include "src/models/d1/probe.hpp"

namespace gufo::models::d1 {
namespace {
std::unique_ptr<core::GgufReader> Open(std::string_view model_root,
                                       std::string* error) {
  const std::string path(model_root);
  if (path.size() < 5 || path.substr(path.size() - 5) != ".gguf") {
    if (error != nullptr)
      *error = "d1 needs a .gguf model file: " + path;
    return nullptr;
  }
  std::string message;
  auto reader = core::GgufReader::OpenFile(path, &message);
  if (!reader && error != nullptr)
    *error = "cannot read " + path + ": " + message;
  return reader;
}
}  // namespace

bool ProbeD1(std::string_view model_root) {
  auto reader = Open(model_root, nullptr);
  if (!reader)
    return false;
  const auto architecture = reader->GetMetadataString("general.architecture");
  const auto type = reader->GetMetadataString("lfm3.decision.type");
  const bool causal =
      reader->GetMetadataBool("lfm3.attention.causal").value_or(true);
  return architecture == "lfm3" && !causal && type == "lfm3-d1-omni";
}

bool ResolveD1Artifacts(std::string_view model_root, std::string* error) {
  auto reader = Open(model_root, error);
  if (!reader)
    return false;
  std::string message;
  const auto config = lfm3::Config::FromGguf(*reader, &message);
  if (!config || !config->decision) {
    if (error != nullptr)
      *error = "unsupported d1 model " + std::string(model_root) +
               (message.empty() ? "" : ": " + message);
    return false;
  }
  return true;
}

}  // namespace gufo::models::d1

// The CPU entry registers the probe so a build without HIP names the model
// and reports the provider as unavailable; the HIP entry adds the runner.
void d1_register(gufo::ext::Registry& registry) {
  using namespace gufo::models::d1;
  registry.AddDecisionProvider({
      .id = std::string(kProviderId),
      .probe = &ProbeD1,
      .resolve = &ResolveD1Artifacts,
      .create = nullptr,
  });
}
