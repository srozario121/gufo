#ifndef GUFO_MODELS_D1_MODEL_HPP_
#define GUFO_MODELS_D1_MODEL_HPP_
#include <gufo/ext/json.hpp>
#include <memory>

#include "src/models/d1/lfm3/tokenizer.hpp"
namespace gufo::models::d1 {
struct Question {
  std::string name, type, body;
  json::Value instructions;
  std::vector<std::string> labels;
  std::vector<std::vector<std::uint32_t>> readout;
  float temperature{};
};
// Text questions only: noul, choice and score. Box questions need a picture,
// so ParseQuestion rejects them, as it rejects spoken instructions.
// Control-token spellings in caller text are broken with U+200B, as upstream.
std::string Plain(const lfm3::Tokenizer& tokenizer, std::string_view text,
                  unsigned vocab);
Question ParseQuestion(const lfm3::Tokenizer& tokenizer,
                       const std::string& name, const json::Value& question);
// Upstream d1 reads pictures and WAV audio from `images`, `files` and
// `media`. This build has no vision or audio encoder, so a request naming any
// of them is refused (std::invalid_argument) rather than answered without
// that evidence.
void RejectMedia(const json::Value& request);
struct Prompt {
  std::vector<std::uint32_t> tokens, slots;
  std::vector<std::int32_t> groups;
};
// One text state and up to 128 questions, following LiquidAI's pack_set layout.
Prompt Pack(const lfm3::Tokenizer& tokenizer, const std::string& prefix,
            const std::string& header, std::span<const std::string> suffixes,
            std::span<const Question> questions);
std::string Suffix(const lfm3::Tokenizer& tokenizer, const Question& question,
                   std::string body);
std::vector<double> Probabilities(
    std::span<const std::vector<std::uint32_t>> readout,
    std::span<const float> logits, double temperature);
json::Value ReadAnswer(const Question& question, std::span<const float> logits);
class Model {
public:
  ~Model();
  static std::unique_ptr<Model> Load(const std::string& path,
                                     unsigned context = 8192);
  // Same request/response shape as the official GGUF /v1/systemone interface,
  // for text state and text questions. Requests carrying images, files
  // (audio) or media are rejected with std::invalid_argument.
  json::Value Decide(const json::Value& request);

private:
  Model();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace gufo::models::d1
#endif
