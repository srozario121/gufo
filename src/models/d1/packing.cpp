#include <algorithm>
#include <stdexcept>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/models/d1/model.hpp"
namespace gufo::models::d1 {
std::string Suffix(const lfm3::Tokenizer& /*tok*/, const Question& /*q*/,
                   std::string body) {
  body += tokenization::kImEnd;
  body += '\n';
  body += tokenization::kImStart;
  body += "assistant\n<think></think>";
  return body;
}
Prompt Pack(const lfm3::Tokenizer& tok, const std::string& prefix,
            const std::string& header, std::span<const std::string> suffixes,
            std::span<const Question> questions) {
  if (suffixes.empty() || suffixes.size() != questions.size() ||
      suffixes.size() > 128)
    throw std::invalid_argument("invalid d1 question pack");
  Prompt p;
  for (std::size_t i = 0; i < suffixes.size(); ++i) {
    const auto text = (i ? header : prefix) + suffixes[i];
    auto ids = tok.Encode(text);
    const auto base = p.tokens.size();
    // Text questions read one slot: the last token of their prompt.
    p.slots.push_back(base + ids.size() - 1);
    const auto suffix_tokens = tok.Encode(suffixes[i]).size();
    if (suffix_tokens > ids.size())
      throw std::invalid_argument("question suffix is not inside its prompt");
    const auto state = i ? 0 : ids.size() - suffix_tokens;
    p.groups.insert(p.groups.end(), state, -1);
    p.groups.insert(p.groups.end(), ids.size() - state, std::int32_t(i + 1));
    p.tokens.insert(p.tokens.end(), ids.begin(), ids.end());
  }
  return p;
}
}  // namespace gufo::models::d1
