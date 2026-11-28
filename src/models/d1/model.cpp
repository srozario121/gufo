#include "src/models/d1/model.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "src/families/qwen/control_tokens/control_tokens.hpp"
#include "src/models/d1/lfm3/engine.hpp"
namespace gufo::models::d1 {
namespace {
using json::Value;
std::string Pretty(const Value& v, unsigned depth = 0) {
  if (!v.is_array() && !v.is_object())
    return v.dump();
  if (v.empty())
    return v.dump();
  std::string text = v.is_array() ? "[\n" : "{\n";
  std::size_t i = 0;
  auto append = [&](const std::string& prefix, const Value& item) {
    if (i++)
      text += ",\n";
    text +=
        std::string((depth + 1) * 2, ' ') + prefix + Pretty(item, depth + 1);
  };
  if (v.is_array())
    for (const auto& item : v.items())
      append("", item);
  else
    for (const auto& [name, item] : v.members())
      append(Value(name).dump() + ": ", item);
  return text + '\n' + std::string(depth * 2, ' ') + (v.is_array() ? "]" : "}");
}
}  // namespace
struct Model::Impl {
  std::shared_ptr<lfm3::Model> text;
  std::unique_ptr<core::GgufReader> reader;
  lfm3::Weights host;
  std::unique_ptr<lfm3::Session> session;
  std::mutex mutex;
  unsigned context{};
  lfm3::Model& backbone() { return *text; }
  const lfm3::Tokenizer& tokenizer() { return backbone().tokenizer(); }
};
Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;
std::unique_ptr<Model> Model::Load(const std::string& path,
                                   unsigned context) {
  auto model = std::unique_ptr<Model>(new Model);
  auto& m = *model->impl_;
  std::string error;
  m.reader = core::GgufReader::OpenFile(path, &error);
  if (!m.reader)
    throw std::runtime_error(error);
  auto w = lfm3::Weights::Bind(*m.reader, &error);
  if (!w)
    throw std::runtime_error(error);
  m.host = *w;
  if (!w->config.decision)
    throw std::invalid_argument("model is not a d1-Omni decision GGUF");
  if (!context || context > std::min(16384U, w->config.context))
    throw std::invalid_argument("decision context must be 1..16384");
  m.context = context;
  m.text = lfm3::Model::Load(path, &error);
  if (!m.text)
    throw std::runtime_error(error);
  m.session = m.backbone().CreateSession(context, &error);
  if (!m.session)
    throw std::runtime_error(error);
  return model;
}
json::Value Model::Decide(const Value& request) {
  auto& m = *impl_;
  std::lock_guard lock(m.mutex);
  const auto* qs = request.find("questions");
  if (!request.is_object() || !qs || !qs->is_object() || qs->empty() ||
      qs->size() > 128)
    throw std::invalid_argument(
        "questions must be an object with 1..128 named questions");
  RejectMedia(request);
  unsigned set_size = 16;  // d1-Omni-2B's recorded training set size.
  if (const auto* size = request.find("set_size")) {
    const double n = size->as_double(-1);
    if (!size->is_number() || n < 1 || n > 128 || std::floor(n) != n)
      throw std::invalid_argument("set_size must be a whole number in 1..128");
    set_size = unsigned(n);
  }
  std::vector<Question> questions;
  for (const auto& [name, value] : qs->members()) {
    auto q = ParseQuestion(m.tokenizer(), name, value);
    q.temperature =
        m.reader->GetMetadataFloat32("lfm3.decision.temperature." + q.type)
            .value_or(1);
    if (!std::isfinite(q.temperature) || q.temperature <= 0)
      throw std::runtime_error("invalid GGUF decision temperature");
    questions.push_back(std::move(q));
  }
  const auto plain = [&](std::string_view s) {
    return Plain(m.tokenizer(), s, m.host.config.vocab);
  };
  std::string prefix(m.tokenizer().Piece(m.tokenizer().Bos()));
  prefix += tokenization::kImStart;
  prefix += "user\n";
  const auto* state = request.find("state");
  if (state && !state->is_null())
    prefix += plain(state->is_string() ? state->str() : Pretty(*state)) +
              "\n\n\nQUESTION:\n";
  std::vector<std::string> suffixes;
  for (const auto& q : questions)
    suffixes.push_back(Suffix(m.tokenizer(), q, plain(q.body)));
  // A shared compact head projects only the vocabulary entries any answer
  // slot can read. Remap the tables to those compact output columns.
  std::vector<std::uint32_t> vocabulary;
  std::unordered_map<std::uint32_t, std::uint32_t> columns;
  auto remap = [&](auto& table) {
    for (auto& forms : table)
      for (auto& id : forms) {
        auto [at, added] = columns.emplace(id, vocabulary.size());
        if (added)
          vocabulary.push_back(id);
        id = at->second;
      }
  };
  for (auto& q : questions)
    remap(q.readout);
  auto answers = Value::object();
  std::size_t input_tokens = 0;
  std::vector<float> full_logits;
  const std::string header = state && !state->is_null() ? "QUESTION:\n" : "";
  for (std::size_t first = 0; first < questions.size(); first += set_size) {
    const auto count =
        std::min<std::size_t>(set_size, questions.size() - first);
    auto own_questions = std::span(questions).subspan(first, count);
    auto prompt =
        Pack(m.tokenizer(), prefix, header,
             std::span(suffixes).subspan(first, count), own_questions);
    const auto& ids = prompt.tokens;
    if (ids.size() > m.context)
      throw std::invalid_argument(
          "packed decision prompt exceeds --context; use a smaller set_size or "
          "larger context");
    // Text rows only: the engine embeds the token IDs itself.
    const std::span<const float> embeddings;
    std::vector<float> logits(prompt.slots.size() * vocabulary.size());
    std::string error;
    if (count == 1) {
      // set_size=1 primitives retain the established single-slot readout.
      full_logits.resize(m.host.config.vocab);
      if (!m.session->ForwardDecision(ids, embeddings, full_logits, &error))
        throw std::runtime_error(error);
      for (std::size_t i = 0; i < vocabulary.size(); ++i)
        logits[i] = full_logits[vocabulary[i]];
    } else if (!m.session->ForwardDecision(ids, embeddings, prompt.groups,
                                           prompt.slots, vocabulary, logits,
                                           &error))
      throw std::runtime_error(error);
    std::size_t slot = 0;
    for (const auto& q : own_questions) {
      auto own_logits = std::span(logits).subspan(slot * vocabulary.size(),
                                                  vocabulary.size());
      answers[q.name] = ReadAnswer(q, own_logits);
      ++slot;
    }
    input_tokens += ids.size();
  }
  auto result = Value::object();
  result["answers"] = answers;
  auto usage = Value::object();
  usage["input_tokens"] = input_tokens;
  usage["output_tokens"] = 0;
  result["usage"] = usage;
  return result;
}
}  // namespace gufo::models::d1
