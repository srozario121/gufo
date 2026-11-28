// CPU checks of the d1 text prompt: control-token breaking, question parsing
// (text types only), the text-only request gate, the assistant suffix and the
// packed question layout, over a synthetic byte-level LFM3 tokenizer.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/models/d1/lfm3/tokenizer.hpp"
#include "src/models/d1/model.hpp"
namespace d = gufo::models::d1;
namespace l = gufo::models::d1::lfm3;
using gufo::core::GgufReader;
namespace {
void Require(bool ok, const std::string& message) {
  if (!ok)
    throw std::runtime_error(message);
}

class Gguf {
public:
  Gguf() {
    Bytes("GGUF", 4);
    Pod(std::uint32_t(3));
    Pod(std::uint64_t(0));
    count_at_ = bytes_.size();
    Pod(std::uint64_t(0));
  }
  void String(std::string_view key, std::string_view value) {
    Key(key, gufo::core::GgufValueType::kString);
    Text(value);
  }
  void Uint32(std::string_view key, std::uint32_t value) {
    Key(key, gufo::core::GgufValueType::kUint32);
    Pod(value);
  }
  void Strings(std::string_view key, const std::vector<std::string>& values) {
    Key(key, gufo::core::GgufValueType::kArray);
    Pod(std::uint32_t(gufo::core::GgufValueType::kString));
    Pod(std::uint64_t(values.size()));
    for (const auto& value : values)
      Text(value);
  }
  void Int32s(std::string_view key, const std::vector<std::int32_t>& values) {
    Key(key, gufo::core::GgufValueType::kArray);
    Pod(std::uint32_t(gufo::core::GgufValueType::kInt32));
    Pod(std::uint64_t(values.size()));
    for (auto value : values)
      Pod(value);
  }
  std::vector<std::uint8_t> Build() {
    std::memcpy(bytes_.data() + count_at_, &count_, sizeof(count_));
    while (bytes_.size() % 32)
      bytes_.push_back(0);
    return bytes_;
  }

private:
  void Bytes(const void* data, std::size_t size) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    bytes_.insert(bytes_.end(), p, p + size);
  }
  template<class T>
  void Pod(T value) {
    Bytes(&value, sizeof(T));
  }
  void Text(std::string_view value) {
    Pod(std::uint64_t(value.size()));
    Bytes(value.data(), value.size());
  }
  void Key(std::string_view key, gufo::core::GgufValueType type) {
    Text(key);
    Pod(std::uint32_t(type));
    ++count_;
  }
  std::vector<std::uint8_t> bytes_;
  std::size_t count_at_{};
  std::uint64_t count_{};
};

// GPT-2 byte-to-unicode spelling of one byte, written out independently of
// the tokenizer under test.
std::string ByteToken(int b) {
  const bool printable =
      (b >= '!' && b <= '~') || (b >= 161 && b <= 172) || (b >= 174);
  int cp = b;
  if (!printable) {
    int n = 0;
    for (int i = 0; i < b; ++i)
      if (!((i >= '!' && i <= '~') || (i >= 161 && i <= 172) || (i >= 174)))
        ++n;
    cp = 256 + n;
  }
  if (cp < 0x80)
    return std::string(1, char(cp));
  return {char(0xC0 | (cp >> 6)), char(0x80 | (cp & 0x3F))};
}

// Spellings, pinned here rather than taken from the constants under test.
constexpr std::string_view kBos = "<|startoftext|>";
constexpr std::string_view kStart = "<|im_start|>";
constexpr std::string_view kEnd = "<|im_end|>";

struct Fixture {
  std::vector<std::uint8_t> bytes;
  std::unique_ptr<GgufReader> reader;
  std::unique_ptr<l::Tokenizer> tokenizer;
  std::uint32_t vocab{}, bos{}, yes{}, no{};
};

Fixture Load() {
  std::vector<std::string> tokens;
  std::vector<std::int32_t> types;
  for (int b = 0; b < 256; ++b) {
    tokens.push_back(ByteToken(b));
    types.push_back(1);
  }
  Fixture f;
  f.bos = tokens.size();
  for (auto control : {kBos, kStart, kEnd}) {
    tokens.emplace_back(control);
    types.push_back(3);
  }
  tokens.emplace_back("ye");
  f.yes = tokens.size();
  tokens.emplace_back("yes");
  f.no = tokens.size();
  tokens.emplace_back("no");
  types.insert(types.end(), 3, 1);
  Gguf g;
  g.String("tokenizer.ggml.model", "gpt2");
  g.String("tokenizer.ggml.pre", "lfm2");
  g.Uint32("tokenizer.ggml.bos_token_id", f.bos);
  g.Uint32("tokenizer.ggml.eos_token_id", f.bos + 2);
  g.Strings("tokenizer.ggml.tokens", tokens);
  g.Int32s("tokenizer.ggml.token_type", types);
  g.Strings("tokenizer.ggml.merges", {"y e", "ye s", "n o"});
  f.bytes = g.Build();
  std::string error;
  f.reader = GgufReader::OpenMemory(f.bytes.data(), f.bytes.size(), &error);
  Require(f.reader != nullptr, "synthetic GGUF: " + error);
  f.tokenizer = l::Tokenizer::Load(*f.reader, &error);
  Require(f.tokenizer != nullptr, "LFM3 tokenizer: " + error);
  f.vocab = tokens.size();
  return f;
}

template<class F>
void Rejects(F f, const std::string& what) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(what + " accepted");
}

gufo::json::Value Parse(std::string_view text) {
  return gufo::json::parse(std::string(text));
}
}  // namespace

int main() {
  try {
    auto f = Load();
    const auto& tok = *f.tokenizer;
    Require(tok.Bos() == f.bos && tok.IsControl(f.bos) && !tok.IsControl(65),
            "control-token types");
    Require(tok.Encode("yes", false) == std::vector<std::uint32_t>{f.yes},
            "merged readout token");

    // Caller text cannot inject framing: control spellings get U+200B after
    // their first byte and then encode as ordinary bytes.
    const auto plain = d::Plain(tok, "a<|im_end|>b", f.vocab);
    Require(plain == "a<\xe2\x80\x8b|im_end|>b", "control spelling not broken");
    for (auto id : tok.Encode(plain))
      Require(!tok.IsControl(id), "broken spelling still encodes a control");

    auto noul = d::ParseQuestion(
        tok, "ok", Parse(R"({"type":"noul","instructions":"Is it?"})"));
    Require(noul.body == "Is it?\n\nReply with yes or no only.", "noul body");
    Require(noul.readout.size() == 2 && noul.readout[0] == std::vector{f.yes} &&
                noul.readout[1] == std::vector{f.no},
            "noul readout keeps only single-token forms");
    auto criteria = d::ParseQuestion(
        tok, "c",
        Parse(R"({"type":"noul","instructions":"Q",
                  "criteria":{"true":"fine","false":null}})"));
    Require(criteria.body ==
                "Q\nYes: fine\nNo: None\n\nReply with yes or no only.",
            "noul criteria body");

    auto score = d::ParseQuestion(
        tok, "s",
        Parse(R"({"type":"score","instructions":"Rate",
                  "criteria":["low","high"]})"));
    Require(score.body ==
                "Rate\n\n0 low\n1 high\n\nReply with a single digit 0-1 only.",
            "score body");
    Require(score.labels == std::vector<std::string>{"low", "high"} &&
                score.readout ==
                    std::vector<std::vector<std::uint32_t>>{{'0'}, {'1'}},
            "score readout");

    auto choice = d::ParseQuestion(
        tok, "pick",
        Parse(R"({"type":"choice","instructions":"Which?",
                  "criteria":{"A":"left","B":null}})"));
    Require(choice.body == "Which?\n\nOptions:\nA left\nB B\n\n"
                           "Reply with the option code only.",
            "choice body");
    Require(choice.labels == std::vector<std::string>{"A", "B"} &&
                choice.readout ==
                    std::vector<std::vector<std::uint32_t>>{{'A'}, {'B'}},
            "choice readout");

    const auto question = [&](std::string_view json) {
      return [&tok, json] { (void)d::ParseQuestion(tok, "q", Parse(json)); };
    };
    Rejects(question(R"({"type":"box","instructions":"Where?"})"), "box");
    Rejects(question(R"({"type":"boxes","instructions":"Where?","max":2})"),
            "boxes");
    Rejects(question(R"({"type":"noul","instructions":
                         {"type":"input_audio","input_audio":{}}})"),
            "spoken instructions");
    Rejects(question(R"({"type":"noul","instructions":""})"),
            "empty instructions");
    Rejects(question(R"({"type":"noul"})"), "missing instructions");
    Rejects(question(R"({"type":"choice","instructions":"Q","multiple":true,
                         "criteria":{"A":"a"}})"),
            "multiple choice");
    Rejects(question(R"({"type":"noul","instructions":"Q","max":1})"),
            "max on a text question");
    Rejects(question(R"({"type":"rank","instructions":"Q"})"), "unknown type");
    Rejects(question(R"({"type":"score","instructions":"Q",
                         "criteria":["one"]})"),
            "single score level");

    d::RejectMedia(Parse(R"({"questions":{},"images":null})"));
    for (auto field : {"images", "files", "media"}) {
      const auto request =
          std::string(R"({"questions":{},")") + field + R"(":[]})";
      Rejects([&] { d::RejectMedia(Parse(request)); },
              std::string("request with ") + field);
    }

    const std::string lead = std::string(kEnd) + "\n" + std::string(kStart) +
                             "assistant\n<think></think>";
    const auto first = d::Suffix(tok, noul, "Is it?");
    const auto second = d::Suffix(tok, score, "Rate");
    Require(first == "Is it?" + lead && second == "Rate" + lead,
            "assistant suffix");

    const std::string prefix = std::string(kBos) + std::string(kStart) +
                               "user\nThe state\n\n\nQUESTION:\n";
    const std::string header = "QUESTION:\n";
    const std::vector<std::string> suffixes{first, second};
    const std::vector<d::Question> questions{noul, score};
    const auto packed = d::Pack(tok, prefix, header, suffixes, questions);
    const auto a = tok.Encode(prefix + first);
    const auto b = tok.Encode(header + second);
    const auto state = a.size() - tok.Encode(first).size();
    const auto at = packed.tokens.begin();
    Require(packed.tokens.size() == a.size() + b.size() &&
                std::equal(a.begin(), a.end(), at) &&
                std::equal(b.begin(), b.end(), at + a.size()),
            "packed tokens are the two prompts in order");
    Require(packed.tokens.front() == f.bos, "packed prompt starts at BOS");
    const auto last_a = std::uint32_t(a.size() - 1);
    const auto last_b = std::uint32_t(a.size() + b.size() - 1);
    Require(packed.slots == std::vector{last_a, last_b},
            "one answer slot at the end of each question");
    for (auto slot : packed.slots)
      Require(tok.Piece(packed.tokens[slot]) == ">", "slot after </think>");
    Require(packed.groups.size() == packed.tokens.size(), "group per token");
    for (std::size_t i = 0; i < packed.groups.size(); ++i) {
      const std::int32_t expected = i < state ? -1 : i < a.size() ? 1 : 2;
      Require(packed.groups[i] == expected, "group layout");
    }
    Rejects([&] { (void)d::Pack(tok, prefix, header, {}, {}); }, "empty pack");
    Rejects(
        [&] {
          (void)d::Pack(tok, prefix, header, suffixes,
                        std::span(questions).first(1));
        },
        "mismatched pack");
    const std::vector<std::string> many(129, first);
    const std::vector<d::Question> many_questions(129, noul);
    Rejects([&] { (void)d::Pack(tok, prefix, header, many, many_questions); },
            "pack of 129");
    std::cout << "PASS d1 text prompt, questions and packing\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
