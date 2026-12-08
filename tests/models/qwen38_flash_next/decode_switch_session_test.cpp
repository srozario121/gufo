// Decode switches (decode_switches.hpp) on the depth-14 probe build: with
// GUFO_DISABLE_DECODE_GRAPHS=1 (1-8-row target passes run eagerly),
// GUFO_DISABLE_DECODE_OVERLAP=1 (no shared-expert side stream) or
// GUFO_DISABLE_WIDE16=1 (9-16-row chains verify through ForwardWide), decoding
// must be exactly what it is with every switch unset: the same tokens, cycle
// widths, draft counts and sampler state, at MTP limits 7 and 14, greedy with
// and without penalties and seeded sampled, on a prompt-lookup prompt and a
// prose prompt. Ordinary (autoregressive) decoding is compared too: its
// one-row passes are graphs as well. Greedy speculative decoding must also
// emit ordinary decoding's tokens. Every mismatch fails the run.
//
// Executor::Create reads the switches, so each configuration loads the model
// again with its environment; each load prints the [decode-switches] line
// that shows what took effect.
//
// Usage: decode_switch_session_test --model FIRST.gguf --mtp-model MTP.gguf
//          [--vocab-trim-set IDS]
// Without flags it reads QWEN38_FLASH_NEXT_MODEL (the first GGUF shard) and
// QWEN38_FLASH_NEXT_MTP_MODEL (the MTP head), as CTest runs it; without the
// model paths it is skipped (exit 77).

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/decode_switches.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "tests/models/qwen38_flash_next/flash_next_options.hpp"
#include "tests/models/qwen38_flash_next/mtp_replay.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace sampling = gufo::sampling;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

constexpr std::size_t kTokens = 256;
constexpr std::array<std::uint32_t, 2> kLimits{7, 14};

struct Args {
  std::string model, mtp, trim;
};

qfn::ModelOptions Options(const Args& args, std::uint32_t limit) {
  qfn::ModelOptions options{.max_context = 4096,
                            .mtp_model_path = args.mtp,
                            .max_draft_tokens = limit,
                            .decode_concurrency = 1};
  if (!args.trim.empty()) {
    options.head_trim_set_path = args.trim;
    options.head_trim_threshold = 0.25F;
    options.head_trim_discard_aware = true;
    options.head_trim_skip_scored = true;
  }
  return qwen38_flash_next_test::FlashNext(options);
}

/// A configuration's environment: GUFO_DISABLE_DECODE_GRAPHS,
/// GUFO_DISABLE_DECODE_OVERLAP and GUFO_DISABLE_WIDE16, nullptr for unset.
struct Switches {
  std::string name;
  const char* graphs;
  const char* overlap;
  const char* wide16;
};

const std::array<Switches, 4> kSwitches{{
    {"unset", nullptr, nullptr, nullptr},  // the reference: must run first
    {"graphs-off", "1", nullptr, nullptr},
    {"overlap-off", nullptr, "1", nullptr},
    // Item 94: 9-16-row chains verify through ForwardWide again. Equal
    // results mean the one-pass verification changed no bit end to end.
    {"wide16-off", nullptr, nullptr, "1"},
}};

void Apply(const Switches& s) {
  for (const auto& [name, value] :
       {std::pair{qfn::kDisableDecodeGraphsEnv, s.graphs},
        std::pair{qfn::kDisableDecodeOverlapEnv, s.overlap},
        std::pair{qfn::kDisableWide16Env, s.wide16}}) {
    if (value == nullptr)
      unsetenv(name);
    else
      setenv(name, value, 1);
  }
}

std::vector<std::int32_t> Ordinary(qfn::Model& model,
                                   std::span<const std::int32_t> prompt,
                                   const sampling::SamplingConfig& config) {
  std::string error;
  auto session = model.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     4096, &error);
  Require(session && session->Sync(prompt, &error), error);
  sampling::SamplerState sampler(
      config, std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
  std::vector<std::int32_t> tokens;
  while (tokens.size() < kTokens) {
    qfn::Session::DecodeResult step;
    Require(session->DecodeStep(1, sampler, &step, &error, false), error);
    Require(step.tokens.size() == 1, "ordinary decoding made no progress");
    tokens.push_back(step.tokens.front());
  }
  return tokens;
}

gufo::test::MtpReplay Speculative(qfn::Model& model,
                                  std::span<const std::int32_t> prompt,
                                  const sampling::SamplingConfig& config) {
  std::string error;
  auto session =
      model.CreateSession(gufo::core::SessionMode::kSpeculative, 4096, &error);
  Require(session && session->Sync(prompt, &error), error);
  sampling::SamplerState sampler(
      config, std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
  return gufo::test::DecodeMtpReplay(*session, sampler, kTokens);
}

struct Prompt {
  std::string name;
  std::vector<std::int32_t> tokens;
};

std::vector<Prompt> MakePrompts(const qfn::Model& model) {
  std::vector<Prompt> prompts(2);
  prompts[0].name = "repeated";  // prompt lookup copies long chains
  const auto pattern = model.Tokenize(
      "def area(width, height):\n    return width * height\n\n"
      "The quick brown fox jumps over the lazy dog. ");
  Require(!pattern.empty(), "empty prompt pattern");
  for (std::size_t i = 0; i < 1024; ++i)
    prompts[0].tokens.push_back(pattern[i % pattern.size()]);
  prompts[1].name = "prose";  // neural drafts only, mostly
  prompts[1].tokens = model.Tokenize(
      "Write a short, careful explanation of how a binary search tree keeps "
      "its keys ordered, then give a Python class with insert, search and "
      "in-order traversal methods, with comments.");
  Require(!prompts[1].tokens.empty(), "empty prose prompt");
  return prompts;
}

const std::array<sampling::SamplingConfig, 3> kConfigs{{
    {.seed = 1},
    {.seed = 1,
     .repeat_penalty = 1.1F,
     .repeat_last_n = 64,
     .frequency_penalty = 0.2F,
     .presence_penalty = 0.1F},
    {.temperature = 0.7F, .top_k = 40, .top_p = 0.95F, .seed = 73},
}};
const std::array<std::string_view, 3> kConfigNames{"greedy0", "greedy1",
                                                   "sampled"};

/// Index of the first differing token, or the shorter length.
std::size_t Matched(std::span<const std::int32_t> a,
                    std::span<const std::int32_t> b) {
  std::size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i])
    ++i;
  return i;
}

}  // namespace

int main(int argc, char** argv) {
  Args args;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string_view flag = argv[i];
    if (flag == "--model")
      args.model = argv[i + 1];
    else if (flag == "--mtp-model")
      args.mtp = argv[i + 1];
    else if (flag == "--vocab-trim-set")
      args.trim = argv[i + 1];
    else
      args.model.clear();
  }
  if (argc == 1) {
    const char* model = std::getenv("QWEN38_FLASH_NEXT_MODEL");
    const char* mtp = std::getenv("QWEN38_FLASH_NEXT_MTP_MODEL");
    args.model = model != nullptr ? model : "";
    args.mtp = mtp != nullptr ? mtp : "";
  }
  if (args.model.empty() || args.mtp.empty() || argc % 2 == 0) {
    std::cerr << "Usage: decode_switch_session_test --model FIRST.gguf "
                 "--mtp-model MTP.gguf [--vocab-trim-set IDS] (or set "
                 "QWEN38_FLASH_NEXT_MODEL and QWEN38_FLASH_NEXT_MTP_MODEL)\n";
    return 77;
  }
  bool failed = false;
  std::vector<Prompt> prompts;
  // Reference results of the unset configuration, by (limit, prompt, config);
  // ordinary decoding by (prompt, config), recorded at the first limit.
  std::map<std::tuple<std::uint32_t, std::size_t, std::size_t>,
           gufo::test::MtpReplay>
      reference;
  std::map<std::pair<std::size_t, std::size_t>, std::vector<std::int32_t>>
      ordinary_reference;
  for (const auto& sw : kSwitches) {
    Apply(sw);
    for (const auto limit : kLimits) {
      std::string error;
      std::shared_ptr<qfn::Model> model;
      try {
        model = qfn::Model::Load(args.model, Options(args, limit), &error);
      } catch (const std::exception& e) {
        error = e.what();
      }
      if (!model) {
        std::cerr << "FAIL: " << sw.name << " limit " << limit
                  << ": load: " << error << '\n';
        failed = true;
        continue;
      }
      const bool is_reference =
          sw.graphs == nullptr && sw.overlap == nullptr && sw.wide16 == nullptr;
      try {
        if (prompts.empty())
          prompts = MakePrompts(*model);
        // Ordinary decoding does not depend on the draft limit. It runs
        // first, so greedy speculative decoding can be compared with it.
        if (limit == kLimits.front()) {
          for (std::size_t p = 0; p < prompts.size(); ++p) {
            for (std::size_t c = 0; c < 2; ++c) {  // the greedy configs
              const std::string label = sw.name + " ordinary " +
                                        prompts[p].name + " " +
                                        std::string(kConfigNames[c]);
              auto tokens = Ordinary(*model, prompts[p].tokens, kConfigs[c]);
              if (is_reference) {
                ordinary_reference[{p, c}] = std::move(tokens);
                std::cout << label << ": reference\n";
                continue;
              }
              const auto& want = ordinary_reference.at({p, c});
              const bool same = tokens == want;
              std::cout << label << ": " << (same ? "ok" : "MISMATCH")
                        << ", matched " << Matched(want, tokens) << "/"
                        << want.size() << '\n';
              failed = failed || !same;
            }
          }
        }
        for (std::size_t p = 0; p < prompts.size(); ++p) {
          for (std::size_t c = 0; c < kConfigs.size(); ++c) {
            const std::string label =
                sw.name + " limit " + std::to_string(limit) + " " +
                prompts[p].name + " " + std::string(kConfigNames[c]);
            auto run = Speculative(*model, prompts[p].tokens, kConfigs[c]);
            if (c < 2) {
              // Greedy speculative decoding must emit ordinary decoding's
              // tokens, in every configuration and at every limit.
              const auto& ordinary = ordinary_reference.at({p, c});
              const bool same = run.tokens == ordinary;
              std::cout << label << ": greedy vs ordinary "
                        << (same ? "ok" : "MISMATCH") << ", matched "
                        << Matched(ordinary, run.tokens) << "/"
                        << ordinary.size() << '\n';
              failed = failed || !same;
            }
            if (is_reference) {
              std::cout << label << ": reference, widest cycle "
                        << (run.widths.empty()
                                ? 0
                                : *std::ranges::max_element(run.widths))
                        << '\n';
              reference[{limit, p, c}] = std::move(run);
              continue;
            }
            const auto& want = reference.at({limit, p, c});
            const auto matched = Matched(want.tokens, run.tokens);
            const bool same = run == want;
            std::cout << label << ": " << (same ? "ok" : "MISMATCH")
                      << ", matched " << matched << "/" << want.tokens.size()
                      << (run.widths == want.widths ? "" : ", widths differ")
                      << (run.drafted == want.drafted ? "" : ", drafts differ")
                      << (run.rng == want.rng ? "" : ", sampler state differs")
                      << '\n';
            failed = failed || !same;
          }
        }
      } catch (const std::exception& e) {
        std::cerr << "FAIL: " << sw.name << " limit " << limit << ": "
                  << e.what() << '\n';
        failed = true;
        // Without a reference the switched runs have nothing to compare.
        if (is_reference)
          return 1;
      }
    }
  }
  Apply(kSwitches.front());
  if (failed)
    std::cerr << "FAIL: a switched configuration differs from the unset one "
                 "(see above)\n";
  else
    std::cout << "PASS: decode switches leave decoding unchanged\n";
  return failed ? 1 : 0;
}
