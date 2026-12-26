// Item 283: below a draft limit of seven the verifier is limit + 1 rows wide,
// and a wide prompt-lookup copy (ForwardWide) would ask for the seven
// rollback rows of an eight-row segment, which that verifier does not grant
// ("invalid rollback allocation depth"). WideCopyAllowed keeps copies at the
// verifier width there. For each limit in 1, 2, 3, 4 and 6 this test decodes
// copy-heavy prompts greedily (plain, and with penalties) and requires:
//   - no error;
//   - from limit 3, at least one accepted prompt-lookup proposal. Below it
//     no copy fits: the copy-first cycle needs three rows past the anchor,
//     and after an MTP draft the chain is already at the verifier width;
//   - no step wider than the verifier (limit + 1 tokens);
//   - the tokens of ordinary (autoregressive) decoding and of limit 7.
// Every failed requirement of a case is printed. At limit 7 each case must
// match ordinary decoding, and at least one of them must take a step wider
// than eight tokens, so the prompts do exercise the wide copies the fix keeps
// there (one more case).
//
// Usage: wide_copy_cap_test --model FIRST.gguf --mtp-model MTP.gguf
//          [--tokens N]   (default 512, the ai-bench sweep's output budget)
// Exit 77 (skip) without the model files.

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/models/qwen38_flash_next/tests/flash_next_options.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace sampling = gufo::sampling;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

constexpr std::array<std::uint32_t, 5> kLimits{1, 2, 3, 4, 6};
/// The lowest limit a copy fits at (AppendLookup's copy-first minimum of 3).
constexpr std::uint32_t kFirstCopyLimit = 3;
constexpr std::uint32_t kReferenceLimit = 7;
constexpr std::size_t kContext = 8192;

struct Args {
  std::string model, mtp;
  std::size_t tokens{512};
};

qfn::ModelOptions Options(const Args& args, std::uint32_t limit) {
  return qwen38_flash_next_test::FlashNext(
      qfn::ModelOptions{.max_context = kContext,
                        .mtp_model_path = args.mtp,
                        .max_draft_tokens = limit,
                        .decode_concurrency = 1});
}

struct Decoded {
  std::vector<std::int32_t> tokens;
  std::size_t widest{0};
  std::uint64_t lookup_accepted{0};
};

Decoded Decode(qfn::Model& model, gufo::core::SessionMode mode,
               std::span<const std::int32_t> prompt,
               const sampling::SamplingConfig& config, std::size_t count) {
  std::string error;
  auto session = model.CreateSession(mode, kContext, &error);
  Require(session && session->Sync(prompt, &error), error);
  sampling::SamplerState sampler(
      config, std::vector<sampling::TokenId>(prompt.begin(), prompt.end()));
  const bool speculative = mode == gufo::core::SessionMode::kSpeculative;
  const auto before = session->Statistics();
  Decoded out;
  while (out.tokens.size() < count) {
    qfn::Session::DecodeResult step;
    if (!session->DecodeStep(speculative ? count - out.tokens.size() : 1,
                             sampler, &step, &error, false))
      throw std::runtime_error(error);
    Require(!step.tokens.empty(), "decoding made no progress");
    out.widest = std::max(out.widest, step.tokens.size());
    out.tokens.insert(out.tokens.end(), step.tokens.begin(), step.tokens.end());
  }
  out.tokens.resize(count);
  out.lookup_accepted =
      session->Statistics().lookup_accepted - before.lookup_accepted;
  return out;
}

struct Prompt {
  std::string name;
  std::vector<std::int32_t> tokens;
};

std::vector<Prompt> MakePrompts(const qfn::Model& model) {
  std::vector<Prompt> prompts(2);
  // depth_session_test's prompt: prompt lookup copies long chains.
  prompts[0].name = "repeated";
  const auto pattern = model.Tokenize(
      "def area(width, height):\n    return width * height\n\n"
      "The quick brown fox jumps over the lazy dog. ");
  Require(!pattern.empty(), "empty prompt pattern");
  for (std::size_t i = 0; i < 1024; ++i)
    prompts[0].tokens.push_back(pattern[i % pattern.size()]);
  // A copy request like ai-bench's copy prompts: a passage, then "repeat it".
  prompts[1].name = "passage";
  std::string passage;
  for (int i = 1; i <= 12; ++i)
    passage += "Step " + std::to_string(i) +
               ": read the configuration file, check every key against the "
               "schema, record the line of each error, and continue with the "
               "next section without stopping.\n";
  prompts[1].tokens =
      model.Tokenize("Here is a checklist.\n\n" + passage +
                     "\nRepeat the checklist above exactly, line by line.\n\n" +
                     passage.substr(0, 40));
  Require(!prompts[1].tokens.empty(), "empty passage prompt");
  return prompts;
}

const std::array<sampling::SamplingConfig, 2> kGreedy{{
    {.seed = 1},
    // GreedyMtpPredictions verifies wide chains in pieces of seven rows.
    {.seed = 1,
     .repeat_penalty = 1.1F,
     .repeat_last_n = 64,
     .frequency_penalty = 0.2F,
     .presence_penalty = 0.1F},
}};
constexpr std::array<std::string_view, 2> kConfigNames{"greedy",
                                                       "greedy+penalties"};

std::size_t FirstDivergence(std::span<const std::int32_t> a,
                            std::span<const std::int32_t> b) {
  const auto n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i)
    if (a[i] != b[i])
      return i;
  return a.size() == b.size() ? a.size() : n;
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
    else if (flag == "--tokens")
      args.tokens = std::stoul(argv[i + 1]);
    else
      args.model.clear();
  }
  if (args.model.empty() || args.mtp.empty() || argc % 2 == 0 ||
      args.tokens == 0) {
    std::cerr << "Usage: wide_copy_cap_test --model FIRST.gguf --mtp-model "
                 "MTP.gguf [--tokens N]\n";
    return 77;
  }
  int failures = 0;
  try {
    // Reference: limit 7 (wide copies kept) and ordinary decoding, which does
    // not depend on the limit.
    std::string error;
    std::vector<Prompt> prompts;
    std::vector<std::vector<Decoded>> ordinary, reference;
    {
      auto model =
          qfn::Model::Load(args.model, Options(args, kReferenceLimit), &error);
      Require(model != nullptr, "limit 7 load: " + error);
      prompts = MakePrompts(*model);
      for (const auto& p : prompts) {
        ordinary.emplace_back();
        reference.emplace_back();
        for (const auto& config : kGreedy) {
          ordinary.back().push_back(
              Decode(*model, gufo::core::SessionMode::kAutoregressive, p.tokens,
                     config, args.tokens));
          reference.back().push_back(
              Decode(*model, gufo::core::SessionMode::kSpeculative, p.tokens,
                     config, args.tokens));
        }
      }
    }
    std::size_t widest7 = 0;
    for (std::size_t p = 0; p < prompts.size(); ++p)
      for (std::size_t c = 0; c < kGreedy.size(); ++c) {
        const auto& r = reference[p][c];
        const auto d = FirstDivergence(r.tokens, ordinary[p][c].tokens);
        const bool exact = d == r.tokens.size();
        widest7 = std::max(widest7, r.widest);
        std::cout << "limit 7 " << prompts[p].name << ' ' << kConfigNames[c]
                  << ": " << (exact ? "PASS" : "FAIL") << " widest step "
                  << r.widest << ", lookup accepted " << r.lookup_accepted
                  << ", matches ordinary to " << d << '/' << r.tokens.size()
                  << '\n';
        failures += exact ? 0 : 1;
      }
    // Without a wide copy at limit 7 the lower limits test nothing the fix
    // changed.
    std::cout << "limit 7 wide copies: " << (widest7 > 8 ? "PASS" : "FAIL")
              << " widest step " << widest7 << " (needs more than 8)\n";
    failures += widest7 > 8 ? 0 : 1;
    for (const auto limit : kLimits) {
      auto model = qfn::Model::Load(args.model, Options(args, limit), &error);
      if (!model) {
        std::cout << "limit " << limit << ": FAIL load: " << error << '\n';
        ++failures;
        continue;
      }
      for (std::size_t p = 0; p < prompts.size(); ++p)
        for (std::size_t c = 0; c < kGreedy.size(); ++c) {
          std::string why;
          const auto fail = [&why](const std::string& reason) {
            why += (why.empty() ? "" : "; ") + reason;
          };
          Decoded got;
          bool decoded = true;
          try {
            got = Decode(*model, gufo::core::SessionMode::kSpeculative,
                         prompts[p].tokens, kGreedy[c], args.tokens);
          } catch (const std::exception& e) {
            decoded = false;
            fail(std::string("error: ") + e.what());
          }
          if (decoded) {
            const auto d_ord =
                FirstDivergence(got.tokens, ordinary[p][c].tokens);
            const auto d_ref =
                FirstDivergence(got.tokens, reference[p][c].tokens);
            if (limit >= kFirstCopyLimit && got.lookup_accepted == 0)
              fail("no accepted prompt-lookup proposal");
            if (got.widest > limit + 1)
              fail("a step of " + std::to_string(got.widest) +
                   " tokens past the verifier width");
            if (d_ord != got.tokens.size())
              fail("differs from ordinary decoding at " +
                   std::to_string(d_ord));
            if (d_ref != got.tokens.size())
              fail("differs from limit 7 at " + std::to_string(d_ref));
          }
          std::cout << "limit " << limit << ' ' << prompts[p].name << ' '
                    << kConfigNames[c] << ": "
                    << (why.empty() ? "PASS" : "FAIL") << " widest step "
                    << got.widest << ", lookup accepted " << got.lookup_accepted
                    << (why.empty() ? "" : " -- " + why) << '\n';
          failures += why.empty() ? 0 : 1;
        }
    }
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << (failures == 0 ? "PASS" : "FAIL") << ": " << failures
            << " failing case(s) of "
            << (kLimits.size() + 1) * 2 * kGreedy.size() + 1 << '\n';
  return failures == 0 ? 0 : 1;
}
