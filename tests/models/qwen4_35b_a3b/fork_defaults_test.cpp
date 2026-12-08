// The fork's shared-engine hooks leave Qwen4-35B-A3B on upstream behaviour.
// Every fork feature in the shared qwen4exp engine is gated by a ModelTraits
// hook (or an option that defaults off); this model must keep each hook at
// its family default, so its engine runs exactly as upstream's.

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/models/qwen4_35b_a3b/traits.hpp"
#include "tests/families/qwen/qwen4exp/upstream_mtp_policy.hpp"

namespace {

namespace fork = gufo::models::qwen4exp;
namespace up = gufo::models::qwen4exp::upstream_v041;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

struct Stream {
  std::uint64_t state;
  std::uint32_t Next(std::uint32_t bound) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>((state >> 33) % bound);
  }
};

// This model's MTP limit is at most seven, where the fork's length and batch
// controllers must decide exactly as v0.41.0's, with the same state bytes.
void CheckMtpPolicy(const fork::MtpCostTable& costs) {
  static_assert(sizeof(fork::MtpLengthState) == sizeof(up::MtpLengthState));
  Stream stream{0x4357};
  for (std::uint32_t limit = 1; limit <= 7; ++limit) {
    for (std::uint32_t concurrency : {1U, 2U, 4U, 8U}) {
      fork::MtpLengthController actual(costs, limit, concurrency);
      up::MtpLengthController expected(costs, limit, concurrency);
      for (unsigned cycle = 0; cycle < 300; ++cycle) {
        const auto budget = stream.Next(12);
        const auto context = stream.Next(5) * 16384 + stream.Next(4096);
        const auto occupancy = stream.Next(3) == 0 ? stream.Next(9) : 0;
        const bool subset = stream.Next(2) == 0;
        const auto length = actual.Choose(budget, context, occupancy, subset);
        Require(length == expected.Choose(budget, context, occupancy, subset),
                "the MTP length controller chose another width");
        if (length == 0) {
          actual.ObserveArToken();
          expected.ObserveArToken();
          continue;
        }
        const auto drafted = length + stream.Next(3);
        const auto accepted = stream.Next(drafted + 1);
        actual.Observe(accepted, drafted, context, occupancy, subset);
        expected.Observe(accepted, drafted, context, occupancy, subset);
        const auto a = actual.State();
        const auto e = expected.State();
        Require(std::memcmp(&a, &e, sizeof(a)) == 0,
                "the MTP length state changed");
      }
    }
  }
  for (std::size_t sessions = 2; sessions <= 8; sessions += 3) {
    std::vector<fork::MtpLengthController> a_rows;
    std::vector<up::MtpLengthController> e_rows;
    for (std::size_t i = 0; i < sessions; ++i) {
      a_rows.emplace_back(costs, 7, static_cast<std::uint32_t>(sessions));
      e_rows.emplace_back(costs, 7, static_cast<std::uint32_t>(sessions));
    }
    fork::MtpBatchController actual(costs);
    up::MtpBatchController expected(costs);
    for (unsigned cycle = 0; cycle < 200; ++cycle) {
      std::vector<fork::MtpBatchController::Row> a;
      std::vector<up::MtpBatchController::Row> e;
      for (std::size_t i = 0; i < sessions; ++i) {
        const auto budget = stream.Next(8);
        a.push_back({&a_rows[i], budget});
        e.push_back({&e_rows[i], budget});
      }
      const auto context = stream.Next(4) * 8192;
      const auto width = actual.Choose(a, context);
      Require(width == expected.Choose(e, context),
              "the MTP batch planner chose another width");
      for (std::size_t i = 0; i < sessions && width != 0; ++i) {
        const auto accepted = stream.Next(width + 1);
        a_rows[i].Observe(accepted, width, context);
        e_rows[i].Observe(accepted, width, context);
      }
      const float ms = 40.0F + 30.0F * width + stream.Next(20);
      actual.Observe(sessions, context, width, ms);
      expected.Observe(sessions, context, width, ms);
    }
  }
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
    // The GUFO_DISABLE_DECODE_* switches are ignored, and no startup line.
    Require(!traits.reads_decode_switches(),
            "Qwen4 must not read the decode switches");
    // Chains past eight rows verify through ForwardWide, as upstream.
    Require(!traits.wide16_verification(),
            "Qwen4 must not verify 9-16 rows in one Forward pass");
    // Under an opt-in trimmed head the MTP draft keeps its own tables.
    Require(!traits.head_trim_drafts_compact(),
            "Qwen4's draft must keep its tables under the trimmed head");
    // A trimmed Q8_0 head (UD-Q8_K_XL, opt-in) re-reads through the head's
    // own GEMV over chosen rows.
    Require(!traits.head_trim_fused_fallback(),
            "Qwen4's Q8_0 trim must use the head kernel over chosen rows");
    Require(fork::MtpVerifierRows(traits.max_mtp_draft_tokens()) ==
                traits.max_mtp_draft_tokens() + 1,
            "Qwen4 verifier width must stay limit + 1");
    CheckMtpPolicy(traits.mtp_costs());
    std::cout << "qwen4_35b_a3b fork defaults: upstream behaviour\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
