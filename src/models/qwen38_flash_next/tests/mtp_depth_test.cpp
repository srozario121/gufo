// The depth-14 build raises the MTP limit Flash-Next accepts from seven to
// fourteen (ModelTraits::max_mtp_draft_tokens). At a limit of seven or less
// every policy decision and state must stay exactly v0.45.0's
// (upstream_mtp_policy.hpp); at fourteen the controllers must stay within
// their limits and the measured cost widths, and the verifier width and
// rollback rows stay at their seven-draft sizes (longer chains verify
// through ForwardWide).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <iterator>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/mtp_costs.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_policy.hpp"
#include "src/families/qwen/qwen4exp_engine/rollback_rows.hpp"
#include "src/models/qwen38_flash_next/traits.hpp"
#include "tests/families/qwen/qwen4exp/upstream_mtp_policy.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace up = gufo::models::qwen4exp::upstream_v045;

namespace {

const qfn::MtpCostTable& Costs() {
  return gufo::models::qwen38_flash_next::Traits().mtp_costs();
}

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

/// A fixed pseudo-random stream, so every run replays the same workload.
struct Stream {
  std::uint64_t state;
  std::uint32_t Next(std::uint32_t bound) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint32_t>((state >> 33) % bound);
  }
};

// The fork keeps upstream's state layout (kMtpStateDepths), so the snapshot
// and continuation-cache formats are unchanged: the states compare byte for
// byte.
static_assert(sizeof(qfn::MtpLengthState) == sizeof(up::MtpLengthState) &&
              std::is_trivially_copyable_v<qfn::MtpLengthState>);

bool SameState(const qfn::MtpLengthState& actual,
               const up::MtpLengthState& expected) {
  return std::memcmp(&actual, &expected, sizeof(actual)) == 0;
}

up::MtpLengthState Upstream(const qfn::MtpLengthState& state) {
  up::MtpLengthState out;
  std::memcpy(&out, &state, sizeof(out));
  return out;
}

void CheckConstants() {
  static_assert(qfn::kMaxMtpDraftTokens == 14);
  static_assert(qfn::kDefaultMtpDraftTokens == up::kMaxMtpDraftTokens);
  static_assert(qfn::kMtpCostWidths == 8 && qfn::kMtpPricedDraftTokens == 7);
  static_assert(qfn::kMaxBatchedMtpDraftTokens == 7);
  static_assert(qfn::kMtpStateDepths == up::kMaxMtpDraftTokens);
  static_assert(
      std::tuple_size_v<decltype(qfn::MtpCycleCosts(Costs(), 0, 1))> == 8,
      "the measured cost curve grew past its measured widths");
  Require(gufo::models::qwen38_flash_next::Traits().max_mtp_draft_tokens() ==
              qfn::kMaxMtpDraftTokens,
          "Flash-Next no longer takes fourteen drafts");
  std::cout << "depth constants: limit 14, default 7, priced widths 1..8\n";
}

// The rollback rows stay seven: a chain past eight rows verifies through
// ForwardWide, whose eight-row segments are RollbackRows plus one, and the
// verifier width stays at eight rows, so EnsureRollback never asks for more
// than seven.
void CheckRollbackRows() {
  namespace rocm = qfn::rocm;
  static_assert(rocm::kMaxRollbackRows == 7);
  static_assert(std::size(rocm::RollbackRows{}.rows) == rocm::kMaxRollbackRows);
  static_assert(rocm::kMaxRollbackRows == qfn::kMaxBatchedMtpDraftTokens);
  for (std::uint32_t limit = 1; limit <= qfn::kMaxMtpDraftTokens; ++limit) {
    // Load(): max_speculative = max_logit_rows = MtpVerifierRows(limit),
    // upstream's limit + 1 at seven or less.
    const auto max_speculative = qfn::MtpVerifierRows(limit);
    Require(max_speculative == std::min(limit, 7U) + 1,
            "the verifier width changed at limit " + std::to_string(limit));
    for (std::uint32_t depth = 0; depth < max_speculative; ++depth)
      Require(rocm::RollbackDepthAllowed(depth, max_speculative, 0),
              "rollback depth " + std::to_string(depth) + " refused at limit " +
                  std::to_string(limit));
    Require(!rocm::RollbackDepthAllowed(max_speculative, max_speculative, 0),
            "rollback depth past the pass width accepted");
    Require(!rocm::RollbackDepthAllowed(max_speculative - 1, max_speculative,
                                        1),
            "rollback grown under a pending speculative batch");
  }
  // Past the rows themselves, even a wider executor must refuse.
  Require(!rocm::RollbackDepthAllowed(rocm::kMaxRollbackRows + 1,
                                      rocm::kMaxRollbackRows + 3, 0),
          "rollback depth past RollbackRows accepted");
  std::cout << "rollback rows: " << rocm::kMaxRollbackRows
            << " slots at every limit; verifier width 8 rows past 7 drafts\n";
}

// Item 283: a wide chain (ForwardWide: a session's wide copy, or an MTP
// chain past seven drafts) asks EnsureRollback for its first segment's seven
// rows, which RollbackDepthAllowed grants only at the eight-row verifier.
// v0.41.0 verified copies wide at every limit, so below a limit of seven a
// copy grown to eight rows answered "invalid rollback allocation depth".
// WideCopyAllowed keeps copies at the verifier width there; every limit of
// seven or more keeps its wide copies, and every decision with them.
void CheckWideCopyRollback() {
  namespace rocm = qfn::rocm;
  constexpr std::uint32_t kWideRows = 64;  // rocm::Executor::kWideRows
  for (std::uint32_t limit = 1; limit <= qfn::kMaxMtpDraftTokens; ++limit) {
    const auto max_speculative = qfn::MtpVerifierRows(limit);
    // Every chain within the verifier width keeps v0.41.0's depth and fits.
    for (std::uint32_t n = 1; n <= max_speculative; ++n) {
      const auto depth = rocm::SpeculativeRollbackDepth(n);
      Require(depth == std::min(n, 8U) - 1,
              "a narrow pass's rollback depth moved at " + std::to_string(n) +
                  " rows");
      Require(rocm::RollbackDepthAllowed(depth, max_speculative, 0),
              "a narrow pass of " + std::to_string(n) +
                  " rows refused at limit " + std::to_string(limit));
    }
    // The wide chains v0.41.0 allowed at this limit: every one refused here
    // is a server exception without WideCopyAllowed.
    bool refused = false;
    for (std::uint32_t n = max_speculative + 1; n <= kWideRows; ++n)
      refused =
          refused || !rocm::RollbackDepthAllowed(
                         rocm::SpeculativeRollbackDepth(n), max_speculative, 0);
    Require(refused == (limit < 7),
            "v0.41.0's wide copies should fail exactly below a limit of "
            "seven, not at limit " +
                std::to_string(limit));
    // The fix: wide chains only where every one of them fits.
    Require(rocm::WideCopyAllowed(max_speculative) == (limit >= 7),
            "wide verification allowed at the wrong limit " +
                std::to_string(limit));
    Require(
        !rocm::WideCopyAllowed(max_speculative) || !refused,
        "a wide chain allowed but refused at limit " + std::to_string(limit));
  }
  Require(rocm::SpeculativeRollbackDepth(0) == 0,
          "an empty pass asks for rollback rows");
  std::cout << "wide copies: refused below limit 7 (v0.41.0 failed there), "
               "every wide chain fits at 7..14\n";
}

// PrepareDecode's chain rows (MtpChainRows): the verifier width at a limit of
// seven or less and in every batched cycle; past seven, a session decoding
// alone reaches limit + 1 rows within the budget and the wide width.
void CheckChainRows() {
  for (std::size_t budget = 0; budget <= 70; ++budget) {
    for (std::uint32_t wide : {8U, 16U, 24U, 64U}) {
      const auto cap = std::min<std::size_t>(budget, 8);
      for (std::uint32_t limit = 1; limit <= qfn::kMaxMtpDraftTokens;
           ++limit) {
        for (const bool alone : {false, true}) {
          const auto rows = qfn::MtpChainRows(cap, budget, limit, wide, alone);
          if (!alone || limit <= 7) {
            Require(rows == cap, "a limit of seven or a batched cycle moved "
                                 "past the verifier width");
            continue;
          }
          const auto expected = std::max(
              cap, std::min<std::size_t>({budget, std::size_t{limit} + 1,
                                          std::size_t{wide}}));
          Require(rows == expected && rows <= limit + 1 &&
                      rows <= std::max<std::size_t>(cap, wide) &&
                      rows <= std::max<std::size_t>(budget, cap),
                  "chain rows outside the limit, budget or wide width");
        }
      }
    }
  }
  Require(qfn::MtpChainRows(8, 4096, 14, 64, true) == 15 &&
              qfn::MtpChainRows(8, 4096, 14, 8, true) == 8 &&
              qfn::MtpChainRows(8, 4096, 7, 64, true) == 8 &&
              qfn::MtpChainRows(8, 4096, 14, 64, false) == 8,
          "the served shapes changed");
  std::cout << "chain rows: 15 at limit 14 alone, 8 at 7 and when batched\n";
}

// Every decision and state at limits 1..7 equals v0.45.0's controller,
// across occupancies, contexts and both head curves.
void CheckLengthControllerAtSeven() {
  Stream stream{0x94};
  std::size_t decisions = 0;
  for (std::uint32_t limit = 1; limit <= 7; ++limit) {
    for (std::uint32_t concurrency : {1U, 2U, 4U, 6U, 8U}) {
      qfn::MtpLengthController actual(Costs(), limit, concurrency);
      up::MtpLengthController expected(Costs(), limit, concurrency);
      for (unsigned cycle = 0; cycle < 400; ++cycle) {
        const auto budget = stream.Next(12);
        const auto context = stream.Next(5) * 16384 + stream.Next(4096);
        const auto occupancy = stream.Next(3) == 0 ? stream.Next(9) : 0;
        const bool subset = stream.Next(2) == 0;
        const auto length = actual.Choose(budget, context, occupancy, subset);
        Require(length == expected.Choose(budget, context, occupancy, subset),
                "a limit of seven or less chose another width");
        ++decisions;
        for (std::uint32_t drafts = 0; drafts <= 9; ++drafts)
          Require(
              actual.ExpectedTokens(drafts) == expected.ExpectedTokens(drafts),
              "expected tokens changed at a limit of seven or less");
        if (length == 0) {
          actual.ObserveArToken();
          expected.ObserveArToken();
          continue;
        }
        // Drafted counts past the limit are clamped by both controllers.
        const auto drafted = length + stream.Next(3);
        const auto accepted = stream.Next(drafted + 1);
        const auto backoff = stream.Next(4);
        actual.Observe(accepted, drafted, context, occupancy, subset,
                       static_cast<qfn::MtpBackoff>(backoff));
        expected.Observe(accepted, drafted, context, occupancy, subset,
                         static_cast<up::MtpBackoff>(backoff));
        Require(SameState(actual.State(), expected.State()),
                "a limit of seven or less changed the controller state");
        if (cycle % 97 == 96) {
          qfn::MtpLengthController restored(Costs(), limit, concurrency);
          up::MtpLengthController reference(Costs(), limit, concurrency);
          Require(restored.Restore(actual.State()) &&
                      reference.Restore(Upstream(actual.State())),
                  "a limit-seven state no longer restores");
          actual = restored;
        }
      }
    }
  }
  std::cout << "length controller at limits 1..7 matches v0.45.0's over "
            << decisions << " decisions\n";
}

void CheckBatchControllerAtSeven() {
  Stream stream{0x941};
  std::size_t decisions = 0;
  for (std::size_t sessions = 2; sessions <= 8; ++sessions) {
    std::vector<qfn::MtpLengthController> actual_rows;
    std::vector<up::MtpLengthController> expected_rows;
    for (std::size_t i = 0; i < sessions; ++i) {
      actual_rows.emplace_back(Costs(), 7,
                               static_cast<std::uint32_t>(sessions));
      expected_rows.emplace_back(Costs(), 7,
                                 static_cast<std::uint32_t>(sessions));
    }
    qfn::MtpBatchController actual(Costs());
    up::MtpBatchController expected(Costs());
    for (unsigned cycle = 0; cycle < 300; ++cycle) {
      std::vector<qfn::MtpBatchController::Row> a;
      std::vector<up::MtpBatchController::Row> e;
      // DecodeBatchImpl's budgets at a limit of seven are at most seven.
      for (std::size_t i = 0; i < sessions; ++i) {
        const auto budget = stream.Next(8);
        a.push_back({&actual_rows[i], budget});
        e.push_back({&expected_rows[i], budget});
      }
      const auto context = stream.Next(4) * 8192 + stream.Next(2048);
      const auto width = actual.Choose(a, context);
      Require(width == expected.Choose(e, context),
              "the batch planner chose another width at a limit of seven");
      ++decisions;
      for (std::size_t i = 0; i < sessions; ++i) {
        const auto accepted = width == 0 ? 0 : stream.Next(width + 1);
        if (width != 0) {
          actual_rows[i].Observe(accepted, width, context);
          expected_rows[i].Observe(accepted, width, context);
        }
      }
      if (stream.Next(13) == 0) {
        actual.SkipCycle();
        expected.SkipCycle();
      }
      const float ms = 40.0F + 30.0F * width + stream.Next(20);
      actual.Observe(sessions, context, width, ms);
      expected.Observe(sessions, context, width, ms);
    }
  }
  std::cout << "batch planner at a limit of seven matches v0.45.0's over "
            << decisions << " decisions\n";
}

void CheckLengthControllerAtFourteen() {
  // A perfect head reaches the full limit through the probe depth (twice the
  // last fully accepted chain): 3, 6, 12, 14. The priced choice then stays at
  // seven, the longest measured width, between probes. A nonzero choice only
  // selects drafting over AR; the engine drafts to its limit (PrepareDecode).
  qfn::MtpLengthController controller(Costs(), 14);
  std::vector<std::uint32_t> lengths;
  for (unsigned cycle = 0; cycle < 16; ++cycle) {
    const auto length = controller.Choose(14);
    Require(length >= 1 && length <= 14, "limit 14 chose outside 1..14");
    lengths.push_back(length);
    controller.Observe(length, length);
  }
  Require(std::ranges::equal(std::span(lengths).first(5),
                             std::array<std::uint32_t, 5>{3, 6, 12, 14, 7}),
          "a perfect head did not probe its way to fourteen drafts");
  Require(
      *std::ranges::max_element(lengths) == 14 && controller.Choose(14) == 7,
      "the priced width of a perfect head is not the measured maximum");
  Require(controller.Choose(5) == 5 && controller.Choose(0) == 0,
          "limit 14 ignored the output budget");

  // A failure at depth fourteen is recorded and survives a restore. Its
  // acceptance counts are not kept (kMtpStateDepths): no decision reads them.
  controller.Observe(13, 14);
  auto state = controller.State();
  Require((state.failed_depths & (1U << 13)) != 0 &&
              state.explored_depth == 14,
          "a rejection at depth fourteen was not observed");
  qfn::MtpLengthController restored(Costs(), 14);
  Require(restored.Restore(state), "a depth-14 state does not restore");
  for (std::uint32_t budget = 0; budget <= 16; ++budget)
    Require(restored.Choose(budget) == controller.Choose(budget),
            "a restored depth-14 state chose another width");
  auto invalid = state;
  invalid.failed_depths = 1U << 14;
  Require(!restored.Restore(invalid), "a failure past depth 14 restored");
  invalid = state;
  invalid.probe_depth = 15;
  Require(!restored.Restore(invalid), "a probe past depth 14 restored");
  invalid = state;
  invalid.successes[qfn::kMtpStateDepths - 1] = -1.0F;
  Require(!restored.Restore(invalid), "an invalid prior restored");
  // A limit-seven session rejects a depth-14 history rather than clamp it.
  qfn::MtpLengthController seven_limit(Costs(), 7);
  Require(!seven_limit.Restore(state),
          "a limit-seven session accepted a depth-14 history");

  // The AR backoff prices only measured widths: drafting at most seven, a
  // limit of fourteen backs off exactly when a limit of seven does.
  Stream stream{0x1414};
  for (std::uint32_t concurrency : {1U, 8U}) {
    qfn::MtpLengthController deep(Costs(), 14, concurrency);
    qfn::MtpLengthController shallow(Costs(), 7, concurrency);
    for (unsigned cycle = 0; cycle < 500; ++cycle) {
      const auto context = stream.Next(4) * 8192;
      const bool deep_ar = deep.Choose(14, context) == 0;
      Require(deep_ar == (shallow.Choose(7, context) == 0),
              "limit 14 changed the AR backoff decision");
      if (deep_ar) {
        deep.ObserveArToken();
        shallow.ObserveArToken();
        continue;
      }
      // Rejections only, at or before depth seven: the chains agree.
      const auto drafted = 7U;
      const auto accepted = stream.Next(7);
      deep.Observe(accepted, drafted, context);
      shallow.Observe(accepted, drafted, context);
    }
  }

  // Wide budgets at every occupancy and context stay within the curve.
  for (std::uint32_t concurrency = 1; concurrency <= 8; ++concurrency) {
    qfn::MtpLengthController wide(Costs(), 14, concurrency);
    for (unsigned cycle = 0; cycle < 64; ++cycle) {
      const auto context = cycle * 4096;
      const bool subset = cycle % 2 == 0;
      const auto length = wide.Choose(14, context, 0, subset);
      Require(length <= 14, "limit 14 exceeded its limit");
      if (length == 0) {
        wide.ObserveArToken();
        continue;
      }
      wide.Observe(cycle % (length + 1), length, context, 0, subset);
    }
  }
  std::cout << "length controller at limit 14 reaches 14 drafts, restores, "
               "and backs off as at 7\n";
}

void CheckBatchControllerAtFourteen() {
  // A batch member with a deeper session limit still verifies at most seven
  // drafts in the eight-row decode batch.
  qfn::MtpLengthController a(Costs(), 14), b(Costs(), 14);
  for (unsigned i = 0; i < 12; ++i) {
    a.Observe(14, 14);
    b.Observe(14, 14);
  }
  std::array<qfn::MtpBatchController::Row, 2> rows{{{&a, 14}, {&b, 14}}};
  qfn::MtpBatchController policy(Costs()), reference(Costs());
  for (unsigned cycle = 0; cycle < 200; ++cycle) {
    const auto width = policy.Choose(rows, 0);
    Require(width <= qfn::kMaxBatchedMtpDraftTokens,
            "a batched chain exceeded seven drafts");
    Require(width == reference.Choose(rows, 0),
            "an ignored observation changed the batch planner");
    policy.Observe(2, 0, width, 60.0F + 20.0F * width);
    reference.Observe(2, 0, width, 60.0F + 20.0F * width);
    // A lone cycle's longer chain is not a batched width: it is ignored.
    policy.Observe(2, 0, 8 + cycle % 7, 500.0F);
  }
  std::cout << "batch planner keeps batched chains at seven drafts\n";
}

}  // namespace

int main() {
  try {
    CheckConstants();
    CheckRollbackRows();
    CheckWideCopyRollback();
    CheckChainRows();
    CheckLengthControllerAtSeven();
    CheckBatchControllerAtSeven();
    CheckLengthControllerAtFourteen();
    CheckBatchControllerAtFourteen();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
