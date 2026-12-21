#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/draft_vocab/draft_vocab.hpp"

namespace qdv = gufo::speculative;

void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

namespace {

// IDs below 100 stand for the prefix and the special tokens.
bool Common(std::int32_t id) {
  return id >= 0 && id < 100;
}

}  // namespace

// Text inside the prefix needs no table rows and keeps the small head.
void CheckCommonText() {
  qdv::DraftVocab vocab(8);
  std::vector<std::int32_t> tokens(qdv::kDraftVocabWindow + 10, 1);
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(added.empty() && vocab.rare().empty(), "common tokens were tabled");
  Require(vocab.Fits(2, Common), "common text left the small head");
  Require(qdv::DraftVocab(8).Fits(2, Common), "empty history");
}

// A new rare token is tabled in first-use order. One miss in the window
// keeps the small head; a second one leaves it until the earlier of the two
// has left the window.
void CheckMissWindow() {
  qdv::DraftVocab vocab(8);
  std::vector<std::int32_t> tokens{1, 500, 1};
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(vocab.Fits(1, Common) && vocab.Fits(500, Common),
          "a lone miss left the small head");
  tokens.insert(tokens.end(), {700, 500});
  vocab.CatchUp(tokens, Common, &added);
  Require(added == std::vector<std::int32_t>{500, 700}, "tabled order");
  Require(!vocab.Fits(1, Common), "small head right after a second miss");
  // The earlier miss (500, index 1) stays in the window until W more tokens.
  tokens.resize(1 + qdv::kDraftVocabWindow, 500);
  added.clear();
  vocab.CatchUp(tokens, Common, &added);
  Require(added.empty(), "a known token was tabled again");
  Require(!vocab.Fits(1, Common), "miss left the window too early");
  tokens.push_back(1);
  vocab.CatchUp(tokens, Common, &added);
  Require(vocab.Fits(1, Common) && vocab.Fits(700, Common),
          "known text did not return to the small head");
  Require(!vocab.Fits(900, Common), "an untabled anchor drafted small");
}

// A full table turns every further rare token into a miss.
void CheckCapacity() {
  qdv::DraftVocab vocab(2);
  std::vector<std::int32_t> tokens{500, 600, 700};
  tokens.resize(3 + qdv::kDraftVocabWindow, 1);
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, &added);
  Require(added == std::vector<std::int32_t>{500, 600}, "table overfilled");
  Require(vocab.Fits(600, Common) && !vocab.Fits(700, Common),
          "untabled token proposed");
  tokens.insert(tokens.end(), {700, 700});
  vocab.CatchUp(tokens, Common, &added);
  Require(!vocab.Fits(1, Common), "overflow token is not a miss");
}

// Reset forgets the table and the history.
void CheckReset() {
  qdv::DraftVocab vocab(8);
  std::vector<std::int32_t> tokens{500};
  vocab.CatchUp(tokens, Common, nullptr);
  vocab.Reset();
  Require(vocab.scanned() == 0 && vocab.rare().empty() && vocab.Fits(1, Common),
          "reset kept state");
  Require(!vocab.Fits(500, Common), "reset kept a tabled token");
}

// Two extension groups: A (IDs 1000-1999, triggered by 1000-1499 and by the
// prefix token 7) and B (IDs 3000-3999, triggered by 3000-3099). A group
// counts as common only from its first committed trigger on: its tokens are
// misses before that, the other group's stay misses, and tokens outside both
// stay rare. Reset drops both.
void CheckExtension() {
  struct Extension {
    [[nodiscard]] std::uint32_t Group(std::int32_t id) const noexcept {
      return id >= 1000 && id < 2000 ? 1U : id >= 3000 && id < 4000 ? 2U : 0U;
    }
    [[nodiscard]] std::uint32_t Widens(std::int32_t id) const noexcept {
      return (id >= 1000 && id < 1500) || id == 7 ? 1U
             : id >= 3000 && id < 3100            ? 2U
                                                  : 0U;
    }
  } extension;
  qdv::DraftVocab vocab(8);
  std::vector<std::int32_t> tokens{1, 1600, 1};
  std::vector<std::int32_t> added;
  vocab.CatchUp(tokens, Common, extension, &added);
  Require(vocab.extended() == 0 && added == std::vector<std::int32_t>{1600},
          "a non-trigger extension token extended the table");
  tokens.resize(2 + qdv::kDraftVocabWindow, 1);
  tokens.push_back(7);
  added.clear();
  vocab.CatchUp(tokens, Common, extension, &added);
  Require(vocab.extended() == 1U && added.empty(),
          "a common trigger did not extend the table");
  tokens.insert(tokens.end(), {1700, 1800, 1});
  vocab.CatchUp(tokens, Common, extension, &added);
  Require(added.empty() && vocab.Fits(1800, Common, extension),
          "extension tokens are misses after the trigger");
  Require(!vocab.Fits(1900, Common) && vocab.Fits(1900, Common, extension),
          "the extension leaked into extension-free calls");
  tokens.push_back(3500);
  vocab.CatchUp(tokens, Common, extension, &added);
  Require(added == std::vector<std::int32_t>{3500},
          "an untriggered group counted as common");
  tokens.resize(tokens.size() + qdv::kDraftVocabWindow, 1);
  tokens.push_back(3050);
  added.clear();
  vocab.CatchUp(tokens, Common, extension, &added);
  Require(vocab.extended() == 3U && added.empty() &&
              vocab.Fits(3600, Common, extension) &&
              vocab.Fits(1800, Common, extension),
          "a second group did not join the first");
  tokens.push_back(500);
  vocab.CatchUp(tokens, Common, extension, &added);
  Require(added == std::vector<std::int32_t>{500}, "rare token not tabled");
  vocab.Reset();
  Require(vocab.extended() == 0 && !vocab.Fits(1800, Common, extension),
          "reset kept the extension");
}

// Sampled requests may use the small head at any session count and
// occupancy, in or out of a batch, so a seeded request drafts the same way
// whatever overlaps it. Greedy requests, with or without penalties and
// constraints, need one session, to decode alone or a jointly planned batch.
void CheckEligibility() {
  for (const std::uint32_t sessions : {1U, 2U, 8U}) {
    for (const std::uint32_t occupancy : {1U, 2U, 8U}) {
      for (const bool planned : {false, true}) {
        Require(qdv::DraftSubsetAllowed(true, sessions, occupancy, planned),
                "a sampled request lost the small head");
        Require(qdv::DraftSubsetAllowed(false, sessions, occupancy, planned) ==
                    (sessions == 1 || occupancy == 1 || planned),
                "greedy eligibility changed");
      }
    }
  }
}

// The draft-set tests use small SYNTHETIC lists. They are test data only; the
// real sets are files given on the command line, never compiled in.

// One decimal ID per line; blanks, comments, CRLF and padding are tolerated,
// first place wins for a repeat, and anything else is refused with its line.
void CheckTokenIdList() {
  std::string error;
  auto ids =
      qdv::ParseTokenIdList("5\n# note\n\n  7 \r\n5\n0\n99", 100, &error);
  Require(ids && *ids == std::vector<std::int32_t>{5, 7, 0, 99},
          "token list order or duplicates");
  Require(qdv::ParseTokenIdList("", 100, &error)->empty(), "empty list");
  for (const char* bad :
       {"5\nx\n", "5\n100\n", "-1\n", "1 2\n", "5\n+3\n", "1234567890\n"}) {
    error.clear();
    Require(!qdv::ParseTokenIdList(bad, 100, &error) && !error.empty(),
            "a bad line was accepted");
  }
  error.clear();
  Require(!qdv::ParseTokenIdList("1\n2\nzz", 100, &error) &&
              error.find("line 3") != std::string::npos,
          "the error names the line");
}

// With no set the plan is exactly the specials: today's draft head.
void CheckPlanWithoutSet() {
  const auto plan = qdv::PlanDraftVocab(1000, 1200, {1190, 1191});
  Require(plan.rows == std::vector<std::int32_t>{1190, 1191} &&
              plan.set_ids == 0 && plan.set_rows == 0,
          "plan without a set changed the table");
  Require(plan.member[1190] && !plan.member[1189] && !plan.member[5],
          "membership without a set");
}

// Set IDs below the prefix cost nothing; IDs above it become static rows in
// the set's order after the specials; specials and repeats are not doubled.
void CheckPlanWithSet() {
  const std::vector<std::int32_t> set{10, 1100, 1190, 1050, 999, 1100, 1199};
  const auto plan = qdv::PlanDraftVocab(1000, 1200, {1190, 1191}, set);
  Require(plan.rows == std::vector<std::int32_t>{1190, 1191, 1100, 1050, 1199},
          "static rows or their order");
  Require(plan.set_ids == set.size() && plan.set_prefix == 2 &&
              plan.set_rows == 3 && plan.set_dropped == 0,
          "plan counts");
  Require(plan.member[1100] && plan.member[1050] && !plan.member[1060],
          "membership with a set");
}

// A set larger than the table leaves the request its reserve, in set order.
void CheckPlanCapacity() {
  std::vector<std::int32_t> set;
  for (std::int32_t id = 2000; id < 4000; ++id)
    set.push_back(id);
  const auto plan = qdv::PlanDraftVocab(1000, 5000, {4990, 4991, 4992}, set);
  const std::size_t room =
      qdv::kDraftVocabExtraRows - qdv::kDraftVocabRequestReserve - 3;
  Require(plan.rows.size() == 3 + room && plan.set_rows == room &&
              plan.set_dropped == set.size() - room,
          "static rows exceed the table less the reserve");
  Require(plan.rows[3] == 2000 && plan.rows.back() == 2000 + room - 1 &&
              !plan.member[2000 + room],
          "the set's first IDs are the ones kept");
  Require(qdv::kDraftVocabExtraRows - plan.rows.size() >=
              qdv::kDraftVocabRequestReserve,
          "no room left for the request");
  // A request's table share starts where the static rows end.
  qdv::DraftVocab vocab(qdv::kDraftVocabExtraRows - plan.rows.size());
  std::vector<std::int32_t> tokens(300);
  for (std::size_t i = 0; i < tokens.size(); ++i)
    tokens[i] = 3000 + static_cast<std::int32_t>(i);
  std::vector<std::int32_t> added;
  vocab.CatchUp(
      tokens,
      [&](std::int32_t id) {
        return id < 1000 || (id < 5000 && plan.member[id]);
      },
      &added);
  Require(added.size() == qdv::kDraftVocabRequestReserve,
          "the request's share is the reserve");
}

int main() {
  try {
    CheckCommonText();
    CheckMissWindow();
    CheckCapacity();
    CheckReset();
    CheckExtension();
    CheckEligibility();
    CheckTokenIdList();
    CheckPlanWithoutSet();
    CheckPlanWithSet();
    CheckPlanCapacity();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
