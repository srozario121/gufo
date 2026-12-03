// CPU policy replay, with measured aggregate payload sizes and no numerical
// claims. Input is produced by retention_trace.py from the pinned RFC archive.
//
// --server-pool models the served Flash-Next cache instead of a bare ledger:
// payloads take whole 64 KiB pages of a backing pool sized as
// ContinuationLayout::BackingPlan sizes it (nine tenths of the budget, less
// page metadata), the rows split into its chunked components (tokens, the
// attention rows, pooled keys every 1,024 tokens), and each turn's admitted
// grid points are protected from that turn's later captures, as
// ComponentTextCache's edit boundaries are.
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>

#include "src/runtime/cache/retention.hpp"
#include "tests/runtime/cache/fake_adapter.hpp"
using namespace gufo::cache;
using namespace gufo::cache::testing;
namespace {
struct Empty final : MutationGuard {
  void BeforeOverwrite(ComponentId, Rows, Rows) override {}
  void BeforeRelease(ComponentId, Rows, Rows) noexcept override {}
};
struct Log final : RetentionEventSink {
  std::ofstream file;
  std::size_t request{}, admitted{}, refused{}, removed{}, peak{},
      payload_peak{};
  explicit Log(const char* path) : file(path) {
    if (!file)
      throw std::runtime_error("cannot open event log");
    file << "request,sequence,action,reason,id,boundary,purpose,rank,last_used,"
            "freed,records,ledger_bytes,retained_payload_bytes\n";
  }
  void Emit(const RetentionEvent& e) noexcept override {
    admitted += e.action == RetentionAction::kAdmitted;
    refused += e.action == RetentionAction::kRefused;
    removed += e.action == RetentionAction::kRemoved &&
               e.reason != RetentionReason::kShutdown;
    peak = std::max(peak, e.ledger_bytes);
    payload_peak = std::max(payload_peak, e.retained_payload_bytes);
    file << request << ',' << e.sequence << ',' << static_cast<int>(e.action)
         << ',' << static_cast<int>(e.reason) << ',' << e.checkpoint.value
         << ',' << e.boundary << ',' << static_cast<int>(e.purpose) << ','
         << e.rank << ',' << e.last_used << ',' << e.unique_bytes_freed << ','
         << e.retained_records << ',' << e.ledger_bytes << ','
         << e.retained_payload_bytes << '\n';
  }
};
}  // namespace
int main(int argc, char** argv) {
  // Optional prefill and restore costs (two numbers), then optional
  // --server-pool.
  const bool server =
      argc >= 3 && std::strcmp(argv[argc - 1], "--server-pool") == 0;
  const int numbers = argc - (server ? 1 : 0);
  if (numbers != 2 && numbers != 4)
    return 2;
  std::size_t fixed{}, row{}, budget{}, requests{};
  if (!(std::cin >> fixed >> row >> budget >> requests))
    return 2;
  // Flash-Next rows: 4-byte tokens, 64 bytes a token of pooled keys in
  // 1,024-token chunks, the rest attention rows; all in 256-row chunks.
  constexpr std::size_t kTokenBytes = 4, kPooledBytes = 64;
  if (server && row <= kTokenBytes + kPooledBytes)
    return 2;
  const std::vector<ComponentDescriptor> descriptors =
      server
          ? std::vector<ComponentDescriptor>{{{1},
                                              1,
                                              ComponentKind::kAppendRows,
                                              kTokenBytes,
                                              256,
                                              0},
                                             {{3},
                                              1,
                                              ComponentKind::kAppendRows,
                                              row - kTokenBytes - kPooledBytes,
                                              256,
                                              0},
                                             {{4},
                                              1,
                                              ComponentKind::kAppendRows,
                                              kPooledBytes,
                                              1024,
                                              0},
                                             {{2},
                                              1,
                                              ComponentKind::kPrivateState,
                                              0,
                                              0,
                                              fixed}}
          : std::vector<ComponentDescriptor>{
                {{1}, 1, ComponentKind::kAppendRows, row, 2048, 0},
                {{2}, 1, ComponentKind::kPrivateState, 0, 0, fixed}};
  // ContinuationLayout::BackingPlan: 64 KiB pages and 1 KiB of metadata a
  // page in nine tenths of the budget less 4 MiB.
  constexpr std::size_t kPage = 65536;
  const auto planned =
      budget > (4ULL << 20) ? (budget - (4ULL << 20)) / 10 * 9 : 0;
  const std::size_t pool_bytes =
      planned > 4096 ? (planned - 4096) / (kPage + 1024) * kPage : 0;
  auto pool_used = std::make_shared<std::size_t>(0);
  const CostEstimate cost{numbers == 4 ? std::stod(argv[2]) : 0.000573457239,
                          numbers == 4 ? std::stod(argv[3]) : 0.000058015348,
                          96e9, 3.3e9};
  std::ofstream requests_file(std::string(argv[1]) + ".requests.csv");
  if (!requests_file)
    throw std::runtime_error("cannot open request replay log");
  requests_file << "request,prompt_tokens,cached_tokens,prefill_tokens,"
                   "estimated_prefill_seconds\n";
  std::size_t total_prefill{};
  double total_seconds{};
  ResourceLedger ledger({budget, budget, 0, 0});
  Log log(argv[1]);
  std::size_t final_payload{}, final_records{}, lifetimes{}, required_splits{},
      optional_splits{};
  {
    FakeAdapter adapter;
    Empty guard;
    auto slot = adapter.CreateSlot(guard);
    PrefixIndex index(ledger);
    index.Register({1}, descriptors);
    auto policy = std::make_unique<RetentionPolicy>(ledger, index, &log);
    std::uint64_t lifetime = ~std::uint64_t{0};
    for (log.request = 0; log.request < requests; ++log.request) {
      std::uint64_t next{};
      std::size_t count{}, stable{};
      if (!(std::cin >> next >> count >> stable))
        return 2;
      std::vector<Token> tokens(count);
      for (auto& t : tokens)
        if (!(std::cin >> t))
          return 2;
      if (next != lifetime) {
        if (lifetimes++) {
          policy.reset();
          policy = std::make_unique<RetentionPolicy>(ledger, index, &log);
        }
        lifetime = next;
      }
      auto lookup = index.Lookup({{1}, tokens, InputIdentity(count), stable});
      Rows reused = 0;
      CheckpointId source;
      auto history =
          lookup.selected
              ? ExecutionHistory::Restored(ledger, *lookup.selected->checkpoint)
              : ExecutionHistory::Cold(ledger, descriptors, {1});
      if (lookup.selected) {
        reused = lookup.selected->boundary;
        source = lookup.selected->checkpoint->Id();
        policy->Touch(source);
      }
      const auto estimated = cost.PrefillSeconds(reused, count);
      total_prefill += count - reused;
      total_seconds += estimated;
      requests_file << log.request << ',' << count << ',' << reused << ','
                    << count - reused << ',' << estimated << '\n';
      // This turn's admitted grid points (ComponentTextCache's edit
      // boundaries), protected from its later captures.
      std::vector<CheckpointId> edits;
      std::vector<Rows> retained;
      for (const auto& c : lookup.candidates)
        retained.push_back(c.boundary);
      const auto common =
          index.CommonPrefixTokens({{1}, tokens, InputIdentity(count)});
      // The server keeps as many grid points as its budget allows.
      const auto candidates =
          PlanCaptures(adapter, *slot,
                       {count, reused, stable, common, true, true, retained,
                        GridLimit(budget, fixed)});
      // Candidate handles are selection readers, not retention owners. The
      // selected source remains protected by its ID throughout this request;
      // release lookup pins before admission so victims can reclaim storage.
      lookup = {};
      for (const auto& candidate : candidates) {
        if (candidate.splits_pass) {
          if (candidate.required)
            ++required_splits;
          else
            ++optional_splits;
        }
        const auto prefix =
            std::span<const Token>(tokens).first(candidate.boundary);
        const auto purpose = candidate.purpose == CheckpointPurpose::kLearned
                                 ? RetentionPurpose::kBranchPoint
                             : candidate.purpose == CheckpointPurpose::kGrid
                                 ? RetentionPurpose::kHistory
                             : candidate.boundary == count && stable < count
                                 ? RetentionPurpose::kRetry
                                 : RetentionPurpose::kContinuation;
        std::vector<ComponentPosition> positions;
        for (const auto& d : descriptors)
          positions.push_back({d.id, prefix.size()});
        RetentionRequest request{
            prefix, {1}, {}, purpose, std::min<Rows>(stable, prefix.size()),
            source};
        request.new_payload_bytes = history.NewPayloadBytes(positions);
        request.reused = reused != 0;
        request.reused_tokens = reused;
        request.turn = log.request + 1;
        if (server)
          request.protected_checkpoints = edits;
        std::shared_ptr<const Checkpoint> admitted;
        const bool kept = policy->Admit(request, [&] {
          admitted = history.Capture(
              {prefix, InputIdentity(prefix.size()), positions,
               candidate.purpose, 3},
              [&](const PayloadRequest& r) {
                if (!server) {
                  auto pool =
                      ledger.Reserve(ResourceCategory::kBackingFree, r.bytes)
                          .Convert();
                  auto charge = pool.ReserveBacking(r.category).Convert();
                  return Payload::Committed(std::move(charge),
                                            std::make_shared<int>(0));
                }
                // Whole pages from the pool; exhaustion lets retention
                // reclaim and the capture retry, as CanFit/TryAcquire do.
                const auto bytes = (r.bytes + kPage - 1) / kPage * kPage;
                if (*pool_used + bytes > pool_bytes)
                  throw ResourceExhausted();
                auto pool =
                    ledger.Reserve(ResourceCategory::kBackingFree, bytes)
                        .Convert();
                auto charge = pool.ReserveBacking(r.category).Convert();
                *pool_used += bytes;
                return Payload::Committed(
                    std::move(charge),
                    std::shared_ptr<int>(new int(0),
                                         [pool_used, bytes](int* p) {
                                           *pool_used -= bytes;
                                           delete p;
                                         }));
              });
          return admitted;
        });
        if (server && kept && purpose == RetentionPurpose::kHistory)
          edits.push_back(admitted->Id());
      }
    }
    final_payload = policy->RetainedPayloadBytes();
    final_records = policy->Size();
  }
  assert(ledger.Snapshot().total_bytes == 0);
  log.file.flush();
  if (!log.file)
    return 1;
  requests_file.flush();
  if (!requests_file)
    return 1;
  std::cout << "{\"prefill_tokens\":" << total_prefill
            << ",\"estimated_prefill_seconds\":" << total_seconds
            << ",\"requests\":" << requests << ",\"admitted\":" << log.admitted
            << ",\"refused\":" << log.refused << ",\"evicted\":" << log.removed
            << ",\"peak_ledger_bytes\":" << log.peak
            << ",\"peak_retained_payload_bytes\":" << log.payload_peak
            << ",\"required_splits\":" << required_splits
            << ",\"optional_splits\":" << optional_splits
            << ",\"final_records\":" << final_records
            << ",\"final_payload_bytes\":" << final_payload
            << ",\"pool_bytes\":" << (server ? pool_bytes : 0) << "}\n";
}
