#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"

#include <iostream>

#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/platform/os/module.hpp"

namespace gufo::models::qwen4exp::rocm {

std::shared_ptr<SnapshotAllocator> Executor::GetSnapshotAllocator() const {
  std::call_once(snapshot_allocator_once_, [&] {
    // Admission reserved the lazy scratch; snapshots must not consume it.
    snapshot_allocator_ = std::make_shared<SnapshotAllocator>(
        DeferredScratchBytes() + kSnapshotDeviceSlackBytes);
  });
  return snapshot_allocator_;
}

void SnapshotState::Preserve(std::uint32_t position, std::uint32_t mtp_position,
                             std::uint32_t blocks, std::uint32_t mtp_blocks,
                             bool detach) const {
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& region : regions_) {
    auto rows = region.draft ? mtp_position : position;
    if (region.pooled)
      rows = region.draft ? mtp_blocks : blocks;
    const auto keep = std::uint64_t{rows} * region.row_bytes;
    if (keep < region.pending_bytes) {
      if (!transfer)
        transfer = registry_->allocator->Transfer();
      transfer->Copy(region.host + keep,
                     static_cast<const std::uint8_t*>(region.device) + keep,
                     region.pending_bytes - keep);
      region.pending_bytes = keep;
    }
    if (detach)
      region.live_bytes = std::min(region.live_bytes, keep);
  }
}

void SnapshotState::Materialize() const {
  std::lock_guard lock(registry_->mutex);
  if (registry_->failure)
    std::rethrow_exception(registry_->failure);
  MaterializeLocked();
}

void SnapshotState::MaterializeLocked() const {
  const auto transfer = registry_->allocator->Transfer();
  for (const auto& region : regions_) {
    PopulateSnapshotPrefix(region.host, region.bytes);
    for (const auto& saved : region.saved)
      transfer->Enqueue(region.host + saved.offset, saved.chunk->device,
                        saved.bytes);
  }
  transfer->Finish();
  Preserve(0, 0, 0, 0, false);
  if (mutable_storage_) {
    PopulateSnapshotPrefix(payload_ + mutable_offset_, mutable_bytes_);
    transfer->Copy(payload_ + mutable_offset_, mutable_device_, mutable_bytes_);
    mutable_storage_.reset();
  }
  if (extra_storage_) {
    for (const auto& extra : extras_)
      transfer->Enqueue(payload_ + extra.offset, extra.device, extra.bytes);
    transfer->Finish();
    extras_.clear();
    extra_storage_.reset();
  }
  for (auto& region : regions_)
    region.saved.clear();
}

std::uint64_t SnapshotState::DeviceBytes() const {
  std::lock_guard lock(registry_->mutex);
  std::uint64_t bytes = (mutable_storage_ ? mutable_bytes_ : 0) +
                        (extra_storage_ ? extra_bytes_ : 0);
  std::vector<const SnapshotBlock*> blocks;
  for (const auto& region : regions_)
    for (const auto& saved : region.saved) {
      const auto* block = saved.chunk->block.get();
      if (std::find(blocks.begin(), blocks.end(), block) == blocks.end()) {
        blocks.push_back(block);
        bytes += block->capacity;
      }
    }
  return bytes;
}

void SnapshotRegistry::Preserve(std::uint32_t position,
                                std::uint32_t mtp_position,
                                std::uint32_t blocks,
                                std::uint32_t mtp_blocks) {
  struct Group {
    void* device;
    std::uint64_t keep;
    std::uint64_t end;
    std::vector<std::pair<SnapshotState::Region*, std::size_t>> regions;
  };
  std::vector<std::shared_ptr<SnapshotState>> snapshots;
  std::vector<Group> groups;
  std::vector<std::shared_ptr<SnapshotBlock>> available;
  // Only overwritten rows need backing storage. Appending borrows K/V in
  // place and does not allocate another context's worth of device pages.
  for (auto it = reserve.begin(); it != reserve.end();) {
    if (auto block = it->lock()) {
      if (block->chunks == 0)
        block->used = 0;
      if (block->used < block->capacity &&
          block->capacity - block->used <= kSnapshotReuseBytes)
        available.push_back(std::move(block));
      ++it;
    } else {
      it = reserve.erase(it);
    }
  }
  for (auto it = pending.begin(); it != pending.end();) {
    if (auto snapshot = it->lock()) {
      for (auto& region : snapshot->regions_) {
        auto rows = region.draft ? mtp_position : position;
        if (region.pooled)
          rows = region.draft ? mtp_blocks : blocks;
        const auto keep = std::uint64_t{rows} * region.row_bytes;
        if (keep < region.pending_bytes) {
          auto group = std::find_if(
              groups.begin(), groups.end(),
              [&](const auto& entry) { return entry.device == region.device; });
          if (group == groups.end()) {
            groups.push_back({region.device,
                              keep,
                              region.pending_bytes,
                              {{&region, snapshots.size()}}});
          } else {
            group->end = std::max(group->end, region.pending_bytes);
            group->regions.emplace_back(&region, snapshots.size());
          }
        }
      }
      snapshots.push_back(std::move(snapshot));
      ++it;
    } else {
      it = pending.erase(it);
    }
  }
  struct Copy {
    void* device;
    std::uint64_t begin;
    std::uint64_t end;
    std::vector<SnapshotState::Region*> regions;
    std::vector<std::size_t> owners;
  };
  std::vector<Copy> copies;
  for (const auto& group : groups) {
    std::vector<std::uint64_t> ends{group.keep};
    for (const auto& [region, owner] : group.regions) {
      (void)owner;
      ends.push_back(region->pending_bytes);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    for (std::size_t index = 1; index < ends.size(); ++index) {
      Copy copy{group.device, ends[index - 1], ends[index], {}, {}};
      for (const auto& [region, owner] : group.regions)
        if (region->pending_bytes >= copy.end) {
          copy.regions.push_back(region);
          copy.owners.push_back(owner);
        }
      copies.push_back(std::move(copy));
    }
  }
  // Pack rows with the same consumers together across layers. Each consumer
  // set gets one allocation, so protecting a deep prefix avoids dozens of
  // small allocations. A short checkpoint retains only its own rows and at
  // most bounded slack from a reused block belonging to other consumers.
  std::stable_sort(copies.begin(), copies.end(),
                   [](const auto& left, const auto& right) {
                     return left.owners < right.owners;
                   });
  std::uint64_t capacity = 0;
  for (const auto& block : available)
    capacity += block->capacity - block->used;
  // Allocate before enqueuing any copy or changing a checkpoint. Allocation
  // failure then leaves the source and every retained checkpoint intact.
  std::vector<std::uint64_t> commits;
  std::uint64_t needed = 0;
  for (std::size_t first = 0; first < copies.size();) {
    auto last = first;
    std::uint64_t bytes = 0;
    while (last < copies.size() &&
           copies[last].owners == copies[first].owners) {
      bytes += copies[last].end - copies[last].begin;
      ++last;
    }
    const auto reused = std::min(capacity, bytes);
    capacity -= reused;
    bytes -= reused;
    if (bytes != 0) {
      commits.push_back(bytes);
      needed += bytes;
    }
    first = last;
  }
  bool device = needed == 0 || allocator->Fits(needed);
  if (device) {
    try {
      for (const auto bytes : commits) {
        auto block = std::make_shared<SnapshotBlock>(allocator, bytes);
        reserve.push_back(block);
        available.push_back(std::move(block));
      }
    } catch (const SnapshotDeviceExhausted&) {
      device = false;
    }
  }
  if (!device) {
    // No device room for the overwritten rows: move each affected checkpoint
    // into its host payload, which the snapshot budget already charges. This
    // also releases the device copies it held from earlier rewinds.
    std::vector<bool> affected(snapshots.size());
    for (const auto& copy : copies)
      for (const auto owner : copy.owners)
        affected[owner] = true;
    for (std::size_t index = 0; index < snapshots.size(); ++index)
      if (affected[index])
        snapshots[index]->MaterializeLocked();
    copies.clear();
    available.clear();
  }
  std::size_t block_index = 0;
  std::unique_ptr<gufo::hip::SnapshotTransfer> transfer;
  for (auto& copy : copies) {
    for (auto begin = copy.begin; begin < copy.end;) {
      if (block_index < available.size() &&
          available[block_index]->used == available[block_index]->capacity)
        ++block_index;
      if (block_index >= available.size())
        throw std::logic_error(
            "snapshot protection exceeded allocated storage");
      auto& used = available[block_index]->used;
      const auto bytes =
          std::min(available[block_index]->capacity - used, copy.end - begin);
      auto chunk = std::make_shared<SnapshotChunk>();
      chunk->block = available[block_index];
      ++chunk->block->chunks;
      chunk->device =
          static_cast<std::uint8_t*>(chunk->block->storage.get()) + used;
      if (!transfer)
        transfer = allocator->Transfer();
      transfer->Enqueue(chunk->device,
                        static_cast<const std::uint8_t*>(copy.device) + begin,
                        bytes, hipMemcpyDeviceToDevice);
      for (auto* region : copy.regions)
        region->saved.push_back({begin, bytes, chunk});
      used += bytes;
      begin += bytes;
    }
  }
  if (transfer)
    transfer->Finish();
  for (const auto& snapshot : snapshots) {
    for (auto& region : snapshot->regions_) {
      auto rows = region.draft ? mtp_position : position;
      if (region.pooled)
        rows = region.draft ? mtp_blocks : blocks;
      const auto keep = std::uint64_t{rows} * region.row_bytes;
      region.pending_bytes = std::min(region.pending_bytes, keep);
      region.live_bytes = std::min(region.live_bytes, keep);
    }
  }
}

void Session::PreserveSnapshots(std::uint32_t position,
                                std::uint32_t mtp_position) const {
  if (!snapshots_ || (position >= snapshot_position_ &&
                      mtp_position >= snapshot_mtp_position_))
    return;
  std::lock_guard lock(snapshots_->mutex);
  if (snapshots_->failure)
    std::rethrow_exception(snapshots_->failure);
  const auto ratio = owner_->config().compress_ratio;
  snapshots_->Preserve(position, mtp_position,
                       ratio ? std::min(blocks_, position / ratio) : 0,
                       ratio ? std::min(mtp_.blocks, mtp_position / ratio) : 0);
  snapshot_position_ = std::min(snapshot_position_, position);
  snapshot_mtp_position_ = std::min(snapshot_mtp_position_, mtp_position);
}

Session::~Session() {
  try {
    PreserveSnapshots(0, 0);
  } catch (...) {
    // The backing device may be lost. Leave retained checkpoints readable as
    // failures instead of allowing a later reader to touch freed allocations.
    std::lock_guard lock(snapshots_->mutex);
    snapshots_->failure = std::current_exception();
  }
  TrimRollback(0);
  (void)hipFree(rollback_table_);
  (void)hipFree(ring_allocation_);
  for (auto& [key, exec] : graphs_) {
    (void)hipGraphExecDestroy(exec);
  }
  lora_.reset();
  retired_lora_.reset();
  state_.reset();
}

void Session::RestoreVisionLayout(const qwen::vision::RopeLayout& layout,
                                  hipStream_t stream) {
  layout.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.RestoreLayout(layout, stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::PrepareVision(hipStream_t stream) {
  vision_input_.PrepareRope(stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt,
    std::shared_ptr<qwen::vision::Encoder> encoder, hipStream_t stream) {
  if (prompt)
    prompt->rope.Validate(max_context_);
  const auto* previous = vision_input_.rope();
  vision_input_.Configure(std::move(prompt), std::move(encoder), stream);
  for (auto& attention : attention_)
    attention.rope = vision_input_.rope();
  if (previous != vision_input_.rope()) {
    for (const auto& [key, graph] : graphs_)
      (void)hipGraphExecDestroy(graph);
    graphs_.clear();
    warmed_.clear();
  }
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  cancelled_ = false;
  is_cancelled_ = std::move(check);
  vision_input_.SetCancellationCheck(is_cancelled_);
}

bool Session::CheckCancellation(std::string* error) const {
  try {
    cancelled_ = cancelled_ || (is_cancelled_ && is_cancelled_());
  } catch (...) {
    cancelled_ = true;
  }
  if (cancelled_) {
    AssignError(error, "generation cancelled");
    return false;
  }
  return true;
}

std::size_t Session::AllocatedBytes() const noexcept {
  return allocated_bytes_ + rollback_bytes_ + vision_input_.Bytes();
}

PrefillCheckpoint::~PrefillCheckpoint() {
  if (!state)
    return;
  source->snapshot_position_ =
      std::max(source->snapshot_position_, state->snapshot_position_);
  source->snapshot_mtp_position_ =
      std::max(source->snapshot_mtp_position_, state->snapshot_mtp_position_);
  // The view owns no cache allocations. Its borrowed rows belong to source.
  state->snapshots_.reset();
}

std::size_t Executor::CheckpointSlotBytes(const Session& session) const {
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  std::size_t floats =
      has_mtp() ? std::size_t{options_.max_speculative} * c.HcDim() : 0;
  for (const auto& linear : session.linear_)
    if (linear.state)
      floats += std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels() +
                std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  if (c.ple_layer >= 0)
    floats += std::size_t{c.PleConvHistory()} * c.HcDim();
  if (dflash2())  // the drafter's window (PrefillCheckpoint::dflash_window)
    floats += std::size_t{kDflashPrefillRows} * c.hidden_size / 2;
  return floats * sizeof(float);
}

bool Executor::ReservePrefillCheckpoint(const Session& session) const {
  if (checkpoint_storage_[0])
    return true;
  try {
    // Forward scratch is shared by the executor. The checkpoint is frozen
    // into private snapshot storage before another session can reuse it.
    // DeferredScratchBytes reserved it, so it may take its own reservation.
    checkpoint_storage_[0] =
        GetSnapshotAllocator()->AllocateReserved(CheckpointSlotBytes(session));
  } catch (const SnapshotDeviceExhausted&) {
    return false;
  }
  return true;
}

void Executor::ReleasePassCheckpointStorage() const noexcept {
  for (std::uint32_t slot = 1; slot < kMaxPassCheckpoints; ++slot)
    checkpoint_storage_[slot].reset();
}

std::unique_ptr<PrefillCheckpoint> Executor::MakePrefillCheckpoint(
    Session& source, std::span<const std::int32_t> tokens, std::uint32_t prefix,
    std::string* error_msg, std::uint32_t slot, std::uint32_t previous) const {
  if (!MaterializeGdn(source, error_msg))
    return nullptr;
  // Any prefix of a text pass: the recurrences store their state when they
  // reach its last row, convolution and PLE histories copy the rows before
  // it, attention splits its query groups there (as a pass ending there
  // would), and the K/V rows and raw indexer keys before it stay in place
  // because the ring holds top_k + max_batch rows.
  if (source.owner_ != this || prefix == 0 || prefix > tokens.size() ||
      slot >= kMaxPassCheckpoints || previous >= prefix ||
      !source.VisionLayout().images.empty()) {
    AssignError(error_msg, "prefill checkpoint must be in a text pass");
    return nullptr;
  }
  const auto& c = config();
  auto checkpoint = std::make_unique<PrefillCheckpoint>();
  checkpoint->source = &source;
  checkpoint->tokens = prefix;
  checkpoint->hidden_rows =
      source.mtp_enabled_
          ? std::min(prefix - previous, options_.max_speculative)
          : 0;
  checkpoint->logits.resize(c.vocab_size);
  checkpoint->state.reset(new Session);
  auto& view = *checkpoint->state;
  view.owner_ = this;
  view.max_context_ = source.max_context_;
  view.index_capacity_ = source.index_capacity_;
  view.position_ = source.position_ + prefix;
  view.mtp_enabled_ = source.mtp_enabled_;
  view.attention_ = source.attention_;
  view.linear_.resize(source.linear_.size());
  view.blocks_ =
      c.compress_ratio > 0 ? view.position_ / c.compress_ratio : source.blocks_;
  view.mtp_ = source.mtp_;
  if (source.mtp_enabled_) {
    view.mtp_.position = view.position_ - 1;
    view.mtp_.blocks = c.compress_ratio > 0
                           ? view.mtp_.position / c.compress_ratio
                           : source.mtp_.blocks;
    if (prefix > 1)
      view.mtp_.residual_valid = false;
  }
  view.ngram_ = source.ngram_;
  std::vector<std::uint32_t> rows(std::size_t{prefix} * c.ple_heads);
  if (c.ple_layer >= 0)
    HashNgramRows(c, view.ngram_, tokens.first(prefix), rows);
  if (!source.snapshots_)
    source.snapshots_ =
        std::make_shared<SnapshotRegistry>(GetSnapshotAllocator());
  if (!source.snapshot_lineage_)
    source.snapshot_lineage_ = std::make_shared<SnapshotLineage>();
  view.snapshots_ = source.snapshots_;
  view.snapshot_lineage_ = source.snapshot_lineage_;
  const MixerHeads& heads = trunk_heads();
  const auto conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const auto recurrent =
      std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  if (slot == 0 && !checkpoint_storage_[0]) {
    AssignError(error_msg, "prefill checkpoint arena is not reserved");
    return nullptr;
  }
  if (!checkpoint_storage_[slot]) {
    // Slots above 0 are not reserved: without device headroom the pass ends
    // at the previous checkpoint instead.
    try {
      checkpoint_storage_[slot] =
          GetSnapshotAllocator()->Allocate(CheckpointSlotBytes(source));
    } catch (const std::exception& error) {
      AssignError(error_msg, error.what());
      return nullptr;
    }
  }
  auto* storage = static_cast<float*>(checkpoint_storage_[slot].get());
  for (std::size_t il = 0; il < source.linear_.size(); ++il) {
    if (!source.linear_[il].state)
      continue;
    view.linear_[il].conv_state = storage;
    storage += conv;
    view.linear_[il].state = storage;
    storage += recurrent;
  }
  if (c.ple_layer >= 0) {
    view.ple_history_ = storage;
    storage += std::size_t{c.PleConvHistory()} * c.HcDim();
  }
  if (source.mtp_enabled_) {
    view.mtp_.target_hidden = storage;
    storage += std::size_t{options_.max_speculative} * c.HcDim();
  }
  if (dflash2())
    checkpoint->dflash_window = storage;
  return checkpoint;
}

void Session::TrimRollback(std::uint32_t depth) noexcept {
  // Every caller discards or overwrites the recurrent state.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (depth >= rollback_depth_)
    return;
  // Keep graphs whose rows still exist. Deeper verifier graphs capture
  // discarded pointers; ordinary decode and MTP graphs do not.
  for (auto it = graphs_.begin(); it != graphs_.end();) {
    if ((it->first & (std::uint64_t{1} << 32)) != 0 &&
        (it->first & (std::uint64_t{1} << 40)) == 0 &&
        (it->first & 0xFFFFU) > depth + 1) {
      (void)hipGraphExecDestroy(it->second);
      it = graphs_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto row = depth; row < rollback_depth_; ++row) {
    (void)hipFree(rollback_allocations_[row]);
    for (auto& layer : linear_) {
      layer.conv_snapshots.rows[row] = nullptr;
      layer.state_snapshots.rows[row] = nullptr;
    }
    ple_snapshots_.rows[row] = nullptr;
  }
  rollback_allocations_.resize(depth);
  rollback_depth_ = depth;
  rollback_bytes_ = owner_->RollbackBytes(depth);
  ngram_snapshots_.resize(depth);
}

void Session::Reset(bool reuse_scratch) {
  // Reset leaves append-only rows intact. Preserve them at the first write
  // that would overwrite them, allowing cancellation to resume by rewind.
  // Scratch is overwritten by the next verification. Retaining its stable
  // addresses also retains the graphs; freeing it at every cache reassignment
  // makes later MTP or DFlash2 requests allocate and record those shapes
  // again (two verifier graphs and their rollback rows per request). Its full
  // bound is already included in speculative SessionBytes and AllocatedBytes.
  gdn_pending_ = 0;
  chain_rows_ = 0;
  gdn_conv_pending_ = 0;
  chain_spec_ = false;
  if (!reuse_scratch)
    TrimRollback(0);
  snapshot_lineage_.reset();
  position_ = 0;
  spec_tokens_ = 0;
  ngram_.Reset();
  mtp_.position = 0;
  mtp_.residual_valid = false;
  mtp_.blocks = 0;
  const Config& c = owner_->config();
  const auto zero = [&](void* pointer, std::size_t bytes) {
    const auto result = hipMemsetAsync(pointer, 0, bytes, owner_->stream());
    // Adapter invalidation may report success only after every zero fill was
    // submitted and completed. Keep legacy cleanup's error policy unchanged.
    if (result != hipSuccess && continuation_hooks_)
      throw std::runtime_error(hipGetErrorString(result));
  };
  const MixerHeads& heads = owner_->trunk_heads();
  for (auto& l : linear_) {
    if (l.state != nullptr) {
      zero(l.conv_state, static_cast<std::size_t>(c.ssm_conv_kernel - 1) *
                             heads.SsmConvChannels() * sizeof(float));
      zero(l.state, static_cast<std::size_t>(heads.ssm_v) * heads.ssm_dim *
                        heads.ssm_dim * sizeof(float));
    }
  }
  blocks_ = 0;
  if (ple_history_ != nullptr) {
    zero(ple_history_, static_cast<std::size_t>(c.PleConvHistory()) *
                           c.HcDim() * sizeof(float));
  }
}

Executor::~Executor() {
  // Readers write pinned staging memory; drain them before freeing it,
  // including when a forward failed before reaching PLE.
  if (ple_pending_ || prefetch_.pending) {
    (void)ngram_->WaitRead();
  }
  (void)hipFree(batch_logits_);
  (void)hipFree(attn_batch_table_);
  (void)hipFree(attn_batch_partials_);
  (void)hipFree(attn_batch_lists_);
  (void)hipFree(attn_batch_counts_);
  (void)hipFree(hook_park_);
  (void)hipFree(wide_controls_);
  for (float* p : wide_allocations_)
    (void)hipFree(p);
  (void)hipFree(verification_penalties_);
  (void)hipFree(dflash_small_);
  (void)hipFree(dflash_wide_);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
  host_allocations_.Reset();
  if (blas_ != nullptr) {
    (void)hipblasDestroy(blas_);
  }
  if (counts_ready_ != nullptr) {
    (void)hipEventDestroy(counts_ready_);
  }
  for (hipEvent_t event :
       {side_start_, side_done_, prefetch_fork_, prefetch_done_, step_fork_}) {
    if (event != nullptr)
      (void)hipEventDestroy(event);
  }
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (prefetch_stream_ != nullptr)
    (void)hipStreamDestroy(prefetch_stream_);
  if (step_stream_ != nullptr)
    (void)hipStreamDestroy(step_stream_);
  if (beside_stream_ != nullptr)
    (void)hipStreamDestroy(beside_stream_);
  if (stream_ != nullptr) {
    qwen4exp_mmq_release_stream(stream_);
    (void)hipStreamDestroy(stream_);
  }
}

std::unique_ptr<Executor> Executor::Create(const DeviceModel& model,
                                           NgramTable* ngram, Options options,
                                           std::string* error_msg) {
  if (options.ops == nullptr) {
    AssignError(error_msg, "executor needs an operator table");
    return nullptr;
  }
  if (model.tp_world_size() > 1 &&
      (!options.all_reduce || !options.start_reduce || !options.finish_reduce ||
       !options.reduce_status)) {
    AssignError(error_msg, "a split model needs a TP all-reduce");
    return nullptr;
  }
  if (model.tp_world_size() > 1 && options.dflash2_layers[0] != 0) {
    AssignError(error_msg, "TP=2 runs without a DFlash2 drafter");
    return nullptr;
  }
  std::unique_ptr<Executor> e(new Executor());
  e->model_ = &model;
  e->ngram_ = ngram;
  e->options_ = options;
  if (options.decode_switches &&
      !DecodeSwitchesFromEnvironment(&e->decode_switches_, error_msg))
    return nullptr;
  e->options_.max_batch = std::max<std::uint32_t>(1, options.max_batch);
  e->narrow_batch_ =
      options.narrow_batch == 0
          ? e->options_.max_batch
          : std::min(options.narrow_batch, e->options_.max_batch);
  if (model.tp_world_size() > 1) {
    e->options_.max_batch =
        std::min(e->options_.max_batch, 2 * e->narrow_batch_);
  } else if (e->narrow_batch_ < e->options_.max_batch) {
    // Wide passes run on their own scratch, mapped only while they run
    // (#952), at the narrowest of several widths that fits. Without demand
    // mapping, every pass is narrow.
    std::size_t rows = 0;
    for (std::uint32_t width =
             (e->narrow_batch_ / kWideSetStep + 1) * kWideSetStep;
         width < e->options_.max_batch; width += kWideSetStep)
      e->wide_set_rows_.push_back(width);
    e->wide_set_rows_.push_back(e->options_.max_batch);
    for (const auto width : e->wide_set_rows_)
      rows += width;
    e->scratch_arena_ =
        gufo::mem::ScratchArena::Reserve(rows * kArenaRowBytesBound, error_msg);
    if (!e->scratch_arena_) {
      e->options_.max_batch = e->narrow_batch_;
      e->wide_set_rows_.clear();
    }
  }
  e->options_.max_logit_rows = std::clamp<std::uint32_t>(
      options.max_logit_rows, 1, e->options_.max_batch);
  // Each proper prefix of a speculative pass takes one RollbackRows slot.
  e->options_.max_speculative = std::clamp<std::uint32_t>(
      options.max_speculative, 1,
      std::min(e->options_.max_logit_rows, kMaxRollbackRows + 1));
  e->options_.max_verify = std::clamp<std::uint32_t>(
      options.max_verify == 0 ? e->options_.max_speculative
                              : options.max_verify,
      e->options_.max_speculative,
      std::min(e->options_.max_logit_rows, kMaxRollbackRows + 1));
  // One Forward verifies up to kWide16Rows rows only past a full eight-row
  // verifier, where longer chains would otherwise verify wide, and only for
  // a model that asks for it (Options::wide16_verification). TP=2 sums and
  // output hooks follow each mixer's whole output (Attention,
  // LinearAttention), which WideVerifyMixer projects itself: they keep
  // ForwardWide.
  e->verify_rows_ =
      options.wide16_verification && !e->decode_switches_.disable_wide16 &&
              model.has_mtp() && model.tp_world_size() <= 1 &&
              (options.stage_hooks & ext::qwen::qwen4exp::kReduceOutputs) ==
                  0 &&
              e->options_.max_speculative == kMaxRollbackRows + 1 &&
              e->narrow_batch_ >= kWide16Rows
          ? kWide16Rows
          : e->options_.max_speculative;
  if (qwen4exp_mmq_init(0) != 0) {
    AssignError(error_msg, "quantized GEMM tier initialization failed");
    return nullptr;
  }
  if (!Check(PrepareW8A8GemmWave64(), "wide Q8 GEMM preparation", error_msg))
    return nullptr;
  // The first greedy verification otherwise resolves the shared argmax
  // module on the decode path. Preparation launches no trial kernels.
  if (e->speculative() && !Check(gufo::hip::PrepareBatchedGPUArgmax(),
                                 "MTP argmax preparation", error_msg))
    return nullptr;
  if (e->dflash2()) {
    const std::size_t row = e->DflashFeatureValues() * sizeof(_Float16);
    if (!Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_small_),
                         kWideRows * row),
               "DFlash2 features", error_msg) ||
        !Check(hipMalloc(reinterpret_cast<void**>(&e->dflash_wide_),
                         (kMaxPassCheckpoints + 1) * kDflashPrefillRows * row),
               "DFlash2 features", error_msg))
      return nullptr;
  }
  // Non-blocking when the model asks for it (Options::non_blocking_streams),
  // like every other serving stream: on a blocking stream each launch,
  // memset and copy checks the legacy null stream and, while that stream's
  // last command is unretired, enqueues a marker waiting on it (about 11 ms
  // per eager wide-verify cycle on Flash-Next). Null-stream work that these
  // streams read is then fenced explicitly (Alloc's zero fills: below and in
  // CreateSession; RestoreSnapshot's upload runs on stream_).
  const unsigned compute_flags =
      options.non_blocking_streams ? hipStreamNonBlocking : hipStreamDefault;
  if (!Check(hipStreamCreateWithFlags(&e->stream_, compute_flags),
             "hipStreamCreate", error_msg)) {
    return nullptr;
  }
  if (!Check(hipEventCreateWithFlags(&e->counts_ready_, hipEventDisableTiming),
             "expert counts event", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->side_stream_, compute_flags),
             "side stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_start_, hipEventDisableTiming),
             "side stream fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->side_done_, hipEventDisableTiming),
             "side stream join event", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->prefetch_stream_, compute_flags),
             "prefetch stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_fork_, hipEventDisableTiming),
             "prefetch fork event", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->prefetch_done_, hipEventDisableTiming),
             "prefetch join event", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->step_stream_, compute_flags),
             "step prefetch stream", error_msg) ||
      !Check(hipEventCreateWithFlags(&e->step_fork_, hipEventDisableTiming),
             "step prefetch event", error_msg) ||
      !Check(hipStreamCreateWithFlags(&e->beside_stream_, hipStreamNonBlocking),
             "parked session stream", error_msg)) {
    return nullptr;
  }
  if (hipblasCreate(&e->blas_) != HIPBLAS_STATUS_SUCCESS ||
      hipblasSetStream(e->blas_, e->stream_) != HIPBLAS_STATUS_SUCCESS) {
    AssignError(error_msg, "hipblasCreate failed");
    return nullptr;
  }
  const Config& c = model.config();
  if (options.max_context > c.MaxContextLength()) {
    AssignError(error_msg, "executor context exceeds the model context");
    return nullptr;
  }
  e->context_capacity_ = std::max(c.context_length, options.max_context);
  e->yarn_ = MakeYarnRope(c.rope_scaling, c.rotary_dim, c.rope_theta);
  // With YaRN configured, a session runs unscaled while it fits the native
  // context and takes the smallest whole factor covering its positions past
  // it, up to the configured one (SetYarnFactor re-rotates its cached keys).
  if (c.rope_scaling.Enabled()) {
    e->dynamic_yarn_ = true;
    e->yarn_max_ = c.rope_scaling;
    e->yarn_ = YarnRope{};  // every session starts unscaled
  }
  // Pinned host staging serves both scratch sets: T is the widest pass.
  const std::size_t T = e->options_.max_batch;
  const std::size_t Tn = e->narrow_batch_;
  e->blaslt_ = BlasLt::Create(e->stream_, error_msg);
  if (e->blaslt_ == nullptr) {
    return nullptr;
  }
  if (MatrixRows(Tn)) {
    // The first indexer heuristic query also loads the library's code object.
    // Do that before readiness instead of leaving a ~100 ms GPU idle gap in
    // the first prefill. Exact geometry still determines every plan; no trial
    // GEMM runs and no model activations or session state are touched.
    for (const auto& layer : model.layers()) {
      for (const auto* tensor : {&layer.indexer_k, &layer.indexer_q}) {
        if (!tensor->empty() &&
            (tensor->type == GgmlType::kBF16 ||
             tensor->type == GgmlType::kF16) &&
            !e->blaslt_->Prepare(
                tensor->type == GgmlType::kBF16 ? HIP_R_16BF : HIP_R_16F,
                tensor->rows, Tn, tensor->cols, error_msg)) {
          return nullptr;
        }
      }
    }
  }
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  auto& a = e->allocations_;
  Scratch& s = e->s_;
  auto f32 = [&](std::size_t n) { return Alloc<float>(a, n, error_msg); };
  // The vector routes' Q8_1 rows: eight, or a 9-16-row verification's.
  const int q8_rows = static_cast<int>(std::max(kVecBatch, e->verify_rows_));
  for (void*& slot : s.x_q8) {
    slot = Alloc<std::uint8_t>(
        a,
        qwen4exp_mmq_q8_1_bytes(q8_rows, static_cast<int>(model.max_q8_cols())),
        error_msg);
  }
  s.head_q8 = Alloc<std::uint8_t>(
      a,
      qwen4exp_mmq_q8_1_bytes(qwen4exp_mmq_q6_K_head_rows(),
                              static_cast<int>(model.max_q8_cols())),
      error_msg);
  const auto q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, qwen4exp_mmq_q8_1_bytes(q8_rows, static_cast<int>(k)), error_msg);
  };
  // The fused mixer's rows (kFusedMixerRows), or a 9-16-row verification's:
  // its unfused combine and SiLU write a Q8_1 row per verified token.
  const int mixer_rows = std::max(static_cast<int>(kFusedMixerRows), q8_rows);
  const auto mixer_q8_1 = [&](std::size_t k) {
    return Alloc<std::uint8_t>(
        a, qwen4exp_mmq_q8_1_bytes(mixer_rows, static_cast<int>(k)), error_msg);
  };
  s.xn_q8_1 = mixer_q8_1(hc_dim);
  s.lo_q8_1 = mixer_q8_1(c.hc_low_rank);
  s.mixed_q8_1 = q8_1(hidden);
  s.gdn_q8_1 = q8_1(c.SsmValueDim());
  s.ctx_q8_1 = q8_1(c.AttentionQDim());
  e->hc_fused_state_ = Alloc<std::uint8_t>(
      a, e->options_.ops->hc_mix_q8_fused_state_bytes(), error_msg);
  e->gdn_fused_state_ = Alloc<std::uint8_t>(a, GdnFusedStateBytes(), error_msg);
  // One per request of a decode batch (GatedDeltaNetBatch, up to eight).
  e->gdn_batch_fused_state_ =
      Alloc<std::uint8_t>(a, 8 * GdnFusedStateBytes(), error_msg);
  e->router_fused_state_ =
      Alloc<std::uint8_t>(a, RouterFusedStateBytes(), error_msg);
  e->router_batch_state_ =
      Alloc<std::uint8_t>(a, RouterBatchStateBytes(), error_msg);
  {
    // moe_route.hpp: two counters and two lists of MoeBatchGroup (18 ints)
    // per slot; the order is sorted ids, slot of rank, and the runs.
    const std::size_t slots = std::size_t{kRouteRows} * c.num_experts_used;
    e->route_groups_ = Alloc<std::int32_t>(a, 2 + 2 * slots * 18, error_msg);
    e->route_order_ = Alloc<std::int32_t>(a, 3 * slots + 1, error_msg);
    e->moe_side_q8_bytes_ =
        qwen4exp_mmq_q8_1_bytes(static_cast<int>(kRouteRows + kVecBatch),
                                static_cast<int>(model.max_q8_cols()));
    e->moe_side_q8_ = Alloc<std::uint8_t>(a, e->moe_side_q8_bytes_, error_msg);
  }
  if (c.ple_layer >= 0)
    e->ple_emb_dev_ = Alloc<float>(
        a, std::size_t{kRouteRows} * c.PleEmbeddingDim(), error_msg);
  e->moe_down_q8_state_ = Alloc<std::uint32_t>(
      a, std::size_t{32} * (kMoeDownQ8Rows / 32), error_msg);
  e->indexer_fused_state_ =
      Alloc<std::uint8_t>(a, IndexerFusedStateBytes(), error_msg);
  e->mask_words_ = c.SparseMaskWords(e->context_capacity_);
  // Keep score/selection traffic near the device cache size. Captured
  // verification still needs all its rows at the maximum context.
  const std::size_t score_stride = std::size_t{e->mask_words_} * 32;
  e->select_score_floats_ =
      std::max(kVecBatch * score_stride,
               std::min(std::size_t{5 * 1024 * 1024}, 512 * score_stride));
  s.scores = f32(e->select_score_floats_ + kSelectScoreExtraFloats);
  s.select_deep = nullptr;
  if (c.compress_ratio != 0 &&
      e->context_capacity_ / c.compress_ratio >= kSelectDeepMinBlocks)
    s.select_deep = Alloc<std::uint8_t>(
        a, SelectDeepScratchBytes(kSelectDeepRows), error_msg);
  s.attn_partials = f32(static_cast<std::size_t>(kVecBatch) * c.num_heads *
                        kAttnSplits * (c.head_dim + 2));
  s.attn_lists = Alloc<std::uint32_t>(
      a, std::size_t{kVecBatch} * (c.indexer_top_k / c.compress_ratio),
      error_msg);
  s.attn_counts = Alloc<std::uint32_t>(a, kVecBatch, error_msg);
  if (c.ple_layer >= 0) {
    s.ple_history_scratch =
        f32(static_cast<std::size_t>(c.PleConvHistory()) * hc_dim);
    // The quantizer reads each n-gram row once. On this UMA target it can
    // consume the coherent reader buffer directly, without another device
    // allocation or upload. Its address stays fixed for graph replay; the
    // next-chunk prefetch uses separate storage until this forward finishes.
    // Both scratch sets share it, so it holds the widest pass.
    void* pinned = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &pinned, T * c.PleEmbeddingDim() * sizeof(float),
                   hipHostMallocMapped | hipHostMallocCoherent),
               "pinned n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_emb_ = static_cast<float*>(pinned);
    if (!Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&s.ple_emb),
                                       pinned, 0),
               "mapped n-gram buffer", error_msg)) {
      return nullptr;
    }
    e->host_rows_.resize(T * c.ple_heads);
    if (ngram)
      ngram->ReserveGather(T * c.ple_heads);
  }
  s.expert_counts = Alloc<std::uint32_t>(a, c.num_experts, error_msg);
  s.routed_bounds = Alloc<std::int32_t>(a, c.num_experts + 1, error_msg);
  s.routed_cursors = Alloc<std::int32_t>(a, c.num_experts, error_msg);
  // Buffers with a row per pass token, whole at the narrow width.
  if (!e->CarveRowScratch(s, Tn, [&](std::size_t bytes) -> void* {
        return Alloc<std::uint8_t>(a, bytes, error_msg);
      }))
    return nullptr;
  // Hooks and DFlash2 captures read every layer of one batch: such a model
  // keeps passes of one narrow batch.
  namespace qwen4exp_ext = ext::qwen::qwen4exp;
  const bool whole_passes =
      e->dflash2() ||
      (options.stage_hooks &
       (qwen4exp_ext::kPromptLayers | qwen4exp_ext::kReduceOutputs)) != 0;
  if (model.tp_world_size() > 1 && !whole_passes) {
    Scratch& pair = e->pair_.scratch;
    pair.tokens = Alloc<std::int32_t>(a, Tn, error_msg);
    pair.res = f32(Tn * hc_dim);
    if (s.res16 != nullptr)
      pair.res16 = Alloc<std::uint16_t>(a, Tn * hc_dim, error_msg);
    pair.inject = f32(Tn * c.hc_count * HcInjectParts(hidden));
    pair.block_out = f32(Tn * hidden);
    e->pair_.control = Alloc<Session::Control>(a, 1, error_msg);
  }
  // A prefill pass's head also takes its checkpoints' last rows.
  // A 9-16-row verification keeps every row's logits on the device; the
  // host copy takes them in pieces of max_logit_rows (Forward).
  s.logits = f32(static_cast<std::size_t>(
                     std::max(e->HeadRowCapacity(), e->verify_rows_)) *
                 c.vocab_size);
  if (const auto* trim = model.head_trim()) {
    // One projection can carry a decode batch of 8 sessions by 8 rows, one
    // verification chain or a wide copy verification (up to kWideRows); the
    // fallback kernel flags at most kHeadTrimMaxRows, so the scratch holds
    // that many rows.
    static_assert(kWideRows <= kHeadTrimMaxRows);
    const std::uint32_t head_rows = kHeadTrimMaxRows;
    if (e->options_.max_logit_rows > kHeadTrimMaxRows) {
      AssignError(error_msg,
                  "the trimmed head scores at most 64 logit rows per pass "
                  "(draft tokens up to 63)");
      return nullptr;
    }
    e->head_compact_ = f32(std::size_t{head_rows} * trim->head.rows);
    e->head_flags_ = Alloc<std::int32_t>(a, head_rows, error_msg);
    e->head_counters_ = Alloc<unsigned long long>(a, 3, error_msg);
    if (trim->tier2_rows != 0 && (e->head_flags2_ = Alloc<std::int32_t>(
                                      a, head_rows, error_msg)) == nullptr)
      return nullptr;
    if (trim->timing) {
      int device = 0;
      int khz = 0;
      if (hipGetDevice(&device) != hipSuccess ||
          hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate,
                                device) != hipSuccess ||
          khz <= 0) {
        AssignError(error_msg,
                    "--vocab-trim-timing: the device reports no wall clock "
                    "rate");
        return nullptr;
      }
      e->head_ns_per_tick_ = 1.0e6 / static_cast<double>(khz);
      e->head_timing_ = Alloc<unsigned long long>(
          a, kHeadTimingCounters + kHeadTimingStamps, error_msg);
      if (e->head_timing_ == nullptr)
        return nullptr;
    }
    if (trim->counters) {
      e->head_ctr_ = Alloc<unsigned long long>(
          a, HeadCounterStats::kCounterCount, error_msg);
      e->head_rowinfo_ = Alloc<std::int32_t>(a, head_rows, error_msg);
      if (e->head_ctr_ == nullptr || e->head_rowinfo_ == nullptr)
        return nullptr;
    }
    if (trim->rowlog) {
      e->head_rowlog_ = Alloc<unsigned long long>(a, kRowLogWords, error_msg);
      if (e->head_rowlog_ == nullptr)
        return nullptr;
    }
    if (trim->discard_aware) {
      e->head_argmax_ = Alloc<std::int32_t>(a, head_rows, error_msg);
      e->head_defer_ = Alloc<std::int32_t>(a, head_rows, error_msg);
      void* defer_host = nullptr;
      void* flags_host = nullptr;
      if (e->head_argmax_ == nullptr || e->head_defer_ == nullptr ||
          !Check(e->host_allocations_.Allocate(
                     &defer_host, head_rows * sizeof(std::int32_t)),
                 "pinned deferred head flags", error_msg) ||
          !Check(e->host_allocations_.Allocate(
                     &flags_host, head_rows * sizeof(std::int32_t)),
                 "pinned head flags", error_msg))
        return nullptr;
      e->head_defer_host_ = static_cast<std::int32_t*>(defer_host);
      e->head_flags_host_ = static_cast<std::int32_t*>(flags_host);
      std::fill_n(e->head_defer_host_, head_rows, 0);
    }
    e->head_quantized_ = Alloc<std::uint8_t>(
        a, std::size_t{head_rows} * (trim->head.cols / 32) * 36, error_msg);
    if (e->head_compact_ == nullptr || e->head_flags_ == nullptr ||
        e->head_counters_ == nullptr || e->head_quantized_ == nullptr)
      return nullptr;
  }
  {
    void* control = nullptr;
    void* tokens = nullptr;
    void* logits = nullptr;
    if (!Check(
            // The second one is for the second batch of ForwardPair.
            e->host_allocations_.Allocate(&control,
                                          2 * sizeof(Session::Control)),
            "pinned control buffer", error_msg) ||
        !Check(e->host_allocations_.Allocate(&tokens, T * sizeof(std::int32_t)),
               "pinned token buffer", error_msg) ||
        !Check(
            e->host_allocations_.Allocate(
                &logits, static_cast<std::size_t>(e->options_.max_logit_rows) *
                             c.vocab_size * sizeof(float)),
            "pinned logits buffer", error_msg)) {
      return nullptr;
    }
    void* counts = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &counts, c.num_experts * sizeof(std::uint32_t)),
               "pinned expert counts", error_msg)) {
      return nullptr;
    }
    e->counts_host_ = static_cast<std::uint32_t*>(counts);
    void* tiles = nullptr;
    if (!Check(e->host_allocations_.Allocate(
                   &tiles,
                   3 * RoutedTileCapacity(slots, c) * sizeof(std::int32_t)),
               "pinned routed tile map", error_msg)) {
      return nullptr;
    }
    e->tiles_host_ = static_cast<std::int32_t*>(tiles);
    e->tiles_host_capacity_ = 3 * RoutedTileCapacity(slots, c);
    e->control_host_ = static_cast<Session::Control*>(control);
    e->tokens_host_ = static_cast<std::int32_t*>(tokens);
    e->logits_host_ = static_cast<float*>(logits);
  }
  // The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
  // W8A8 down projection) needs the four-stream geometry, 32-wide blocks and
  // a Q8_0 down projection.
  e->wide_mixer_ = c.hc_count == 4 && c.hidden_size % 32 == 0 &&
                   !model.layers().empty() &&
                   model.layers()[0].hc_ffn.down.type == GgmlType::kQ8_0;
  if (model.has_mtp() || e->dflash2()) {
    s.mtp_argmax = Alloc<ArgmaxCandidate>(a, kArgmaxParts, error_msg);
    // The draft token and its confidence (float bits), one host transfer.
    s.mtp_token = Alloc<std::int32_t>(a, 2, error_msg);
    s.draft_head_ids = Alloc<std::int32_t>(a, kDraftHeadRows, error_msg);
    const auto candidate_ids = std::max<std::size_t>(
        MtpCandidateWorkspaceSize(c.vocab_size),
        e->options_.max_speculative * kArgmaxParts *
            sizeof(PenaltyArgmaxCandidate) / sizeof(std::uint32_t));
    s.mtp_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    s.mtp_scratch_ids = Alloc<std::uint32_t>(a, candidate_ids, error_msg);
    // Final selection consumes intermediate IDs before writing its scores.
    // Pack those scores behind the 64 returned IDs for one host transfer.
    s.mtp_scores = reinterpret_cast<float*>(s.mtp_ids + kMtpCandidates);
    if (!Check(e->host_allocations_.Allocate(&e->mtp_token_host_,
                                             2 * sizeof(std::int32_t)),
               "pinned draft token", error_msg) ||
        !Check(e->host_allocations_.Allocate(&e->mtp_candidates_host_,
                                             sizeof(MtpCandidateLogits)),
               "pinned draft candidates", error_msg)) {
      return nullptr;
    }
    std::construct_at(e->mtp_candidates_host_);
    e->mtp_candidates_host_->size =
        std::min<std::size_t>(c.vocab_size, kMtpCandidates);
    const auto rows = std::min<std::size_t>(7, e->options_.max_speculative - 1);
    if (rows != 0) {
      e->verification_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      e->verification_scratch_ids_ = Alloc<std::uint32_t>(
          a, rows * MtpCandidateWorkspaceSize(c.vocab_size), error_msg);
      const auto mask_words = (c.vocab_size + 31U) / 32U;
      e->verification_allowed_masks_ =
          Alloc<std::uint32_t>(a, rows * mask_words, error_msg);
      const auto candidates = rows * (kMtpCandidates + kCompactPenaltyLimit);
      e->verification_candidates_ =
          Alloc<sampling::LogitCandidate>(a, candidates, error_msg);
      if (!Check(e->host_allocations_.Allocate(
                     &e->verification_allowed_masks_host_,
                     rows * mask_words * sizeof(std::uint32_t)),
                 "pinned verification constraint masks", error_msg) ||
          !Check(e->host_allocations_.Allocate(
                     &e->verification_candidates_host_,
                     candidates * sizeof(sampling::LogitCandidate)),
                 "pinned verification candidates", error_msg) ||
          !Check(hip::AllocateDevice(&e->verification_penalties_,
                                     rows * kCompactPenaltyLimit *
                                         sizeof(sampling::TokenPenalty)),
                 "verification penalties", error_msg))
        return nullptr;
      e->verification_penalty_capacity_ = rows * kCompactPenaltyLimit;
      e->verification_penalty_host_.reserve(e->verification_penalty_capacity_);
    }
  }
  for (void* p : a) {
    if (p == nullptr) {
      return nullptr;
    }
  }
  e->narrow_s_ = s;
  e->scratch_rows_ = e->narrow_batch_;
  if (e->scratch_arena_) {
    // Wide passes run on further sets of the row buffers, one per width,
    // whose pages are mapped only while such passes run; every other
    // buffer is shared.
    for (const auto width : e->wide_set_rows_) {
      (void)e->scratch_arena_->StartSet();
      Scratch& wide = e->wide_sets_.emplace_back(s);
      if (!e->CarveRowScratch(wide, width, [&](std::size_t bytes) {
            return e->scratch_arena_->Take(bytes, 0, error_msg);
          }))
        return nullptr;
    }
  }
  // Stages attach once the executor's scratch exists, before the first
  // pass (CalibrateDecodeOverlap runs MoE layers).
  {
    namespace fn = ext::qwen::qwen4exp;
    static fn::Stages gguf_stages;
    e->stages_ = options.stages != nullptr ? options.stages : &gguf_stages;
    // An extension's stages may read the recurrent state themselves.
    e->default_stages_ = options.stages == nullptr ||
                         typeid(*options.stages) == typeid(fn::Stages);
    e->lazy_rollback_ = e->default_stages_;
    e->stage_impl_.executor = e.get();
    const auto& layers = model.layers();
    e->stage_layers_.reserve(layers.size());
    for (std::size_t il = 0; il < layers.size(); ++il)
      e->stage_layers_.push_back(
          fn::LayerAccess::Make(&layers[il], static_cast<std::uint32_t>(il)));
    const fn::Limits limits{
        e->options_.max_batch,
        e->narrow_batch_,
        e->options_.max_context,
        e->stage_layers_,
        ToTensor(model.output()),
        model.has_mtp() ? fn::LayerAccess::Make(&model.mtp(), fn::Layer::kMtp)
                        : fn::Layer{}};
    const std::size_t bytes = e->stages_->ScratchBytes(limits);
    if (bytes != 0) {
      if (!Check(hipMalloc(&e->stage_scratch_, bytes), "stage scratch",
                 error_msg))
        return nullptr;
      e->allocations_.push_back(e->stage_scratch_);
    }
    if (!e->stages_->Attach({e->stage_scratch_, bytes, e->stream_, limits},
                            error_msg))
      return nullptr;
    const std::uint32_t hooks = options.stage_hooks;
    e->prompt_layer_hook_ = (hooks & fn::kPromptLayers) != 0;
    e->allow_decode_graphs_ = (hooks & fn::kNoDecodeGraphs) == 0;
    e->allow_decode_overlap_ = (hooks & fn::kNoDecodeOverlap) == 0;
    e->reduce_output_hook_ = (hooks & fn::kReduceOutputs) != 0;
    if (e->prompt_layer_hook_)
      e->prompt_layers_ = layers;
  }
  // A TP pass queues host work for every exchange (QueuePartial), which a
  // replayed graph would skip, and the two ranks would time their own
  // decode layouts; TP=2 keeps the serial, eager dispatch.
  if (model.tp_world_size() > 1) {
    e->allow_decode_graphs_ = false;
    e->allow_decode_overlap_ = false;
  }
  // Alloc's zero fills (and any load-time work) ran on the null stream, which
  // non-blocking compute streams do not wait for: land them before the first
  // pass reads the scratch.
  if (options.non_blocking_streams &&
      !Check(hipDeviceSynchronize(), "executor init", error_msg))
    return nullptr;
  // Calibrate even when the overlap is switched off, so startup runs the
  // same passes (the first grows the GEMM tier's arena); only the chosen
  // layout is then forced serial.
  if (!e->CalibrateDecodeOverlap(error_msg))
    return nullptr;
  if (options.decode_switches) {
    const bool calibrated = e->decode_overlap_;
    if (e->decode_switches_.disable_overlap)
      e->decode_overlap_ = false;
    std::cerr << DecodeSwitchesLine(e->decode_switches_, calibrated,
                                    e->decode_overlap_)
              << '\n';
  }
  // The weight prefetch adds cross-stream dependencies of the same kind as
  // the shared-expert overlap; where those cost more than the overlap saves
  // (issue #1107), the prefetch would too. GUFO_DISABLE_DECODE_OVERLAP turns
  // it off with the overlap, so decode passes run on a single stream.
  e->decode_prefetch_ = e->decode_overlap_;
  return e;
}

ext::qwen::qwen4exp::Layer Executor::LayerHandle(
    const DeviceLayer& l) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  const auto& layers = model_->layers();
  if (&l >= layers.data() && &l < layers.data() + layers.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - layers.data()));
  if (!prompt_layers_.empty() && &l >= prompt_layers_.data() &&
      &l < prompt_layers_.data() + prompt_layers_.size())
    return fn::LayerAccess::Make(
        &l, static_cast<std::uint32_t>(&l - prompt_layers_.data()));
  return fn::LayerAccess::Make(&l, fn::Layer::kMtp);
}

std::optional<std::uint32_t> Executor::LoraAt(const DeviceLayer& l,
                                              LoraSlot slot) const noexcept {
  if (pass_lora_ == nullptr)
    return std::nullopt;
  const auto layer = LayerHandle(l).index();
  if (layer == ext::qwen::qwen4exp::Layer::kMtp)
    return std::nullopt;
  const auto site = LoraSite(layer, slot);
  if (pass_lora_->sites[site].empty())
    return std::nullopt;
  return site;
}

void Executor::SteerOutput(const DeviceLayer& l, float* out, std::uint32_t rows,
                           bool moe) const {
  if (pass_lora_ == nullptr || !pass_lora_->Steering())
    return;
  const auto layer = LayerHandle(l).index();
  const bool draft = layer == ext::qwen::qwen4exp::Layer::kMtp;
  if (fuse_steer_ && out == s_.block_out) {
    // The combine that reads this write applies its term.
    steer_ = draft ? hip::SteeringTerm{}
                   : pass_lora_->SoleSteer(SteerSite(layer, moe));
    return;
  }
  if (draft)
    return;
  pass_lora_->Steer(SteerSite(layer, moe), out, {rows, 0, config().hidden_size},
                    stream_);
}

ext::qwen::qwen4exp::StageContext Executor::StageCtx(
    const DeviceLayer* l, std::uint32_t n_tokens,
    std::string* error_msg) const noexcept {
  namespace fn = ext::qwen::qwen4exp;
  return {
      stream_,         prefill_phase ? fn::Phase::kPrompt : fn::Phase::kDecode,
      n_tokens,        l != nullptr ? LayerHandle(*l) : fn::Layer{},
      stage_defaults_, stage_scratch_,
      error_msg};
}

bool Executor::StageLinear(const DeviceTensor& w,
                           const ext::qwen::qwen4exp::LinearInput& in,
                           float* out, std::uint32_t n_tokens,
                           std::string* error_msg) const {
  return stages_->Linear(StageCtx(nullptr, n_tokens, error_msg), ToTensor(w),
                         in, out);
}

bool Executor::StageGroup(std::span<const ext::qwen::qwen4exp::LinearJob> jobs,
                          const ext::qwen::qwen4exp::LinearInput& in,
                          std::uint32_t n_tokens,
                          std::string* error_msg) const {
  return stages_->LinearGroup(StageCtx(nullptr, n_tokens, error_msg), jobs, in);
}

bool Executor::PromptLayer(std::uint32_t il, std::uint32_t n_tokens,
                           const DeviceLayer** layer,
                           std::string* error_msg) const {
  namespace fn = ext::qwen::qwen4exp;
  fn::LayerEdit edit = fn::LayerAccess::MakeEdit(&prompt_layers_[il], il);
  fn::StageContext ctx = StageCtx(&prompt_layers_[il], n_tokens, error_msg);
  bool use = false;
  if (!stages_->PromptLayer(ctx, edit, &use))
    return false;
  if (use)
    *layer = &prompt_layers_[il];
  return true;
}

bool Executor::CarveRowScratch(
    Scratch& s, std::size_t T,
    const std::function<void*(std::size_t)>& allocate) const {
  const Config& c = config();
  const DeviceModel& model = *model_;
  const std::size_t hc_dim = c.HcDim();
  const std::size_t hidden = c.hidden_size;
  const std::size_t slots = T * c.num_experts_used;
  bool ok = true;
  const auto bytes = [&](std::size_t count) {
    void* p = allocate(count);
    ok = ok && p != nullptr;
    return p;
  };
  const auto f32 = [&](std::size_t n) {
    return static_cast<float*>(bytes(n * sizeof(float)));
  };
  const auto i32 = [&](std::size_t n) {
    return static_cast<std::int32_t*>(bytes(n * sizeof(std::int32_t)));
  };
  s.tokens = i32(T);
  // Room for rows padded by kHalfRowPad (HalfRowsGemm).
  s.x_half =
      bytes(T * (model.max_half_cols() + kHalfRowPad) * sizeof(std::uint16_t));
  s.x_q8t = bytes(Q8TiledBytes(T, model.max_q8_cols()));
  s.res = f32(T * hc_dim);
  s.res16 = options_.bf16_prefill_residual
                ? static_cast<std::uint16_t*>(
                      bytes(T * hc_dim * sizeof(std::uint16_t)))
                : nullptr;
  s.xn = f32(T * hc_dim);
  s.xn_half = static_cast<__half*>(bytes(T * hc_dim * sizeof(__half)));
  s.xn_q8t = bytes(Q8TiledBytes(T, hc_dim));
  s.lo = f32(T * c.hc_low_rank);
  s.mixed = f32(T * hidden);
  s.inject = f32(T * c.hc_count * HcInjectParts(hidden));
  s.block_out = f32(T * hidden);
  s.hc_defer_w = f32(T * c.hc_count);
  const std::size_t linear_projection = std::max<std::size_t>(
      c.SsmConvChannels() + c.SsmValueDim(), c.ple_layer >= 0 ? hc_dim : 0);
  const std::size_t linear_floats =
      T * (linear_projection + 2 * c.ssm_num_v_heads + 2 * c.SsmKeyDim() +
           2 * c.SsmValueDim()) +
      (T + c.ssm_conv_kernel) * c.SsmConvChannels();
  const std::size_t attention_floats =
      T *
      (5 * c.AttentionQDim() + 4 * c.AttentionKvDim() +
       c.indexer_heads * c.indexer_head_dim + c.indexer_head_dim + mask_words_);
  const std::size_t expert_floats = slots * (2 * c.expert_ff + hidden);
  // Linear/full attention and routed experts run sequentially on stream_.
  // Their intermediates die before the next stage, including batched rows,
  // MTP catch-up and the deferred MoE epilogue consumed by Combine. Keep
  // stable addresses for graph replay without reserving all three stages.
  float* const stage =
      f32(std::max({linear_floats, attention_floats, expert_floats,
                    T * (linear_projection + hc_dim)}));
  if (stage == nullptr) {
    return false;
  }
  // Mixer gates die before attention/experts start. PLE also uses this
  // buffer as its key, so keep it beyond PLE's gated output at stage.
  s.hc_gate = stage + T * linear_projection;
  float* cursor = stage;
  const auto take = [&](std::size_t count) {
    float* result = cursor;
    cursor += count;
    return result;
  };
  // Stacked and separate SSM projections are mutually exclusive. MTP's
  // projected embedding is consumed before attention and reuses this space.
  s.qkvz = take(T * linear_projection);
  s.qkv = s.qkvz;
  s.z = s.qkvz + T * c.SsmConvChannels();
  s.alpha_beta = take(T * 2 * c.ssm_num_v_heads);
  s.conv_scratch = take((T + c.ssm_conv_kernel) * c.SsmConvChannels());
  s.qn = take(T * c.SsmKeyDim());
  s.kn = take(T * c.SsmKeyDim());
  s.gdn_raw = take(T * c.SsmValueDim());
  s.gdn_out = take(T * c.SsmValueDim());
  cursor = stage;
  s.qg = take(T * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim()));
  s.q = take(T * c.AttentionQDim());
  s.attn_gate = take(T * c.AttentionQDim());
  s.k = take(T * c.AttentionKvDim());
  s.v = take(T * c.AttentionKvDim());
  s.iq = take(T * c.indexer_heads * c.indexer_head_dim);
  s.ik = take(T * c.indexer_head_dim);
  s.mask = reinterpret_cast<std::uint32_t*>(take(T * mask_words_));
  s.ctx = take(T * c.AttentionQDim());
  if (c.ple_layer >= 0) {
    // PLE finishes before this layer's mixer/SSM. Its gate consumes key
    // and query before normalization/convolution reuse those two buffers.
    // The gated input stays separate until PleInject consumes both outputs.
    s.ple_key = s.hc_gate;
    s.ple_value = s.block_out;
    s.ple_query = s.xn;
    s.ple_gated = s.qkvz;
    s.ple_norm = s.hc_gate;
    s.ple_conv = s.xn;
  }
  s.router = f32(T * (c.num_experts + 1));
  s.ids = i32(slots);
  const std::size_t compact = RoutedCompactRows(slots, c.num_experts);
  s.rows_token = i32(compact);
  s.rows_slot = i32(compact);
  s.routed_tiles = i32(3 * RoutedTileCapacity(slots, c));
  s.weights = f32(slots);
  cursor = stage;
  s.gate_e = take(slots * c.expert_ff);
  s.up_e = take(slots * c.expert_ff);
  s.down_e = take(slots * hidden);
  s.shexp_gate = f32(T * c.shared_expert_ff);
  s.shexp_up = f32(T * c.shared_expert_ff);
  s.shexp_out = f32(T * hidden);
  s.shexp_half =
      static_cast<__half*>(bytes(T * c.shared_expert_ff * sizeof(__half)));
  if (model.has_mtp()) {
    // The trunk's kept rows are session-owned. Its transient residual and
    // mixer buffers are free while MTP constructs its input. The split
    // projections consume h/embd before the first mixer rewrites xn/mixed.
    s.mtp_h = s.xn;
    s.mtp_embd = s.mixed;
    s.mtp_eproj = s.qkvz;
    s.mtp_res = s.res;
  }
  return ok;
}

bool Executor::AcquireWidePasses(std::size_t rows) const {
  if (!scratch_arena_)
    return pair_.scratch.res != nullptr;
  const auto fits =
      std::lower_bound(wide_set_rows_.begin(), wide_set_rows_.end(),
                       std::min<std::size_t>(rows, options_.max_batch));
  const auto set = static_cast<std::size_t>(fits - wide_set_rows_.begin());
  if (scratch_arena_->transient_mapped()) {
    // A narrower set gives way between passes; during one, it stays.
    if (scratch_arena_->mapped_set() >= set || wide_pass_running_)
      return true;
    scratch_arena_->ReleaseTransient();
  }
  // The wide set plus room for what the pass maps itself (its K/V and
  // checkpoint pages) must fit the device heap after the state promised to
  // sessions, and leave the host its free floor. Mapping may reclaim clean
  // page cache: 55-91 ms for the 4.6 GiB set with no compaction stalls,
  // while only prefills run. The RAM cache's pages are pinned and stay.
  const std::size_t bytes =
      scratch_arena_->transient_bytes(set) + kWidePassSpare;
  // Count the last wide set's pages as free only once they are.
  scratch_arena_->FinishRelease();
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  if (gufo::mem::MemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
    (void)hipGetLastError();
    return false;
  }
  if (free_bytes < bytes ||
      gufo::mem::HostAvailableBytes() < gufo::mem::HostFreeFloorBytes() + bytes)
    return false;
  return scratch_arena_->MapTransient(nullptr, set);
}

void Executor::ReleaseWidePasses() const {
  // Nothing reads the wide set once the pass that used it returned: only
  // the shared pinned n-gram buffer outlives it, for the next prefetch.
  // Unmapping waits for in-flight GPU work (10-15 ms measured).
  if (!scratch_arena_ || !scratch_arena_->transient_mapped() ||
      wide_pass_running_)
    return;
  scratch_arena_->ReleaseTransient();
}

bool Executor::CalibrateDecodeOverlap(std::string* error_msg) {
  decode_overlap_ = false;
  // rocprofiler-sdk (rocprofv3) deadlocks on a decode graph whose shared
  // expert runs on the side stream: its queue interception threads wait on
  // the cross-queue dependency before writing the packet that satisfies it.
  // Profiled runs keep the serial layout, whose outputs are the same.
  if (!allow_decode_overlap_ ||
      platform::ModuleLoaded("librocprofiler-sdk.so.1"))
    return true;
  const auto& layers = model_->layers();
  // Only some shared experts overlap (SharedExpertOverlaps).
  if (std::none_of(layers.begin(), layers.end(), [this](const DeviceLayer& l) {
        return SharedExpertOverlaps(l, 1);
      }))
    return true;
  // One decode row through every layer: the weights stream from memory as
  // they do in decode instead of being reread from cache.
  std::vector<float> row(config().hidden_size);
  for (std::size_t i = 0; i < row.size(); ++i)
    row[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
  if (!Check(hipMemcpy(s_.mixed, row.data(), row.size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "overlap calibration input", error_msg))
    return false;
  // Time eager passes, not graph replays. The fork/join cost shows up in eager
  // passes too, so they rank the layouts the same way (Windows/TheRock 10.0:
  // eager 9.8 ms serial vs 12.7 ms overlapped, replays 8.9 vs 12.9 ms).
  // Capturing a graph this early instead left that process's decode about
  // 0.7% slower. Alternate the layouts and keep each one's fastest pass; the
  // first round grows the GEMM tier's arena and is not timed.
  const auto dispatch = SavedDispatch();
  double best[2] = {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
  for (int round = 0; round < 4; ++round) {
    for (int layout = 0; layout < 2; ++layout) {
      decode_overlap_ = layout == 1;
      const auto start = std::chrono::steady_clock::now();
      for (const auto& l : layers) {
        // In decode the HC mixer rewrites each layer's MoE input, which
        // invalidates the converted-input caches. Clear them here too, so
        // every layer converts its input instead of reusing the previous
        // layer's copy of the same s_.mixed.
        DropReadyQ8();
        q8t_src_ = nullptr;
        half_src_ = nullptr;
        if (!Moe(l, s_.mixed, s_.block_out, 1, error_msg))
          return false;
      }
      if (!Check(hipStreamSynchronize(stream_), "overlap calibration",
                 error_msg))
        return false;
      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      if (round > 0)
        best[layout] = std::min(best[layout], elapsed.count());
    }
  }
  DispatchState() = dispatch;
  // A tie keeps the serial layout. The layouts' outputs are identical, so
  // either choice changes only speed.
  decode_overlap_ = best[1] < best[0];
  return true;
}

std::unique_ptr<Session> Executor::CreateSession(core::SessionMode mode,
                                                 std::uint32_t max_context,
                                                 std::string* error_msg) const {
  std::unique_ptr<Session> s(new Session());
  s->owner_ = this;
  s->mtp_enabled_ = mode == core::SessionMode::kSpeculative && has_mtp();
  if (mode == core::SessionMode::kSpeculative && !speculative()) {
    AssignError(error_msg,
                "speculative session requires a loaded MTP or DFlash2 drafter");
    return nullptr;
  }
  const Config& c = config();
  if (max_context == 0 || max_context > context_capacity_) {
    AssignError(error_msg, "session context exceeds the model context");
    return nullptr;
  }
  s->max_context_ = max_context;
  // Every pass pools the blocks it completes, so only an incomplete block
  // precedes the current batch. The ring keeps room for the pre-budget
  // backlog of snapshots written before that, which restoring pools at once.
  // Completed block keys remain in block_k; their raw rows are dead.
  s->index_capacity_ = IndexerCapacity(c, options_.max_batch, max_context);
  s->linear_.resize(c.num_layers);
  s->attention_.resize(c.num_layers);
  // K/V keeps a fixed address for the whole context, backed by pages as
  // positions are written (EnsureKv); the account charges them to the
  // shared state budget (#715), and its margin covers the tile EnsureKv
  // backs past the frontier. Pooled keys are regions backed whole, so
  // checkpoints share their pages like the K/V's.
  const SessionStateLayout layout = DeclareSessionState(mode, max_context);
  s->state_ = gufo::mem::SessionState::Create(layout.state, error_msg);
  if (!s->state_)
    return nullptr;
  const auto& state = *s->state_;
  s->account_ = state.account();
  s->allocated_bytes_ = state.allocated_bytes();
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      auto& l = s->linear_[il];
      l.conv_state = state.data<float>(ids.conv);
      l.state = state.data<float>(ids.state);
    } else {
      auto& at = s->attention_[il];
      at.k_cache = state.data<__half>(ids.k);
      at.v_cache = state.data<__half>(ids.v);
      at.index_k = state.data<float>(ids.index_k);
      at.block_k = state.data<__half>(ids.block_k);
      s->kv_regions_.push_back(state.region(ids.k));
      s->kv_regions_.push_back(state.region(ids.v));
      s->pooled_regions_.push_back(state.region(ids.block_k));
    }
  }
  if (layout.ple_history)
    s->ple_history_ = state.data<float>(*layout.ple_history);
  s->control_ = state.data<Session::Control>(layout.control);
  if (layout.lora_scratch)
    s->lora_scratch_ = {state.data<float>(*layout.lora_scratch),
                        hip::kLoraScratchFloats};
  if (layout.mtp) {
    const auto& ids = *layout.mtp;
    s->mtp_.target_hidden = state.data<float>(layout.mtp_target_hidden);
    s->mtp_.k_cache = state.data<__half>(ids.k);
    s->mtp_.v_cache = state.data<__half>(ids.v);
    s->mtp_.index_k = state.data<float>(ids.index_k);
    s->mtp_.block_k = state.data<__half>(ids.block_k);
    s->mtp_.h = state.data<float>(layout.mtp_h);
    s->mtp_kv_regions_.push_back(state.region(ids.k));
    s->mtp_kv_regions_.push_back(state.region(ids.v));
    s->mtp_pooled_regions_.push_back(state.region(ids.block_k));
    if (layout.mtp_draft_rows) {
      s->mtp_.draft_rows = state.data<std::uint8_t>(*layout.mtp_draft_rows);
      s->mtp_.draft_ids = state.data<std::int32_t>(layout.mtp_draft_ids);
    }
  }
  // The zero fills above run on the null stream; nothing may read the new
  // buffers until they have landed.
  if (!Check(hipDeviceSynchronize(), "session init", error_msg)) {
    return nullptr;
  }
  // The table starts with the special tokens; every other slot is empty.
  if (s->mtp_.draft_rows != nullptr &&
      (!ClearDraftRows(*s, 0, error_msg) ||
       !AppendDraftRows(*s, 0, model_->draft_specials(), error_msg) ||
       !Check(hipStreamSynchronize(stream_), "draft table init", error_msg))) {
    return nullptr;
  }
  return s;
}

bool Executor::AppendDraftRows(Session& session, std::uint32_t first,
                               std::span<const std::int32_t> ids,
                               std::string* error_msg) const {
  if (ids.empty())
    return true;
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr ||
      first > model_->draft_table_rows() ||
      ids.size() > model_->draft_table_rows() - first) {
    AssignError(error_msg, "invalid draft table append");
    return false;
  }
  const auto& output = model_->draft_source();
  const std::size_t row_bytes = model_->output_row_bytes();
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || static_cast<std::uint32_t>(ids[i]) >= output.rows) {
      AssignError(error_msg, "draft table token out of range");
      return false;
    }
    // The ID goes by value, so no host buffer has to outlive the call.
    if (!Check(hipMemcpyAsync(session.mtp_.draft_rows + (first + i) * row_bytes,
                              static_cast<const std::uint8_t*>(output.data) +
                                  static_cast<std::size_t>(ids[i]) * row_bytes,
                              row_bytes, hipMemcpyDeviceToDevice, stream_),
               "draft table row", error_msg) ||
        !Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + first + i),
                                 ids[i], 1, stream_),
               "draft table id", error_msg))
      return false;
  }
  return true;
}

bool Executor::ClearDraftRows(Session& session, std::uint32_t first,
                              std::string* error_msg) const {
  if (session.owner_ != this || session.mtp_.draft_ids == nullptr ||
      first > model_->draft_table_rows()) {
    AssignError(error_msg, "invalid draft table clear");
    return false;
  }
  // Stale rows stay; an ID of -1 masks the slot.
  session.mtp_.draft_table_rows = model_->draft_table_rows();
  session.mtp_.draft_extension = 0;
  return Check(hipMemsetAsync(session.mtp_.draft_ids + first, 0xFF,
                              (model_->draft_table_capacity() - first) *
                                  sizeof(std::int32_t),
                              stream_),
               "draft table clear", error_msg);
}

namespace {

/// Calls `run(first, count)` for each maximal run of consecutive extension
/// groups set in `groups`, in DeviceModel::draft_extension() entries, and
/// stops at the first that fails.
template<typename Run>
bool ForEachExtensionRun(const std::vector<std::uint32_t>& offsets,
                         std::uint32_t groups, Run run) {
  const std::size_t count = offsets.size() - 1;
  for (std::size_t g = 0; g < count;) {
    if ((groups >> g & 1U) == 0) {
      ++g;
      continue;
    }
    std::size_t end = g + 1;
    while (end < count && (groups >> end & 1U) != 0)
      ++end;
    if (offsets[end] > offsets[g] &&
        !run(offsets[g], offsets[end] - offsets[g]))
      return false;
    g = end;
  }
  return true;
}

}  // namespace

std::uint32_t Executor::DraftTableExtension(
    const Session& session) const noexcept {
  return session.mtp_.draft_extension;
}

bool Executor::ExtendDraftTable(Session& session, std::uint32_t groups,
                                std::span<const std::uint32_t> covered,
                                std::string* error_msg) const {
  const auto& extension = model_->draft_extension();
  if (session.owner_ != this || session.mtp_.draft_rows == nullptr) {
    AssignError(error_msg, "invalid draft table extension");
    return false;
  }
  if (groups == session.mtp_.draft_extension)
    return true;
  for (const auto slot : covered) {
    if (slot >= model_->draft_table_rows()) {
      AssignError(error_msg, "invalid draft table slot");
      return false;
    }
    // An ID of -1 masks the slot (MaskDraftLogits).
    if (!Check(hipMemsetD32Async(reinterpret_cast<hipDeviceptr_t>(
                                     session.mtp_.draft_ids + slot),
                                 -1, 1, stream_),
               "draft table slot", error_msg))
      return false;
  }
  // The rows stay shared (DraftTableLogits); the IDs remap the argmax.
  std::uint32_t rows = model_->draft_table_rows();
  if (!ForEachExtensionRun(
          extension.offsets, groups,
          [&](std::uint32_t first, std::uint32_t count) {
            if (!Check(hipMemcpyAsync(session.mtp_.draft_ids + rows,
                                      extension.ids + first,
                                      count * sizeof(std::int32_t),
                                      hipMemcpyDeviceToDevice, stream_),
                       "draft table extension ids", error_msg))
              return false;
            rows += count;
            return true;
          }))
    return false;
  session.mtp_.draft_table_rows = rows;
  session.mtp_.draft_extension = groups;
  return true;
}

DeviceTensor Executor::DraftTable(const Session& session) const noexcept {
  DeviceTensor table = model_->draft_source();
  table.data = session.mtp_.draft_rows;
  table.rows = model_->draft_table_rows();
  // Other rows than the source's: never its 12.25-bit copy.
  table.c12 = nullptr;
  table.c12_side = nullptr;
  return table;
}

bool Executor::DraftTableLogits(const Session& session, const float* x,
                                float* logits, std::string* error_msg) const {
  if (!Dense(DraftTable(session), x, logits, 1, error_msg))
    return false;
  MaskDraftLogits(logits, session.mtp_.draft_ids, model_->draft_table_rows(),
                  stream_);
  const auto& extension = model_->draft_extension();
  float* out = logits + model_->draft_table_rows();
  return ForEachExtensionRun(
      extension.offsets, session.mtp_.draft_extension,
      [&](std::uint32_t first, std::uint32_t count) {
        DeviceTensor rows = model_->draft_source();
        rows.data = extension.rows + std::size_t{first} * extension.row_bytes;
        rows.type = extension.type;
        rows.rows = count;
        rows.c12 = nullptr;
        rows.c12_side = nullptr;
        if (!Dense(rows, x, out, 1, error_msg))
          return false;
        out += count;
        return true;
      });
}

bool Executor::HeadProject(const float* x, float* out, std::uint32_t rows,
                           bool batch, bool fallback, std::string* error_msg,
                           const HeadChains* chains, std::uint32_t site,
                           std::uint32_t sessions) const {
  const auto& full = model_->output();
  const auto* trim = model_->head_trim();
  if (trim == nullptr)
    return batch ? DenseBatch(full, x, out, rows, error_msg)
                 : Dense(full, x, out, rows, error_msg);
  if (trim->rows_kernel && !trim->q6k &&
      (rows > kVecBatch || MatrixRows(rows))) {
    // A Q8_0 head on its own kernel: past kVecBatch rows (and in prefill)
    // the full projection changes kernels, so such a call keeps the full
    // head and a trimmed row always scores as the full head does at the
    // same width. No row of it is deferred.
    if (head_defer_ != nullptr &&
        !Check(hipMemsetAsync(head_defer_, 0, rows * sizeof(std::int32_t),
                              stream_),
               "deferred head flags", error_msg))
      return false;
    return batch ? DenseBatch(full, x, out, rows, error_msg)
                 : Dense(full, x, out, rows, error_msg);
  }
  if (rows == 0 || rows > kHeadTrimMaxRows) {
    AssignError(error_msg, "trimmed head: logit rows outside 1..64");
    return false;
  }
  const std::uint32_t vocab = full.rows;
  // Timing stamps are kernels on the stream, so they run (and survive) inside
  // captured graphs; none is launched unless --vocab-trim-timing is on.
  const bool timed = head_timing_ != nullptr;
  const bool with_fallback = fallback && trim->threshold > 0.0F;
  const bool tier2 = with_fallback && trim->tier2_rows != 0;
  const std::int32_t* final_flags = head_flags_;
  // A chain mode other than "read now" needs the argmax of each row and the
  // chain's policy kernel (--vocab-trim-discard-aware).
  bool chained = false;
  if (with_fallback && chains != nullptr && head_argmax_ != nullptr)
    for (std::uint32_t b = 0; b < chains->count; ++b)
      chained = chained || chains->mode[b] != kHeadChainInline;
  if (head_rowlog_ != nullptr)
    HeadRowLogCall(head_rowlog_, site, rows, sessions, stream_);
  if (timed) {
    HeadTimingStamp(head_timing_, 0, stream_);
    HeadTimingStamp(head_timing_, 4, stream_);
  }
  if (!TrimHeadProject(x, rows, batch, error_msg))
    return false;
  if (timed)
    HeadTimingStamp(head_timing_, 1, stream_);
  ExpandHeadLogits(head_compact_, trim->inverse, out, rows, vocab,
                   trim->head.rows, stream_);
  if (with_fallback) {
    if (timed)
      HeadTimingStamp(head_timing_, 2, stream_);
    HeadConfidence(head_compact_, rows, trim->scored, trim->head.rows,
                   trim->threshold, head_flags_, head_counters_, stream_,
                   chained ? trim->ids : nullptr,
                   chained ? head_argmax_ : nullptr);
    if (head_rowlog_ != nullptr)
      HeadRowLogFlags(head_rowlog_, site, kRowLogFlagged, head_flags_, rows,
                      stream_);
    if (chained) {
      HeadChainPolicy(*chains, head_argmax_, head_flags_, head_defer_, rows,
                      head_timing_, stream_);
    }
    if (head_rowlog_ != nullptr)
      HeadRowLogFlags(head_rowlog_, site, kRowLogFlaggedFinal, head_flags_,
                      rows, stream_);
    if (timed)
      HeadTimingStamp(head_timing_, 3, stream_);
    final_flags = HeadFallbackPass(x, out, rows);
    if (final_flags == nullptr) {
      AssignError(error_msg, "trimmed head: full-head fallback failed");
      return false;
    }
  }
  if (timed)
    HeadTimingFinish(head_timing_, final_flags, rows, with_fallback, stream_,
                     false, tier2 ? head_flags_ : nullptr);
  // After the timing finish, so the counters' own kernel is not in phase d.
  if (head_ctr_ != nullptr && with_fallback)
    HeadCountFlagged(head_compact_, trim->head.rows, trim->scored, trim->ids,
                     out, vocab, trim->inverse, final_flags, head_rowinfo_,
                     rows, head_ctr_, stream_);
  return Check(hipGetLastError(), "trimmed head", error_msg);
}

bool Executor::TrimHeadProject(const float* x, std::uint32_t rows, bool batch,
                               std::string* error_msg) const {
  const auto* trim = model_->head_trim();
  // A Q6_K compact copy takes the head kernel (HeadQ6K), whose rows score
  // independently, so each compact row has its full-head row's bits.
  if (trim->q6k)
    return HeadQ6K(trim->head, x, head_compact_, rows, error_msg);
  // A Q8_0 compact copy on the head's own GEMV (at most kVecBatch rows here,
  // HeadProject): the kernel Dense runs for the full head at this width.
  if (trim->rows_kernel)
    return HeadRows(trim->head, x, head_compact_, rows, trim->head.rows,
                    nullptr, trim->head.rows, nullptr, error_msg);
  return batch ? DenseBatch(trim->head, x, head_compact_, rows, error_msg)
               : Dense(trim->head, x, head_compact_, rows, error_msg);
}

bool Executor::HeadRows(const DeviceTensor& w, const float* x, float* out,
                        std::uint32_t n_tokens, std::uint32_t stride_out,
                        const std::int32_t* row_ids, std::uint32_t n_rows,
                        const std::int32_t* flags,
                        std::string* error_msg) const {
  // HeadQ6K's eight-row pieces and quantization, and the kernel the full
  // head of this format runs at these widths (Q6_K: HeadQ6K's at any width;
  // Q8_0: Dense's vector GEMV, at most kVecBatch rows); only the rows, the
  // output stride and the flagged inputs differ.
  const bool q8 = w.type == GgmlType::kQ8_0;
  if ((!q8 && w.type != GgmlType::kQ6_K) || (q8 && n_tokens > kVecBatch)) {
    AssignError(error_msg, "trimmed head rows: unsupported format or width");
    return false;
  }
  constexpr std::uint32_t kRows = 8;
  for (std::uint32_t r0 = 0; r0 < n_tokens; r0 += kRows) {
    const std::uint32_t rows = std::min(kRows, n_tokens - r0);
    const float* src = x + static_cast<std::size_t>(r0) * w.cols;
    Q8Input q;
    if (!Quantize(src, rows, w.cols, &q, error_msg))
      return false;
    const void* input = q.data;
    if (input == nullptr) {
      void* slot = s_.x_q8[q8_slot_];
      q8_slot_ ^= 1u;
      if (qwen4exp_mmq_quantize_q8_1(src, slot, static_cast<int>(rows),
                                     static_cast<int>(w.cols), stream_) != 0) {
        AssignError(error_msg, "activation quantization failed");
        return false;
      }
      input = slot;
    }
    float* const dst = out + static_cast<std::size_t>(r0) * stride_out;
    const std::int32_t* const chunk_flags =
        flags != nullptr ? flags + r0 : nullptr;
    if ((q8 ? qwen4exp_mmq_q8_0_dense_vec_rows(
                  w.data, input, dst, static_cast<int>(n_rows),
                  static_cast<int>(rows), static_cast<int>(w.cols),
                  static_cast<int>(stride_out), row_ids, chunk_flags, stream_)
            : qwen4exp_mmq_q6_K_dense_vec_rows(
                  w.data, input, dst, static_cast<int>(n_rows),
                  static_cast<int>(rows), static_cast<int>(w.cols),
                  static_cast<int>(stride_out), row_ids, chunk_flags,
                  stream_)) != 0) {
      AssignError(error_msg, "trimmed head projection failed");
      return false;
    }
  }
  return true;
}

const std::int32_t* Executor::HeadFallbackPassRows(const float* x, float* out,
                                                   std::uint32_t rows) const {
  // The head re-read for the flagged rows through its own kernel over
  // chosen rows (HeadRows): only flagged inputs are written and, with
  // --vocab-trim-fallback-skip-scored, only the rows the compact copy did
  // not score are read. An unflagged launch returns at once.
  const auto* trim = model_->head_trim();
  const auto& full = trim->q6k ? model_->output_q6k() : model_->output();
  const std::uint32_t vocab = full.rows;
  const bool ok = trim->skip_scored
                      ? HeadRows(full, x, out, rows, vocab, trim->unscored,
                                 trim->n_unscored, head_flags_, nullptr)
                      : HeadRows(full, x, out, rows, vocab, nullptr, vocab,
                                 head_flags_, nullptr);
  return ok ? head_flags_ : nullptr;
}

const std::int32_t* Executor::HeadFallbackPass(const float* x, float* out,
                                               std::uint32_t rows) const {
  const auto& full = model_->output();
  const auto* trim = model_->head_trim();
  if (trim->rows_kernel)
    return HeadFallbackPassRows(x, out, rows);
  const std::uint32_t vocab = full.rows;
  const std::size_t row_bytes = model_->output_row_bytes();
  // The head rows the full pass reads: all of them, or (skip-scored) only
  // those the compact set does not hold, named by `list`. Index ranges are
  // over that sequence; `below` is how many of its entries are token ids under
  // the second tier's N.
  const std::int32_t* list = trim->skip_scored ? trim->unscored : nullptr;
  const std::uint32_t total = trim->skip_scored ? trim->n_unscored : vocab;
  const std::uint32_t below = trim->skip_scored
                                  ? trim->tier2_rows - trim->tier2_tail
                                  : trim->tier2_rows;
  FullHeadQuantize(x, head_flags_, full.cols, rows, head_quantized_, stream_);
  if (trim->tier2_rows == 0) {
    FullHeadRead(full.data, row_bytes, full.cols, vocab, 0, total, head_flags_,
                 rows, out, head_counters_, head_quantized_, stream_, list);
    return head_flags_;
  }
  // Second tier: the first tier2_rows token ids, then the confidence over
  // them and the compact set's tail decides which rows escalate; the
  // escalation completes those rows (the tier's values stay).
  FullHeadRead(full.data, row_bytes, full.cols, vocab, 0, below, head_flags_,
               rows, out, nullptr, head_quantized_, stream_, list);
  HeadTier2Confidence(out, vocab, head_compact_, trim->head.rows,
                      trim->tier2_tail, trim->scored, trim->tier2_rows,
                      trim->tier2_threshold, head_flags_, head_flags2_, rows,
                      stream_);
  if (head_timing_ != nullptr)
    HeadTimingStamp(head_timing_, 5, stream_);
  FullHeadRead(full.data, row_bytes, full.cols, vocab, below, total,
               head_flags2_, rows, out, head_counters_, head_quantized_,
               stream_, list);
  return head_flags2_;
}

bool Executor::ResolveDeferredHeadRows(std::uint32_t from, std::uint32_t rows,
                                       float* host_rows,
                                       std::string* error_msg) const {
  const auto* trim = model_->head_trim();
  if (trim == nullptr || head_defer_host_ == nullptr || !head_lazy_ ||
      from >= rows)
    return true;
  const std::uint32_t vocab = config().vocab_size;
  // This session's chain starts where SelectBatchLogits put it.
  const std::uint32_t first = head_first_row_;
  if (first + rows > head_last_rows_) {
    AssignError(error_msg, "deferred head rows outside the last head call");
    return false;
  }
  // Only a deferred row the loop has reached starts a pass; the other rows of
  // the chain may never be reached.
  if (head_defer_host_[first + from] == 0)
    return true;
  std::uint32_t wanted[kHeadTrimMaxRows];
  std::uint32_t count = 0;
  std::fill_n(head_flags_host_, head_last_rows_, 0);
  for (std::uint32_t j = from; j < rows; ++j) {
    if (head_defer_host_[first + j] == 0)
      continue;
    head_flags_host_[first + j] = 1;
    wanted[count++] = j;
  }
  if (count == 0)
    return true;
  const bool timed = head_timing_ != nullptr;
  if (!Check(hipMemcpyAsync(head_flags_, head_flags_host_,
                            head_last_rows_ * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "deferred head flags", error_msg))
    return false;
  if (timed)
    HeadTimingStamp(head_timing_, 3, stream_);
  const std::int32_t* final_flags =
      HeadFallbackPass(head_last_x_, head_last_out_, head_last_rows_);
  if (final_flags == nullptr) {
    AssignError(error_msg, "trimmed head: deferred full-head pass failed");
    return false;
  }
  if (timed)
    HeadTimingFinish(head_timing_, final_flags, head_last_rows_, true, stream_,
                     true, trim->tier2_rows != 0 ? head_flags_ : nullptr);
  if (head_ctr_ != nullptr)
    HeadCountFlagged(head_compact_, trim->head.rows, trim->scored, trim->ids,
                     head_last_out_, config().vocab_size, trim->inverse,
                     final_flags, head_rowinfo_, head_last_rows_, head_ctr_,
                     stream_);
  // Rows an earlier request of the batch staged for FlushDeferredRows share
  // the pinned buffer: they reach their destinations first.
  if (!deferred_rows_.empty() && !WaitDeferredRows(error_msg))
    return false;
  // The pinned staging buffer holds max_logit_rows rows. A chain of up to
  // eight rows takes one piece; a wide MTP chain downloads its deferred rows
  // in pieces of that size.
  for (std::uint32_t piece = 0; piece < count;
       piece += options_.max_logit_rows) {
    const std::uint32_t end = std::min(count, piece + options_.max_logit_rows);
    for (std::uint32_t i = piece; i < end; ++i) {
      if (!Check(hipMemcpyAsync(
                     logits_host_ + std::size_t{i - piece} * vocab,
                     head_last_out_ + std::size_t{first + wanted[i]} * vocab,
                     std::size_t{vocab} * sizeof(float), hipMemcpyDeviceToHost,
                     stream_),
                 "deferred head rows", error_msg))
        return false;
    }
    if (!Check(hipGetLastError(), "deferred head pass", error_msg) ||
        !Check(hipStreamSynchronize(stream_), "deferred head pass", error_msg))
      return false;
    for (std::uint32_t i = piece; i < end; ++i) {
      std::copy_n(logits_host_ + std::size_t{i - piece} * vocab, vocab,
                  host_rows + std::size_t{wanted[i]} * vocab);
      head_defer_host_[first + wanted[i]] = 0;
    }
  }
  return true;
}

void Executor::RecordHeadChain(std::uint32_t rows, std::uint32_t keep) const {
  if (head_rowlog_ != nullptr && rows != 0)
    HeadRowLogChain(head_rowlog_, rows, keep, stream_);
  if (head_ctr_ == nullptr || rows == 0)
    return;
  // A batched decode's head call carried every session's rows; this session's
  // chain starts where SelectBatchLogits put it.
  const std::uint32_t first = head_first_row_;
  if (first + rows > kHeadTrimMaxRows)
    return;
  HeadRecordChain(head_flags2_ != nullptr ? head_flags2_ : head_flags_,
                  head_rowinfo_, first, rows, keep, head_ctr_, stream_);
}

HeadCounterStats Executor::HeadCounterStatistics() const {
  if (head_ctr_ == nullptr)
    return {};
  unsigned long long counters[HeadCounterStats::kCounterCount]{};
  if (hipMemcpyAsync(counters, head_ctr_, sizeof(counters),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess)
    return {};
  return HeadCounterStats::FromCounters(counters);
}

HeadRowLogStats Executor::HeadRowLogStatistics() const {
  if (head_rowlog_ == nullptr)
    return {};
  unsigned long long counters[kRowLogWords]{};
  if (hipMemcpyAsync(counters, head_rowlog_, sizeof(counters),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess)
    return {};
  return HeadRowLogStats::FromCounters(counters);
}

HeadTrimStats Executor::HeadStatistics() const {
  HeadTrimStats stats;
  if (head_counters_ == nullptr)
    return stats;
  unsigned long long counters[3]{};
  if (hipMemcpyAsync(counters, head_counters_, sizeof(counters),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess)
    return stats;
  stats.rows = counters[0];
  stats.fallbacks = counters[1];
  stats.full_reads = counters[2];
  return stats;
}

HeadTimingStats Executor::HeadTimingStatistics() const {
  if (head_timing_ == nullptr)
    return {};
  unsigned long long counters[HeadTimingStats::kCounterCount]{};
  static_assert(HeadTimingStats::kCounterCount == kHeadTimingCounters);
  if (hipMemcpyAsync(counters, head_timing_, sizeof(counters),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess)
    return {};
  return HeadTimingStats::FromCounters(counters, head_ns_per_tick_);
}

bool Executor::DraftLogits(const Session& session, const float* x,
                           float* logits, bool use_sketch,
                           std::string* error_msg) const {
  const auto& prefix = model_->draft_output();
  const auto& sketch = model_->draft_sketch();
  if (use_sketch && sketch.codes != nullptr && prefix.type == GgmlType::kQ4_K &&
      prefix.format_state == nullptr) {
    // Exact logits for the rows that can hold the argmax, sketch logits for
    // the rest (DeviceModel::SetDraftVocab): the argmax is the dense head's,
    // and the confidence gate sums sketch terms for the tail (0.2% of
    // measured gate decisions differed from the dense head's).
    Q8Input q;
    if (!Quantize(x, 1, prefix.cols, &q, error_msg))
      return false;
    if (qwen4exp_mmq_q4_K_sketch_vec_preq(
            sketch.codes, sketch.scales, sketch.row_scales, prefix.data, q.data,
            logits, sketch.counters, static_cast<int>(prefix.rows),
            static_cast<int>(prefix.cols), kDraftSketchMargin, stream_) != 0) {
      AssignError(error_msg, "Q4_K draft head sketch failed");
      return false;
    }
  } else if (!Dense(prefix, x, logits, 1, error_msg)) {
    return false;
  }
  return DraftTableLogits(session, x, logits + prefix.rows, error_msg);
}

bool Executor::DraftSketchLogits(const float* x, std::uint32_t rows,
                                 float* logits, bool* sketched,
                                 std::string* error_msg) const {
  *sketched = false;
  const auto& prefix = model_->draft_output();
  const auto& sketch = model_->draft_sketch();
  if (sketch.codes == nullptr || prefix.type != GgmlType::kQ4_K ||
      prefix.format_state != nullptr || prefix.cols != 2048 || rows == 0 ||
      rows + 2 >
          static_cast<std::uint32_t>(qwen4exp_mmq_q4_K_sketch_counters()))
    return true;
  Q8Input q;
  if (!Quantize(x, rows, prefix.cols, &q, error_msg))
    return false;
  if (qwen4exp_mmq_q4_K_sketch_rows_preq(
          sketch.codes, sketch.scales, sketch.row_scales, prefix.data, q.data,
          logits, sketch.counters, static_cast<int>(prefix.rows),
          static_cast<int>(rows), static_cast<int>(prefix.cols),
          static_cast<int>(prefix.rows), kDraftSketchMargin, stream_) != 0) {
    AssignError(error_msg, "Q4_K draft head sketch failed");
    return false;
  }
  *sketched = true;
  return true;
}

bool Executor::EnsureRollback(Session& session, std::uint32_t depth,
                              std::string* error_msg) const {
  if (depth <= session.rollback_depth_)
    return true;
  if (!RollbackDepthAllowed(depth, options_.max_verify, session.spec_tokens_)) {
    AssignError(error_msg, "invalid rollback allocation depth");
    return false;
  }
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t linear =
      c.num_layers - c.num_layers / c.full_attention_interval;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  session.rollback_allocations_.reserve(depth);
  session.ngram_snapshots_.resize(depth);
  for (auto row = session.rollback_depth_; row < depth; ++row) {
    const auto state =
        GdnRollbackRowFloats(row, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
    const auto bytes = (linear * (conv + state) + ple) * sizeof(float);
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, bytes), "rollback allocation",
               error_msg))
      return false;
    session.rollback_allocations_.push_back(allocation);
    session.rollback_bytes_ += bytes;
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      session.linear_[il].conv_snapshots.rows[row] = next;
      next += conv;
      session.linear_[il].state_snapshots.rows[row] = next;
      next += state;
    }
    if (ple != 0) {
      session.ple_snapshots_.rows[row] = next;
    }
    session.rollback_depth_ = row + 1;
  }
  return UploadRollbackTable(session, error_msg);
}

bool Executor::AllocateGdnRing(Session& session, std::string* error_msg) const {
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t ring =
      kGdnChainSlots *
      GdnRollbackRowFloats(1, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  std::size_t layers = 0;
  for (const auto& l : session.linear_)
    layers += l.state != nullptr ? 1 : 0;
  float* allocation = nullptr;
  if (!Check(hip::AllocateDevice(&allocation, layers * ring * sizeof(float)),
             "recurrent chain allocation", error_msg))
    return false;
  session.ring_allocation_ = allocation;
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    l.ring = allocation;
    allocation += ring;
  }
  return true;
}

bool Executor::UploadRollbackTable(Session& session,
                                   std::string* error_msg) const {
  // The rows' addresses for GdnPending, which captured graphs read at run
  // time: a graph recorded before these rows existed still finds them.
  const auto& c = config();
  if (session.rollback_table_ == nullptr &&
      !Check(hip::AllocateDevice(
                 &session.rollback_table_,
                 2 * std::size_t{c.num_layers} * sizeof(RollbackRows)),
             "rollback table", error_msg))
    return false;
  std::vector<RollbackRows> table(2 * std::size_t{c.num_layers});
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    table[il] = session.linear_[il].state_snapshots;
    table[c.num_layers + il] = session.linear_[il].conv_snapshots;
  }
  return Check(hipMemcpyAsync(session.rollback_table_, table.data(),
                              table.size() * sizeof(RollbackRows),
                              hipMemcpyHostToDevice, stream_),
               "rollback table", error_msg) &&
         Check(hipStreamSynchronize(stream_), "rollback table", error_msg);
}

std::size_t Executor::WideSegmentFloats() const {
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t full =
      GdnRollbackRowFloats(0, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  std::size_t floats = ple * (kRows + 1);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (!c.IsLinearLayer(il))
      continue;
    floats += conv * (kRows + 1) + full;
    for (std::uint32_t row = 0; row < kRows; ++row)
      floats +=
          GdnRollbackRowFloats(row, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  }
  return floats;
}

bool Executor::EnsureWideSegments(std::uint32_t segments,
                                  std::string* error_msg) const {
  if (wide_controls_ == nullptr &&
      !Check(hip::AllocateDevice(&wide_controls_, std::size_t{kWideRows / 8} *
                                                      sizeof(Session::Control)),
             "wide verification controls", error_msg))
    return false;
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t full =
      GdnRollbackRowFloats(0, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  constexpr std::uint32_t kRows =
      static_cast<std::uint32_t>(sizeof(RollbackRows::rows) / sizeof(float*));
  while (wide_segments_.size() < segments) {
    const std::size_t floats = WideSegmentFloats();
    float* allocation = nullptr;
    if (!Check(hip::AllocateDevice(&allocation, floats * sizeof(float)),
               "wide rollback allocation", error_msg))
      return false;
    wide_allocations_.push_back(allocation);
    WideSegment seg;
    seg.conv.resize(c.num_layers);
    seg.state.resize(c.num_layers);
    seg.conv_start.resize(c.num_layers, nullptr);
    seg.state_start.resize(c.num_layers, nullptr);
    auto* next = allocation;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!c.IsLinearLayer(il))
        continue;
      seg.conv_start[il] = next;
      next += conv;
      seg.state_start[il] = next;
      next += full;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.conv[il].rows[row] = next;
        next += conv;
        seg.state[il].rows[row] = next;
        next +=
            GdnRollbackRowFloats(row, heads.ssm_k, heads.ssm_v, heads.ssm_dim);
      }
    }
    if (ple != 0) {
      seg.ple_start = next;
      next += ple;
      for (std::uint32_t row = 0; row < kRows; ++row) {
        seg.ple.rows[row] = next;
        next += ple;
      }
    }
    wide_segments_.push_back(std::move(seg));
  }
  return true;
}

bool Executor::EnsureKv(Session& session, std::uint32_t trunk_end,
                        std::uint32_t mtp_end, std::string* error) const {
  const auto ensure = [&](const auto& regions, std::size_t end) {
    for (const auto& region : regions) {
      if (!region->Ensure(end + kKvTileRows, error))
        return false;
      region->MapAhead(end + kKvAheadRows);
    }
    return true;
  };
  // Pooled keys stay backed whole; a restore can leave pages to map again.
  const auto whole = [&](const auto& regions) {
    return std::ranges::all_of(regions, [&](const auto& region) {
      return region->Ensure(region->shape().rows, error);
    });
  };
  return ensure(session.kv_regions_, trunk_end) &&
         ensure(session.mtp_kv_regions_, mtp_end) &&
         whole(session.pooled_regions_) && whole(session.mtp_pooled_regions_);
}

void Executor::MapKvAhead(Session& session, std::uint32_t trunk_end,
                          std::uint32_t mtp_end) const {
  for (const auto& region : session.kv_regions_)
    region->MapAhead(trunk_end + kKvAheadRows);
  for (const auto& region : session.mtp_kv_regions_)
    region->MapAhead(mtp_end + kKvAheadRows);
}

bool Executor::UnshareKv(Session& session, bool draft, std::uint32_t first,
                         std::uint32_t end, std::uint32_t kept,
                         std::uint32_t first_block, std::uint32_t end_block,
                         std::uint32_t kept_block, std::string* error) const {
  for (const auto& region :
       draft ? session.mtp_kv_regions_ : session.kv_regions_)
    if (!region->PrepareWrite(first, end, kept, error))
      return false;
  for (const auto& region :
       draft ? session.mtp_pooled_regions_ : session.pooled_regions_)
    if (!region->PrepareWrite(first_block, end_block, kept_block, error))
      return false;
  // Replaced pages reach the device, and get their copies, only now: one
  // barrier for every buffer. Two atomic reads when nothing was replaced.
  const auto& regions = draft ? session.mtp_kv_regions_ : session.kv_regions_;
  return regions.empty() || regions.front()->SettleRemaps(error);
}

Executor::SessionStateLayout Executor::DeclareSessionState(
    core::SessionMode mode, std::uint32_t max_context) const {
  const Config& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  SessionStateLayout layout(kKvTileRows);
  auto& state = layout.state;
  const std::size_t kv_row = heads.AttentionKvDim() * sizeof(__half);
  const std::size_t index_bytes =
      std::size_t{IndexerCapacity(c, options_.max_batch, max_context)} *
      c.indexer_head_dim * sizeof(float);
  // Every pass pools the blocks it completes, so only an incomplete block
  // precedes the current batch in the raw ring (index_k); completed block
  // keys stay in block_k, one row per compressed block. The ring keeps room
  // for an older snapshot's pre-budget backlog (Executor::PoolBacklog).
  const gufo::mem::RegionShape pooled{
      .row_bytes = c.indexer_head_dim * sizeof(__half),
      .rows = std::size_t{max_context} / c.compress_ratio + 1};
  const auto attention = [&](std::size_t row_bytes) {
    SessionStateLayout::Layer ids;
    ids.k = state.Context({.row_bytes = row_bytes, .rows = max_context});
    ids.v = state.Context({.row_bytes = row_bytes, .rows = max_context});
    ids.index_k = state.Fixed(index_bytes);
    ids.block_k = state.Whole(pooled);
    return ids;
  };
  layout.layers.resize(c.num_layers);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    auto& ids = layout.layers[il];
    if (c.IsLinearLayer(il)) {
      ids.conv = state.Fixed(std::size_t{c.ssm_conv_kernel - 1} *
                             heads.SsmConvChannels() * sizeof(float));
      ids.state = state.Fixed(std::size_t{heads.ssm_v} * heads.ssm_dim *
                              heads.ssm_dim * sizeof(float));
    } else {
      ids = attention(kv_row);
    }
  }
  if (c.ple_layer >= 0)
    layout.ple_history = state.Fixed(std::size_t{c.PleConvHistory()} *
                                     c.HcDim() * sizeof(float));
  layout.control = state.Fixed(sizeof(Session::Control));
  if (options_.text_lora)
    layout.lora_scratch = state.Fixed(hip::kLoraScratchBytes);
  if (mode == core::SessionMode::kSpeculative) {
    // Wide copy verification keeps every verified trunk hidden row for the
    // draft catch-up (target_hidden); h is the draft block's own row.
    layout.mtp_target_hidden = state.Fixed(
        std::size_t{std::max(options_.max_speculative, max_copy_rows())} *
        c.HcDim() * sizeof(float));
    layout.mtp =
        attention(model_->draft_heads().AttentionKvDim() * sizeof(__half));
    layout.mtp_h = state.Fixed(std::size_t{c.HcDim()} * sizeof(float));
    if (!model_->draft_output().empty()) {
      layout.mtp_draft_rows = state.Fixed(
          std::size_t{model_->draft_table_rows()} * model_->output_row_bytes() +
          4096);
      layout.mtp_draft_ids = state.Fixed(
          std::size_t{model_->draft_table_capacity()} * sizeof(std::int32_t));
    }
  }
  return layout;
}

std::size_t Executor::RollbackBytes(std::uint32_t depth) const noexcept {
  if (depth == 0)
    return 0;
  const auto& c = config();
  const MixerHeads& heads = model_->trunk_heads();
  const std::size_t attention = c.num_layers / c.full_attention_interval;
  const std::size_t linear = c.num_layers - attention;
  const std::size_t conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const std::size_t state =
      std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  const std::size_t ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const std::size_t rollback_state =
      state + (depth - 1) * GdnRollbackRowFloats(1, heads.ssm_k, heads.ssm_v,
                                                 heads.ssm_dim);
  return ((linear * conv + ple) * depth + linear * rollback_state) *
         sizeof(float);
}

std::size_t Executor::DemandMappedBytes(core::SessionMode mode,
                                        std::uint32_t max_context) const {
  if (!gufo::mem::DemandMapped())
    return 0;
  return DeclareSessionState(mode, max_context)
      .state.ContextBytes(gufo::mem::StateBytes::kPages);
}

std::size_t Executor::SessionBytes(core::SessionMode mode,
                                   std::uint32_t max_context,
                                   std::uint32_t rollback_depth) const {
  const auto count = gufo::mem::DemandMapped() ? gufo::mem::StateBytes::kPages
                                               : gufo::mem::StateBytes::kSize;
  return DeclareSessionState(mode, max_context).state.Bytes(count) +
         RollbackBytes(rollback_depth);
}

std::size_t Executor::DeferredScratchBytes() const {
  const auto& c = config();
  const auto& heads = model_->trunk_heads();
  std::size_t bytes = batch_logits_ == nullptr
                          ? std::size_t{8} *
                                std::min(8U, options_.max_speculative) *
                                c.vocab_size * sizeof(float)
                          : 0;
  const auto linear = c.num_layers - c.num_layers / c.full_attention_interval;
  const auto conv =
      std::size_t{c.ssm_conv_kernel - 1} * heads.SsmConvChannels();
  const auto state = std::size_t{heads.ssm_v} * heads.ssm_dim * heads.ssm_dim;
  const auto ple =
      c.ple_layer >= 0 ? std::size_t{c.PleConvHistory()} * c.HcDim() : 0;
  const auto mutable_bytes = (linear * (conv + state) + ple) * sizeof(float);
  // Slot 0 holds a pass's first in-pass checkpoint. A pass with more takes
  // the others only while it runs (ReleasePassCheckpointStorage).
  if (!checkpoint_storage_[0]) {
    bytes +=
        mutable_bytes + (has_mtp() ? std::size_t{options_.max_speculative} *
                                         c.HcDim() * sizeof(float)
                                   : 0);
  }
  // Rollback rows of a wide copy verification's later segments.
  const std::size_t wide_segments = max_copy_rows() / 8;
  if (wide_segments > 1 + wide_segments_.size())
    bytes += (wide_segments - 1 - wide_segments_.size()) * WideSegmentFloats() *
             sizeof(float);
  // Committed spare blocks for captures, whether or not they exist yet.
  return bytes + SnapshotAllocator::SpareBytes(mutable_bytes);
}

const void* Executor::ReadyQ8(const float* x, std::uint32_t n_tokens,
                              std::uint32_t k) const {
  for (const ReadyRows* r : {&xn_q8_ready_, &mixed_q8_ready_}) {
    if (r->src != nullptr && r->src == x && r->n == n_tokens && r->k == k) {
      return r->data;
    }
  }
  return nullptr;
}

void Executor::DropReadyQ8() const {
  xn_q8_ready_ = {};
  mixed_q8_ready_ = {};
  pending_combine_ = {};  // a cancelled pass may have left one
}

bool Executor::Quantize(const float* x, std::uint32_t n_tokens, std::uint32_t k,
                        Q8Input* q, std::string* error_msg) const {
  q->x = x;
  q->data = nullptr;
  q->n = n_tokens;
  q->k = k;
  if (MatrixRows(n_tokens)) {
    return true;  // the tiled path quantizes per call
  }
  if (const void* ready = ReadyQ8(x, n_tokens, k)) {
    q->data = ready;
    return true;
  }
  // Two slots alternate, so an input stays valid across one other
  // quantization; captured graphs replay the same alternation.
  void* slot = s_.x_q8[q8_slot_];
  q8_slot_ ^= 1u;
  if (qwen4exp_mmq_quantize_q8_1(x, slot, static_cast<int>(n_tokens),
                                 static_cast<int>(k), stream_) != 0) {
    AssignError(error_msg, "activation quantization failed");
    return false;
  }
  q->data = slot;
  return true;
}

float Executor::YarnLevelFor(std::size_t end_position) const noexcept {
  return dynamic_yarn_
             ? DynamicYarnLevel(end_position, yarn_max_.original_context,
                                yarn_max_.factor)
             : 1.0F;
}

std::size_t Executor::YarnLevelRows(std::size_t end,
                                    std::size_t cap) const noexcept {
  return dynamic_yarn_
             ? DynamicYarnLevelRows(end, cap, yarn_max_.original_context,
                                    yarn_max_.factor)
             : cap;
}

bool Executor::SetYarnFactor(Session& s, float factor, std::string* error_msg) {
  if (!dynamic_yarn_ || factor == s.yarn_factor_) {
    return true;
  }
  const Config& c = config();
  YarnRope to{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    to = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  const YarnRope from = s.yarn_rope_;
  // Re-rotation rewrites rows that readers may still hold: retained snapshots
  // and the rows the cache borrowed or is copying out.
  s.PreserveSnapshots(0, 0);
  if (s.continuation_hooks_) {
    s.continuation_hooks_->BeforeRewrite(false, 0, s.position_, 0, s.blocks_);
    s.continuation_hooks_->BeforeRewrite(true, 0, s.mtp_.position, 0,
                                         s.mtp_.blocks);
  }
  // A prefill checkpoint over these rows is consumed before the next
  // forward, which this precedes.
  for (auto& a : s.attention_) {
    if (a.k_cache != nullptr && s.position_ != 0)
      RerotateKeys(a.k_cache, a.k_cache, 0, s.position_,
                   model_->trunk_heads().attn_kv, c.head_dim, c.rotary_dim, 1,
                   c.rope_theta, a.rope, from, to, stream_);
    if (a.block_k != nullptr && s.blocks_ != 0 && c.compress_ratio != 0)
      RerotateKeys(a.block_k, a.block_k, 0, s.blocks_, 1, c.indexer_head_dim,
                   c.rotary_dim, c.compress_ratio, c.rope_theta, a.rope, from,
                   to, stream_);
  }
  const auto* mtp_rope = s.vision_input_.rope();
  if (s.mtp_.k_cache != nullptr && s.mtp_.position != 0)
    RerotateKeys(s.mtp_.k_cache, s.mtp_.k_cache, 0, s.mtp_.position,
                 model_->draft_heads().attn_kv, c.head_dim, c.rotary_dim, 1,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (s.mtp_.block_k != nullptr && s.mtp_.blocks != 0 && c.compress_ratio != 0)
    RerotateKeys(s.mtp_.block_k, s.mtp_.block_k, 0, s.mtp_.blocks, 1,
                 c.indexer_head_dim, c.rotary_dim, c.compress_ratio,
                 c.rope_theta, mtp_rope, from, to, stream_);
  if (hipStreamSynchronize(stream_) != hipSuccess ||
      hipGetLastError() != hipSuccess) {
    AssignError(error_msg, "dynamic YaRN re-rotation failed");
    return false;
  }
  // Captured decode graphs carry the old constants by value.
  for (auto& [key, exec] : s.graphs_)
    (void)hipGraphExecDestroy(exec);
  s.graphs_.clear();
  s.yarn_factor_ = factor;
  s.yarn_rope_ = to;
  UseYarn(s);
  return true;
}

void Executor::CopyNativeKeys(const Session& s, const __half* rows,
                              std::uint32_t first, std::uint32_t count,
                              bool pooled, const qwen::vision::DeviceRope* rope,
                              __half* destination, hipStream_t stream,
                              bool draft) const {
  const Config& c = config();
  const auto heads = pooled  ? 1U
                     : draft ? model_->draft_heads().attn_kv
                             : model_->trunk_heads().attn_kv;
  const auto dim = pooled ? c.indexer_head_dim : c.head_dim;
  RerotateKeys(rows + std::size_t{first} * heads * dim, destination, first,
               count, heads, dim, c.rotary_dim, pooled ? c.compress_ratio : 1,
               c.rope_theta, rope, s.yarn_rope_, YarnRope{}, stream);
}

void Executor::AdoptYarnFactor(Session& s, float factor) {
  if (!dynamic_yarn_)
    return;
  const Config& c = config();
  YarnRope rope{};
  if (factor != 1.0F) {
    RopeScaling scaling = yarn_max_;
    scaling.factor = factor;
    rope = MakeYarnRope(scaling, c.rotary_dim, c.rope_theta);
  }
  if (factor != s.yarn_factor_) {
    for (auto& [key, exec] : s.graphs_)
      (void)hipGraphExecDestroy(exec);
    s.graphs_.clear();
  }
  s.yarn_factor_ = factor;
  s.yarn_rope_ = rope;
  UseYarn(s);
}

}  // namespace gufo::models::qwen4exp::rocm
