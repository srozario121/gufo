# PORT_CHECKS: item 96 T5, fork patches on v0.39.0 (branch ai-sdlc/v0.39.0-port)

Nothing below has run. Every command is for later, outside any timed window, on the
user's go. Working file: drop it before any PR.

Run from `~/Documents/external/gufo_fork-port039`. Keep CPU work light
(`nice -n 10 taskset -c 2-5`, `-j2`, memory cap; see memory notes), one gate at a time.

## 0. Stage before any Nix build (flakes see tracked files only)

```sh
git status --short   # must be clean; every port file is committed
```

## 1. Format and generated infrastructure (host, no GPU)

```sh
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# on drift: add --fix, review, commit "style(...): clang-format the v0.39 port", rerun
python3 tools/ci/generate-infrastructure.py --check
# cmake/Checks.cmake was hand-merged (mtp_depth, decode_switches); on drift:
python3 tools/ci/generate-infrastructure.py --write && git diff cmake/Checks.cmake
```

## 2. CPU build and tests

```sh
# GUFO_BUILD_TOOLS: cpu-test leaves it off, and the replay (section 3) needs it.
nix develop -c cmake --preset cpu-test -DGUFO_BUILD_TOOLS=ON
nix develop -c cmake --build --preset cpu-test --parallel 2 --target \
  cache_retention_test cache_prefix_index_test component_text_cache_test \
  text_generation_scheduler_test text_model_runner_test cache_retention_replay \
  qwen_draft_vocab_test qwen38_flash_next_mtp_depth_test \
  qwen38_flash_next_decode_switches_test qwen38_flash_next_continuation_layout_test \
  qwen38_flash_next_continuation_identity_test qwen38_flash_next_runner_options_test
nix develop -c ctest --preset cpu-test --output-on-failure -R \
  '^(cache_retention_test|cache_prefix_index_test|component_text_cache_test|text_generation_scheduler_test|text_model_runner_test|qwen_draft_vocab_test|qwen38_flash_next\.(mtp_depth|decode_switches|continuation_layout|runner_options)|qwen38_flash_next_continuation_identity_test)$'
# serve CLI (--draft-tokens now honoured for flash-next-q4):
nix develop -c ctest --preset cpu-test --output-on-failure -R '^(serve_cli_test|gufo_help)$'
```

What to look for:
- `cache_retention_test`: the ported `LastCopyOutlivesOtherCoveredRecords`,
  `RotatingLongPromptsKeepTheirLastCopies`, `OwnGridPointsGoBeforeAnotherLastCopy`,
  `RotatingLongPromptsKeepTheirLastCopiesInTheServersPool`, plus every upstream case
  (#1288, #1290, #1479 `supersedes_prefixes`), all unchanged.
- `component_text_cache_test`: `EditBoundariesSurviveActualBackingPressure` and the new
  acquire-line assertion (`remapped_bytes=0 checkpoint=0 selection_reason=`).
- `continuation_identity`/`continuation_layout`: fixtures changed for
  `kSnapshotPayloadVersion` 21 and `kContinuationMetadataBytes` 224 (depth 14). If the
  identity fixtures differ, regenerate them the way the test file says, and check the diff
  is only those two values.
- `pr` preset (hosted contract suite): `nix develop -c cmake --build --preset pr`.

## 3. Cache replay (94.18/94.19 on v0.39), CPU

Inputs: `~/.cache/9419-val/traces/{c3,c4,c5,c4a}.txt`; analyzer `~/.cache/9419-val/analyze.py`.
Arms: candidate = HEAD; 94.18-only = `3fb56a02`; stock = `3fb56a02` with v0.39.0's
`src/runtime/cache/retention.{cpp,hpp}` checked out (scratch worktree, not committed).

```sh
B=build/cpu-test/tests/runtime/cache/cache_retention_replay
for n in c3 c4 c5 c4a; do
  $B /tmp/port-pool-$n.csv --server-pool < ~/.cache/9419-val/traces/$n.txt > /tmp/port-pool-$n.json
  p=${n%a}; p=${p#c}; python3 -I ~/.cache/9419-val/analyze.py $p 3 /tmp/port-pool-$n.csv port_pool_$n
done
$B /tmp/port-bare-c4.csv < ~/.cache/9419-val/traces/c4.txt > /tmp/port-bare-c4.json
```

Pass, as on v0.34 (94.19 T1): candidate c4 at B KEEPS (0/12 warm below 33,952), c3 keeps,
c5 and c4a lose; the 94.18-only arm LOSES c4. If the stock arm already KEEPS c4, upstream
fixed the fault some other way: drop 39c0d455 and bf3a8ee9 and report it. The output now
also writes `<log>.requests.csv` and `prefill_tokens` (upstream #1479's cost columns).

## 4. GPU checks (gpu-test, RelWithDebInfo with assertions)

```sh
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --parallel 4 --target \
  qwen38_flash_next_wide_verification_test qwen38_flash_next_projection_ops_test \
  qwen38_flash_next_hc_mix_ops_test qwen38_flash_next_routed_wmma_ops_test \
  qwen38_flash_next_mtp_ops_test qwen38_flash_next_session_test \
  qwen38_flash_next_snapshot_test qwen38_flash_next_continuation_adapter_test \
  qwen38_flash_next_decode_switch_session_test qwen38_flash_next_depth_session_test
# kernel/executor tests (no model files):
nix develop -c ctest --preset gpu-full --output-on-failure -R \
  '^qwen38_flash_next\.(wide_verification|decode_graph|projection_ops|hc_mix_ops|routed_wmma_ops|mtp_ops)$'
# model tests (QWEN38_FLASH_NEXT_MODEL / QWEN38_FLASH_NEXT_MTP_MODEL set; a 77 skip is not a pass):
nix develop -c ctest --preset gpu-full --output-on-failure -R \
  '^qwen38_flash_next\.(decode_switch_session|in_pass_checkpoints|layered_prefill|stage_seam)$'
build/gpu-test/tests/models/qwen38_flash_next/qwen38_flash_next_depth_session_test \
  --model "$QWEN38_FLASH_NEXT_MODEL" --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" \
  --record /tmp/port-depth.jsonl   # limit 7 must be exact; 8..14 is the diagnostic
```

What to look for:
- `wide_verification` and `decode_graph`: `RequireNonBlockingStreams` (stream_, side_stream_,
  prefetch_stream_) passes; eager and replay results unchanged.
- `projection_ops`: the new 9..16-row widths on upstream's routes (6144x2560, 640x2560,
  96x2560 gated, 640x2560 gated) match the one-row kernel bit for bit. A failure means
  upstream's 9-16-row projections are not exact, which blocks the one-pass wide16 work.
- `hc_mix_ops`: 9..16 rows of the separate mixer kernels against eight-row + remainder
  fused launches.
- `routed_wmma_ops`: Q4_K gated grouping at 9..16 rows.
- stderr startup lines: `[decode-switches] ...` (wide16 reported but inert on this branch)
  and `[mtp-depth] max_copy_rows=... draft_limit=...`.

Not applicable on this branch (patch 4 blocked):
`qwen38_flash_next.head_trim`, `head_trim_ops`, `lazy_head_after_batch` (94.22, e5e53047),
`wide_verification_wide16_off`.

## 5. Production build and smoke test (before any gate window)

```sh
nix build                       # stage first (section 0)
./result/bin/gufo diagnose
# serve smoke at the served render minus the trim keys, plus --draft-tokens 7 and 14:
#   check the [mtp-depth] line, and that --draft-tokens 15 is refused at load.
```

Then T6's gate (G1, G2N, G4, G5, GW) runs on the candidate, under a lease, not from here.
