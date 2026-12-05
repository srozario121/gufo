# PORT_CHECKS: gufo_mtp item 97, the fork's 46 patches on v0.40.0 (branch ai-sdlc/v0.40.0-port)

Nothing below has run: the port was written offline with no compiler, CMake,
Nix, CTest, cargo or GPU, while other sessions held the box. Only
`tools/ci/generate-infrastructure.py --write` (pure Python, to regenerate
cmake/Checks.cmake after each manifest conflict) and one `--check` ran.
Every command is for later, on the user's go ("box quiet: checks now"), one
gate at a time. Working file: drop it before any PR. It replaces the v0.39
PORT_CHECKS.md and HARD_PORT_CHECKS.md.

Run from `~/Documents/external/gufo_fork-port040`. Keep CPU work light and
pinned (`nice -n 10 taskset -c 2-5`, `--parallel 2`, a MemoryMax cap; see the
memory notes), and check peers first.

## 0. Stage (flakes see tracked files only)

```sh
git status --short   # must be clean; every port file is committed
```

## 1. Format, generated files, Rust (host, no GPU)

```sh
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# on drift: --fix, review, commit "style(qwen38_flash_next): clang-format the v0.40 port"
python3 tools/ci/generate-infrastructure.py --check
python3 tools/ci/check-source-layout.py
cargo fmt --check --manifest-path src/cli/dispatch/Cargo.toml
cargo fmt --check --manifest-path src/protocol/chat_response/Cargo.toml
cargo test --manifest-path src/cli/dispatch/Cargo.toml        # serve llm draft_tokens field
cargo test --manifest-path src/protocol/chat_response/Cargo.toml  # runner_counters_json
```

Look for: the ext API check counting `include/gufo/ext/changes/0.3/text-runner-step-counters.md`
(the PR needs the `ext-api` label); `GufoCliServeLlm` in `src/cli/dispatch/include/gufo/cli.h`
and `src/cli/dispatch/src/serve/text.rs` in the same field order (`draft_tokens` after
`prefill_chunk_given`).

## 2. CPU build and tests (incl. the cache replay)

```sh
nix develop -c cmake --preset cpu-test -DGUFO_BUILD_TOOLS=ON
nix develop -c cmake --build --preset cpu-test --parallel 2 --target \
  gufo cache_retention_test cache_prefix_index_test component_text_cache_test \
  cache_tiered_test cache_disk_test text_generation_scheduler_test text_model_runner_test \
  cache_retention_replay openai_chat_test qwen_draft_vocab_test \
  qwen38_flash_next_mtp_depth_test qwen38_flash_next_decode_switches_test \
  qwen38_flash_next_head_trim_test qwen38_flash_next_runner_options_test \
  qwen38_flash_next_mtp_sampling_test qwen38_flash_next_dflash2_policy_test \
  qwen38_flash_next_prompt_lookup_test qwen38_flash_next_continuation_layout_test \
  qwen38_flash_next_continuation_identity_test
nix develop -c ctest --preset cpu-test --output-on-failure -R \
  '^(cache_retention_test|cache_prefix_index_test|component_text_cache_test|cache_tiered_test|cache_disk_test|text_generation_scheduler_test|text_model_runner_test|openai_chat_test|qwen_draft_vocab_test|qwen38_flash_next\.(mtp_depth|decode_switches|head_trim|runner_options|mtp_sampling|dflash2_policy|prompt_lookup|continuation_layout)|qwen38_flash_next_continuation_identity_test|serve_cli_test|cli_parity_test|gufo_help)$'
nix develop -c cmake --build --preset pr      # hosted contract suite
```

Look for:
- `cli_parity_test`: `serve-llm.help.txt` now carries the fork's `--draft-tokens` help.
- `cache_tiered_test`: upstream's #1605/#1576/#1593 cases pass beside 94.18/94.19.
- `continuation_identity`: fixtures carry `kSnapshotPayloadVersion` 21 and
  `kContinuationMetadataBytes` 224 (depth 14). v0.40 adds the DFlash2 mode tag (2) to the
  identity but leaves the MTP tag at 1. If a fixture differs, regenerate it as the test
  says and check that only those values move.
- `mtp_sampling`: upstream's block verification (exact enumeration), now also the MTP
  sampled path the lazy head resolves rows inside.
- `openai_chat_test` (`TestCachedPrefillMetrics`): the `head_trim_*` usage and `/metrics`
  counters, as in item 96.

Cache replay (94.18/94.19 on v0.40; #1605 changes only the disk tier):

```sh
B=build/cpu-test/tests/runtime/cache/cache_retention_replay
for n in c3 c4 c5 c4a; do
  $B /tmp/p040-pool-$n.csv --server-pool < ~/.cache/9419-val/traces/$n.txt > /tmp/p040-pool-$n.json
  p=${n%a}; p=${p#c}; python3 -I ~/.cache/9419-val/analyze.py $p 3 /tmp/p040-pool-$n.csv p040_pool_$n
done
$B /tmp/p040-bare-c4.csv < ~/.cache/9419-val/traces/c4.txt > /tmp/p040-bare-c4.json
```

Pass as on v0.39: candidate c4 KEEPS (0/12 warm below 33,952), c3 keeps, c5 and c4a lose.
If a scratch arm with v0.40.0's `src/runtime/cache/retention.{cpp,hpp}` already keeps c4,
report it (upstream fixed the fault another way). Small files only: /tmp is RAM.

## 3. GPU tests (gpu-test, RelWithDebInfo with assertions)

```sh
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --parallel 4 --target \
  qwen38_flash_next_head_trim_ops_test qwen38_flash_next_wide_verification_test \
  qwen38_flash_next_projection_ops_test qwen38_flash_next_hc_mix_ops_test \
  qwen38_flash_next_routed_wmma_ops_test qwen38_flash_next_mtp_ops_test \
  qwen38_flash_next_dflash2_ops_test qwen38_flash_next_session_test \
  qwen38_flash_next_snapshot_test qwen38_flash_next_continuation_adapter_test \
  qwen38_flash_next_decode_switch_session_test qwen38_flash_next_depth_session_test
# kernel/executor tests, synthetic fixtures (no model files):
nix develop -c ctest --preset gpu-full --output-on-failure -R \
  '^qwen38_flash_next\.(head_trim_ops|lazy_head_after_batch|wide_verification|wide_verification_wide16_off|decode_graph|invalid_expert_routing|projection_ops|hc_mix_ops|routed_wmma_ops|mtp_ops|dflash2_ops)$'
```

Look for:
- `wide_verification`: `RequireNonBlockingStreams` passes (stream_, side_stream_,
  prefetch_stream_; v0.40's beside_stream_ is non-blocking upstream); every
  `wide16 prompt=... rows=9..16 keep=...` line reads `exact` three times.
- `invalid_expert_routing` (#1596 upstream) and `lazy_head_after_batch` (94.22,
  `rows deferred, resolved rows exact`) both run from the same binary.
- `dflash2_ops`: upstream's drafter kernels, unchanged by the port.

Positive control for 94.22 (G4's crash control): `ai-sdlc/v0.40.0-port-nofix` is this
branch plus one revert of the head_first_row_ fix. Build it in its own scratch worktree
and build dir; `lazy_head_after_batch` must FAIL there:

```sh
git worktree add ~/Documents/external/gufo_fork-port040-nofix ai-sdlc/v0.40.0-port-nofix
cd ~/Documents/external/gufo_fork-port040-nofix
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --parallel 4 --target qwen38_flash_next_wide_verification_test
nix develop -c ctest --preset gpu-full --output-on-failure -R '^qwen38_flash_next\.lazy_head_after_batch$'  # must fail
```

Model tests (QWEN38_FLASH_NEXT_MODEL, QWEN38_FLASH_NEXT_MTP_MODEL and, for DFlash2,
QWEN38_FLASH_NEXT_DFLASH_MODEL = the 0.36 GB Q4_K_M drafter, sha256 `2f174e59…`, after
the user approves its download; a 77 skip is not a pass). IDS is the served trim set file:

```sh
nix develop -c ctest --preset gpu-full --output-on-failure -R \
  '^qwen38_flash_next\.(decode_switch_session|in_pass_checkpoints|layered_prefill|stage_seam|dflash2_peer_graph_capture)$'
B=build/gpu-test/tests/models/qwen38_flash_next
# session_test has no CTest entry: run it whole (block verification, batch, cache, lookup)
$B/qwen38_flash_next_session_test --model "$QWEN38_FLASH_NEXT_MODEL" --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL"
$B/qwen38_flash_next_decode_switch_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --vocab-trim-set IDS
GUFO_DISABLE_WIDE16=1 $B/qwen38_flash_next_decode_switch_session_test \
  --model "$QWEN38_FLASH_NEXT_MODEL" --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --vocab-trim-set IDS
# depth_session: limit 7 must be exact, 8..14 is the MTP diagnostic
$B/qwen38_flash_next_depth_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --record /tmp/p040-depth.jsonl
$B/qwen38_flash_next_depth_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --vocab-trim-set IDS --record /tmp/p040-depth-trim.jsonl
# DFlash2 (new): limit 7 exact (greedy, greedy with penalties, seeded replay); 8..14 "refused"
$B/qwen38_flash_next_depth_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --dflash-model "$QWEN38_FLASH_NEXT_DFLASH_MODEL" --record /tmp/p040-depth-d2.jsonl
$B/qwen38_flash_next_depth_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --dflash-model "$QWEN38_FLASH_NEXT_DFLASH_MODEL" --vocab-trim-set IDS --record /tmp/p040-depth-d2-trim.jsonl
```

## 4. Production build and serve smoke (before any gate window)

```sh
nix build && ./result/bin/gufo diagnose
# M: the served render on the port
./result/bin/gufo serve --sessions 4 llm --model FN.gguf --context ... --speculative mtp \
  --mtp-model MTP.gguf --draft-tokens 14 --vocab-trim-set IDS \
  --vocab-trim-fallback-threshold 0.25 --vocab-trim-discard-aware \
  --vocab-trim-fallback-skip-scored --cache-ram-bytes 7500000000
# D: the same, --speculative dflash2 --dflash-model D2.gguf, no --draft-tokens
```

Check at startup: M logs `event=draft_tokens ... value=14`, `[mtp-depth] ... draft_limit=14`,
`[head-trim] ...`, `[decode-switches] ... GUFO_DISABLE_WIDE16=0`, and the load line
`speculative=mtp draft_limit=14`; D logs `speculative=dflash2 draft_limit=7` and
`[head-trim]` with the trim set. Then one chat completion each (`usage.gufo` carries the
`head_trim_*` counters), and `GET /metrics`.
Negatives (each must exit non-zero before serving):
- `--speculative dflash2 --dflash-model D2.gguf --draft-tokens 8` (refused: above 7);
- `--speculative mtp --draft-tokens 15` (refused by the engine: above 14);
- `--vocab-trim-set IDS` without `--speculative` (refused);
- an unknown flag (clap refuses it).

## 5. Gate notes (T6 shape, under a lease, not from here)

- #1601 with cap 14: a greedy copy now continues past the committed history up to the
  copy's cap (`lookup_cap`: the verifier width mid-chain, or the wide-copy width
  `copy_rows_`..`max_copy_rows()` for a copy-first cycle alone). Short cycles therefore
  reach 9..16-row copies, which on MTP go through the one-pass wide16 Forward
  (`kHeadChainInline`; `mtp_wide` is false for copies), and longer ones ForwardWide. On
  DFlash2 every copy past eight rows stays on ForwardWide (its sessions have
  `mtp_enabled_` false). G1/G2 identity must include `"0, " x 300` and `"1, 2, " x 200`
  in both M and D; expect far fewer cycles there (upstream: 83 -> 10).
- Sampled verification is now block verification (Sun et al.) for MTP and DFlash2: the
  port's sampled outputs and RNG use differ from P's by design; seeded replay identity
  (alone vs batched, cached vs not) still must hold within the candidate.
- G4 concurrent sampled tool calls with the nofix control above; G5 all suites incl.
  `batch` and the cache/disk suites (#1605/#1593/#1576 touched the disk tier).
- DFlash2 + trim: Dflash2Costs prices verification with the full head, so D's width
  choice under the trim is conservative; measure, do not assume.
