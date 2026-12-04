# HARD_PORT_CHECKS: item 96 T5, hard set on v0.39.0 (branch ai-sdlc/v0.39.0-port-hard)

Nothing below has run: the port was written with no compiler, CMake, Nix, CTest
or GPU. Every command is for later, outside any timed window, on the user's go.
Working file: drop it before any PR.

Run from `~/Documents/external/gufo_fork-port039-hard`. Keep CPU work light
(`nice -n 10 taskset -c 2-5`, `-j2`, a memory cap), one gate at a time.
The easy-set checks in PORT_CHECKS.md (from e40090d2) still apply on top.

## 0. Stage (flakes see tracked files only)

```sh
git status --short   # must be clean
```

## 1. Format and generated infrastructure (host, no GPU)

```sh
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
# on drift: --fix, review, commit "style(qwen38_flash_next): clang-format the hard-set port"
python3 tools/ci/generate-infrastructure.py --check
# cmake/Checks.cmake was hand-merged again (head_trim added to the PR target and
# CTest override blocks); on drift: --write, then git diff cmake/Checks.cmake
cargo fmt --check --manifest-path src/protocol/chat_response/Cargo.toml
cargo test --manifest-path src/protocol/chat_response/Cargo.toml   # runner_counters_json field
```

Look for: the ext API check counting the new change record
`include/gufo/ext/changes/0.3/text-runner-step-counters.md` (the PR needs the
`ext-api` label); the Windows build list picking up `qwen38_flash_next_head_trim_test`
(`windows_build: true` in extension.json).

## 2. CPU build and tests

```sh
nix develop -c cmake --preset cpu-test
nix develop -c cmake --build --preset cpu-test --parallel 2 --target \
  qwen38_flash_next_head_trim_test qwen38_flash_next_runner_options_test \
  qwen38_flash_next_mtp_depth_test qwen38_flash_next_decode_switches_test \
  openai_chat_test text_generation_scheduler_test gufo
nix develop -c ctest --preset cpu-test --output-on-failure -R \
  '^(qwen38_flash_next\.(head_trim|runner_options|mtp_depth|decode_switches)|openai_chat_test|text_generation_scheduler_test|serve_cli_test|gufo_help)$'
nix develop -c cmake --build --preset pr      # hosted contract suite
```

Look for, in `openai_chat_test` (`TestCachedPrefillMetrics`): no runner counters by
default; `head_trim_rows=40`, `head_trim_fallbacks=10`, `head_trim_full_reads=6` and
`head_trim_fallback_rate=0.25` in `usage.gufo` (now through
`GufoChatMetrics::runner_counters_json` and the Rust `usage_json`); the log line lists
plain counters only; `/metrics` (`Metrics().registry.Render()`) shows
`gufo_head_trim_rows_total` and `gufo_head_trim_full_reads_total` and no rate.

## 3. GPU build and tests (gpu-test, RelWithDebInfo with assertions)

```sh
nix develop -c cmake --preset gpu-test
nix develop -c cmake --build --preset gpu-test --parallel 4 --target \
  qwen38_flash_next_head_trim_ops_test qwen38_flash_next_wide_verification_test \
  qwen38_flash_next_projection_ops_test qwen38_flash_next_hc_mix_ops_test \
  qwen38_flash_next_routed_wmma_ops_test qwen38_flash_next_session_test \
  qwen38_flash_next_decode_switch_session_test qwen38_flash_next_depth_session_test
# kernel/executor tests, synthetic fixtures (no model files):
nix develop -c ctest --preset gpu-full --output-on-failure -R \
  '^qwen38_flash_next\.(head_trim_ops|lazy_head_after_batch|wide_verification|wide_verification_wide16_off|decode_graph|projection_ops|hc_mix_ops|routed_wmma_ops)$'
```

Look for:
- `head_trim_ops`: every kernel check exact (compiled as HIP with the kernel
  library's `GUFO_CLANG_OPTION`-prefixed flags).
- `wide_verification`: every `wide16 prompt=... rows=9..16 keep=...` line reads
  `exact` three times (vs 8-row passes, vs ForwardWide, continuation); then
  `16-row Forward verification matches eight-row passes and ForwardWide`.
  A DIFFER here on v0.39 most likely means an upstream 9-16-row projection route
  (`qfn_mmq_q8_0_dense_vec_preq`: 6144x2560, 640x2560, the HC down 320x10240 through
  the integer matrix tiles, gated shared expert) is not bit-exact against the
  ForwardWide/8-row arithmetic: compare with `projection_ops` first.
- `decode_graph`: `wide16 graph width=9/12/15/16 sparse=0/1 eager/replay logits exact`.
- `wide_verification_wide16_off`: `GUFO_DISABLE_WIDE16=1: Forward verifies at most 8 rows`.
- `lazy_head_after_batch`: `rows deferred, resolved rows exact` (94.22 fix:
  `head_first_row_`).

Model tests (QWEN38_FLASH_NEXT_MODEL / QWEN38_FLASH_NEXT_MTP_MODEL set; a 77 skip is
not a pass); IDS is the served trim set file:

```sh
nix develop -c ctest --preset gpu-full --output-on-failure -R \
  '^qwen38_flash_next\.(session|decode_switch_session|in_pass_checkpoints|stage_seam)$'
B=build/gpu-test/tests/models/qwen38_flash_next
$B/qwen38_flash_next_decode_switch_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --vocab-trim-set IDS
GUFO_DISABLE_WIDE16=1 $B/qwen38_flash_next_decode_switch_session_test \
  --model "$QWEN38_FLASH_NEXT_MODEL" --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --vocab-trim-set IDS
$B/qwen38_flash_next_depth_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --record /tmp/hard-depth.jsonl
$B/qwen38_flash_next_depth_session_test --model "$QWEN38_FLASH_NEXT_MODEL" \
  --mtp-model "$QWEN38_FLASH_NEXT_MTP_MODEL" --vocab-trim-set IDS --record /tmp/hard-depth-trim.jsonl
```

Limit 7 must be exact; 8..14 (one-pass 9-16 rows from limit 8 to 14, through
Forward) is checked against ordinary decoding per limit.

## 4. Production build and serve smoke test

```sh
nix build
./result/bin/gufo diagnose
./result/bin/gufo serve <served flash-next-q4 render> --speculative mtp --draft-tokens 14 \
  --vocab-trim-set IDS --vocab-trim-fallback-threshold 0.25 \
  --vocab-trim-discard-aware --vocab-trim-fallback-skip-scored
```

Check at startup: `[head-trim] set_ids=... rows=... fallback_threshold=0.25 ...
discard_aware=1 skip_scored=1`, `[decode-switches] ... GUFO_DISABLE_WIDE16=0 (9-16-row
verification runs in one Forward pass)`, `[mtp-depth]
max_copy_rows=... draft_limit=14`; the server does not refuse any of the four flags.
Then one chat completion: `usage.gufo` carries `head_trim_rows`,
`head_trim_fallbacks`, `head_trim_full_reads`, `head_trim_fallback_rate`; the generation
log line carries the plain three; `GET /metrics` shows `gufo_head_trim_rows_total`,
`gufo_head_trim_fallbacks_total`, `gufo_head_trim_full_reads_total`. Repeat once with
`GUFO_DISABLE_WIDE16=1` (startup line shows wide16 off; same text at temperature 0).
Negative: `--vocab-trim-set` without `--speculative mtp`, or with
`--mtp-draft-vocab-prefix`, is refused at runner creation.

Then T6's gate on the candidate, under a lease, not from here.
