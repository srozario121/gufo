# PORT_CHECKS: the fork's served line on v0.41.0 (branch ai-sdlc/v0.41.0-port)

Working file: drop it before any PR. Plan: `~/.cache/port041/PLAN.md` (groups
A-I). Source: v0.40.0..ai-sdlc/v0.40.0-cand (9fb30e11, 53 patches), then the
Qwen4 trim (ai-sdlc/v0.40.0-qwen4-vtrim @ 3c406ee5, minus the #1657 pick,
which v0.41.0 has). Excluded: 96.x (cand-962/-9621).

Rule from #1628: every Flash-Next engine patch now lands in the shared
qwen4exp engine that Qwen4-35B-A3B also runs. Each behaviour change is gated
by a `ModelTraits` hook (default: upstream) or is upstream's at every shape
Qwen4 can reach. `qwen4_35b_a3b.fork_defaults` (CPU, check-pr) asserts the
Qwen4 traits keep every hook at its default and that the fork's MTP length
and batch controllers decide exactly as v0.41.0's
(`tests/families/qwen/qwen4exp/upstream_mtp_policy.hpp`, a verbatim copy).

| Hook (model_traits.hpp) | Default | Flash-Next | Gates |
|---|---|---|---|
| `non_blocking_compute_streams` | false | true | A: stream flags, Create sync, RestoreSnapshot upload |
| `reports_drafter_timing` | false | true | H: draft_ms/verify_ms/drafter keys |
| `max_mtp_draft_tokens` | 7 | 14 | C: --draft-tokens limit, [mtp-depth] line, served limit |
| `reads_decode_switches` | false | true | D: GUFO_DISABLE_* env and the startup line |
| `wide16_verification` | false | true | E: max_verify_rows, scratch sizes, vector_rows, the one-pass Forward and its graphs, the engine route |

Options declared only in Flash-Next's extension.json (C:
`--mtp-draft-vocab-prefix/-set`) and the serve launch's `provider.id ==
"flash-next-q4"` test (C: `--draft-tokens`) gate the rest.

## Progress (2026-12-08, offline)

| Group | Patches | Status |
|---|---|---|
| B cache retention | 02-07, 22 | done (04 by hand: the event sink moved to component_cache_support.hpp) |
| A non-blocking streams | 01 | done, gated |
| H drafter timing | 51, 52 | done, gated; 53 (scheduler cap) not needed, check-source-layout passes |
| C MTP depth/cap | 08-12, 45, 46, 48, 50 | done; 13 (style) left to the formatter |
| D decode switches | 14-16 | done, gated |
| E wide16 | 17-19, 34-38 | done, gated (one-pass Forward and its graphs in executor_passes.cpp; engine route; tests; 37 without the head mode, which F adds back) |
| E wide16 | 39, 40 | NOT STARTED: both need F's lazy head rows (head_first_row_, the 12-row lazy-head test) |
| E wide16 | 42 | style: left to the formatter |
| F trimmed head | 23-32, 43, 47 | NOT STARTED |
| E/F | 33 | NOT STARTED (needs F's head mode) |
| I Qwen4 trim | 55-59 | NOT STARTED (54 dropped: #1657 is in v0.41.0) |
| G chores | 20, 41, 44, 49, 53 | this file replaces 20/41/49; caps (44, 53) not needed so far |

Departure from the v0.40 port (09): `MtpLengthState` keeps upstream's seven
depths (`kMtpStateDepths`). No decision reads a deeper depth, so the snapshot
payload version stays 20, `kContinuationMetadataBytes` 160, and neither
model's continuation identity fixtures change.

## Checks run (this host: no nix, ICU or libwebp; cmake configure not tried)

- `clang++ -fsyntax-only` (ROCm clang, /opt/rocm headers, HIP for .hip.cpp)
  on every changed C++ file: pass. `routed_wmma_ops_test.cpp` has two
  narrowing errors in upstream code under this compiler (stock v0.41.0 too).
- Hand-built CPU tests (g++, `-UNDEBUG`, unresolved symbols ignored, under
  `systemd-run --scope MemoryMax=3G nice 19 taskset 8-11`): cache_retention,
  qwen_draft_vocab, qwen38_flash_next.mtp_depth, qwen38_flash_next
  .decode_switches, qwen4_35b_a3b.fork_defaults: pass.
- Not runnable here (Rust sampler or codec, or GPU): mtp_sampling (both
  models), component_text_cache, openai_chat (DrafterTiming), cli_parity,
  every GPU test.
- Python: generate-infrastructure --check, check-source-layout,
  check-extension-isolation, check-extension-api, check-docs,
  check-rust-abi, check-dependencies: pass. `rustfmt --check` on
  serve/text.rs: pass.
- clang-format: not installed; check-format.py not run.

## Still to run (nix host or devlab, one gate at a time)

```sh
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
cmake --preset cpu-test && cmake --build --preset pr
ctest --preset cpu-test -R 'qwen4_35b_a3b\.|qwen38_flash_next\.|qwen4exp\.|cache_retention|component_text_cache|openai_chat|text_generation_scheduler|serve_cli|cli_parity|gufo_help|qwen_draft_vocab'
```

GPU (window 1 in PLAN.md section 5): `qwen4exp.wide_verification` (stream
flags both ways; its executor sets Flash-Next's decode_switches and
wide16_verification) and `qwen4exp.wide_verification_wide16_off`, `hc_mix_ops`, `routed_wmma_ops`, `projection_ops`,
`qwen38_flash_next.decode_switch_session`, `depth_session_test` 7..14, and
the Qwen4 logits bit check against stock v0.41.0.
