# PORT_CHECKS: the fork's served line on v0.45.0 (branch ai-sdlc/v0.45.0-port)

Base v0.45.0 (3b440f244). Source: the fifteen commits of the public v0.44.0 port
(6162ae2b8..1e072ec8c), replayed on 2026-12-26. FORK_FEATURES.toml lists what is carried.

| v0.44.0 port commit | Here |
|---|---|
| b9cb947a3 cache retention, 6f43b908a its test | carried unchanged |
| 213a42a94 non-blocking streams | carried; upstream removed the prefetch and step-prefetch streams, so two streams are switched, not four |
| b72383b5c drafter timing | carried |
| 853161fa6 draft limit 14 | carried without `--mtp-draft-vocab-prefix/-set`; the launch half moved to upstream's C++ host of the Rust launch |
| a8ec3c095 wide16, b6b62474a, 1e072ec8c | carried |
| 785a38bf8 WideCopyAllowed | carried: v0.45.0 has no such rule in PrepareDecode |
| 987a02f18, 563e97711 trimmed heads | **dropped**: not served since 2026-12-23, and they read the head layout #2277 and #2366 rewrite |
| c7ae40be4, 235587d30, 4ccdd7313 | dropped: formatting and repairs of the older replays |
| cbd832021 (#2317) | dropped: in v0.45.0 as 1349fdae0 |

## Choices a reviewer should check

- **Screened head.** #2366 screens at most eight rows (kScreenRows). A 9-16-row pass scores
  the full head, so a chain past seven drafts does not get that gain.
- **Survival rule.** SkipsDraft and GateStops now also stop chains past seven drafts. They
  do not price the step from eight to nine rows.
- **YaRN level.** level_rows() caps the longer chains too, so a chain never crosses a level.
- **Grouped routing and split launches** (#2366, #2426) are keyed to at most eight rows, so a
  9-16-row pass keeps the older routes. Read, not run.
- **Cancellation.** #2383 fails a cancelled ForwardWide. The one-pass route is not a batched
  pass and has no cancellation point between layers.
- **#2353 beside the last-copy rule.** Its returns_memory test sits inside `eligible`, which
  our two extra selections also call.

---

# Record of the v0.44.0 port: the fork's served line on v0.44.0 (branch ai-sdlc/v0.44.0-port)

Base v0.44.0 (6162ae2b8). Source: the 53 commits of v0.41.0..95c11f34d, replayed as nine
contiguous squashes, then upstream #2317 (1349fdae0). Done 2026-12-21 with git and text
edits only. What has been compiled and run since is recorded in the port's own notes.

## Choices a reviewer should check

- **Pooling.** v0.44.0 pools completed index blocks on every pass, before the sparse budget
  too. Each segment of the one-pass 9-16-row verification now does the same (executor_passes.cpp).
- **Rollback width.** max_verify (upstream, grammar rows without a drafter) bounds the rollback
  depth; max_verify_rows() is ours and bounds the 9-16-row pass.
- **ForwardWide instead of the 9-16-row pass** for a session with a request adapter plan, for
  TP=2 and for models with output hooks: WideVerifyMixer projects the outputs itself.
- **Trimmed head** goes through TargetHead at every target site, the batched checkpoint heads
  included. Refused with LoRA, steering and TP=2. The adapter check rejects nonfinite logits
  and the trim writes -infinity.
- **Trimmed head over a Q6_K output head is refused.** v0.44.0 scores that head on int8 WMMA
  in another summation order; the fallback kernel (qwen4exp_mmq_q6_K_dense_vec_rows) copies
  the older one, so its rows would not be the full head's. The Q8_0 head kernel is unchanged.
- **Graph keys.** Upstream's steering bit is 37; the head mode moved to bits 38-39.
- **Deferred frontier rows** (upstream) share the pinned staging buffer with the lazy head
  reads, which now flush them first.
- **Eight-row expert pieces** are keyed to an active 9-16-row pass, so batched Q5_K/Q6_K
  decode keeps upstream's route.
- **#2317's cache charge** is 69555 bytes here (69495 on gfx1151), not upstream main's 69563:
  derived from v0.44.0's own constant, not measured.
- **Deliberate difference from upstream: cache retention.** Under byte pressure, while a
  short request is fresh, upstream #1938 keeps a reused conversation's covered checkpoints
  ahead of an idle conversation's last copy. The fork keeps the last copy (item 94.19, served
  since v0.41.0): losing it costs that conversation a full prefill. The reused conversation's
  newest checkpoint outlives both. Upstream's test ReusedTurnLiftsItsCoveredHistory is changed
  to expect this; it fails without the change.

## Not carried

- Packed F16 (ai-sdlc/e6-packed-f16-port): never one of the 53. Upstream's C12 copies cover it.
- #2277 (ee3b22d61): rewrites the Q8_0 head the trimmed head reads.

## Still to run

Configure and CPU build; clang-format; CPU ctest (mtp_depth, decode_switches, head_trim,
retention replay, component_text_cache); tools/ci/kernel-resources.json for the added
kernels; then on the GPU wide_verification (with and without GUFO_DISABLE_WIDE16, lazy head),
routed_wmma_ops, f16_projection_ops, decode_switch_session, depth_session, wide_copy_cap.

---

# Record of the v0.41.0 port: the fork's served line on v0.41.0 (branch ai-sdlc/v0.41.0-port)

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
