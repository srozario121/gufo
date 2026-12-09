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
| `head_trim_fused_fallback` | false | true | F/I: a trimmed Q8_0 head's fallback: Flash-Next's fused quantize-and-read kernels (with the second tier), or the head's own GEMV over chosen rows (Qwen4's UD-Q8_K_XL) |
| `head_trim_drafts_compact` | false | true | F/I: under an opt-in trimmed head, whether the MTP draft reads the compact rows (Qwen4 keeps its draft tables) |

Options declared per model in extension.json gate the rest: C's
`--mtp-draft-vocab-prefix/-set` (Flash-Next only), F's ten `--vocab-trim-*`
options (Flash-Next) and I's four (`-set`, `-fallback-threshold`,
`-discard-aware`, `-fallback-skip-scored`; Qwen4), plus the serve launch's
`provider.id == "flash-next-q4"` test (C: `--draft-tokens`). Without a
trimmed head, `HeadProject` is the `Dense`/`DenseBatch` call on
`model_->output()` it replaces (Qwen4's Q6_K route keys on that tensor), the
MTP heads keep v0.41.0's code, and every head mode is inline.

## Progress (2026-12-08, offline)

| Group | Patches | Status |
|---|---|---|
| B cache retention | 02-07, 22 | done (04 by hand: the event sink moved to component_cache_support.hpp) |
| A non-blocking streams | 01 | done, gated |
| H drafter timing | 51, 52 | done, gated; 53 (scheduler cap) not needed, check-source-layout passes |
| C MTP depth/cap | 08-12, 45, 46, 48, 50 | done; 13 (style) left to the formatter |
| D decode switches | 14-16 | done, gated |
| E wide16 | 17-19, 34-38 | done, gated (one-pass Forward and its graphs in executor_passes.cpp; engine route; tests; 37 without the head mode, which F adds back) |
| E wide16 | 33, 39, 40 | done after F |
| E wide16 | 42 | style: left to the formatter |
| F trimmed head | 23-32, 43, 47 | done in three logical steps (host parts and runner counters; kernels in a new kernels_head_trim.hip.cpp; device/executor/engine/runner, as of the served line), then 47 |
| I Qwen4 trim | 55-59 | done: 55 (runs and references into the shared head_trim.hpp), 56 (a copy of #1696's Q6_K head kernel over chosen rows and flagged inputs, the head kernel untouched), 57+58+59 (Q6_K compact projection through HeadQ6K, Q6_K fallback through the copy). Q8_0, per the user's decision: a dedicated path (72401d97's head_rows instantiations of v0.41.0's Q8_0 GEMV; HeadRows for the compact projection and the fallback; calls past kVecBatch rows keep the full head), chosen by `head_trim_fused_fallback` (Qwen4 default), Flash-Next keeping its fused kernels. 54 dropped: #1657 is in v0.41.0 |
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
  .decode_switches, qwen4_35b_a3b.fork_defaults, qwen4_35b_a3b.head_trim:
  pass. qwen38_flash_next.head_trim needs the Rust sampler: not run.
- Not runnable here (Rust sampler or codec, or GPU): mtp_sampling (both
  models), component_text_cache, openai_chat (DrafterTiming), cli_parity,
  every GPU test.
- Python: generate-infrastructure --check, check-source-layout,
  check-extension-isolation, check-extension-api, check-docs,
  check-rust-abi, check-dependencies: pass. `rustfmt --check` on
  serve/text.rs: pass.
- clang-format: not installed on the host; see the nix run below.

## CPU build in the nix dev environment (2026-12-09)

In the pinned nixos/nix container over gufo-fork-nix (4g, cpuset 8-11, nice
19, paused below 11.7 GiB or under a lease; none happened). The default
devShell needs 7 unbuilt drvs (torchvision, lpips, accelerate, 2 python
envs, audio.cpp, its inputDerivation), so the environment was `nix develop
path:.#packages.x86_64-linux.default` (the package's own inputs, all
substituted) plus python3, OpenSSL and XRT from the store, and Cargo on the
vendored crates (offline). Configured as cpu-test (RelWithDebInfo,
BUILD_TESTING=ON, HIP off), built -j1 with GCC 16.2. Not yet run: the
remaining check-pr targets, and every HIP target (no HIP compile here).

- `check-format.py` (clang-tools 21.1.8 from the flake's nixpkgs): fixed
  with --fix (a319bf21), then PASS over 1375 files.
- ctest, all passed: qwen4_35b_a3b.{fork_defaults, head_trim, mtp_sampling,
  probe}, qwen38_flash_next.{head_trim, mtp_depth, mtp_sampling,
  decode_switches, probe, config}, qwen38_flash_next_continuation_identity_test,
  qwen_draft_vocab_test, cache_retention_test, qwen4exp.{continuation_layout,
  runner_options}, component_text_cache_test, openai_chat_test,
  text_generation_scheduler_test, text_model_runner_test,
  cache_prefix_index_test, sampling_parity_test, and with the CPU `gufo`
  binary: gufo_help, gufo_version, serve_cli_test, cli_parity_test (the
  --draft-tokens help fixture).
- check-pr (all 166 tests, ctest -j1): 164 passed, 2 failed for the container, not the port:
  extension_schema_test (the store's python3 has no jsonschema; the devShell's python tools do) and
  video_jobs_reference_test (its read-only storage scenario runs as root in the container, so the C++
  path can still write; no video file is touched by the port).
- gpu-test (HIP on, gfx1151) built -j1 in 653 s, cgroup peak 2.49 GB, in STOCK v0.41.0's dev environment
  (nix develop of the stock clone: the port flake's own dev environment rebuilds the NPU designs locally
  on each new source). GPU tests not run (no GPU here): GPU window 1 (w041gpu) runs them.
- Warnings in port code: one (-Wclass-memaccess in mtp_depth_test), fixed
  (bd9dac9c); the rest are upstream's.

## Stock v0.41.0 baseline (for the port's GPU checks)

- Image: `ai-sdlc/gufo-runtime-fork:v041stock-06aea4c2a05a`
  (sha256:b84f63efeca5...), stock v0.41.0 (06aea4c2), built by window w041bld.
- w041q8 (GPU, passed): Qwen4-35B-A3B UD-Q8_K_XL at HF revision 400b9113
  loads on stock v0.41.0 (up in 15 s). tools190 row 189, the `<tool_call>`
  logprob, is -0.0018 with MTP off and on; greedy output is identical with
  MTP off and on; MTP takes 0.49 s against 0.98 s off for 26 tokens.
- The port's Qwen4 checks compare against this image: with every fork
  feature at its default the candidate must give the same logits, logprobs
  and greedy text on the same fixtures, and the UD-Q8_K_XL trimmed head (row
  189 above included) must keep the scored tokens' logits bit for bit.

## GPU window 1 (2026-12-09, port image v041port-272ba7f1943a)

The port image (272ba7f1) against the stock image above, on the GPU, with
the gpu-test tree built offline (stage a) for the op and session tests.

- w041gpu (08:14Z), P2, every fork feature at its default, stock vs port:
  5/5 bit-equal logprob rows and the same greedy text. This covers
  Flash-Next UD-Q4_K_XL with MTP off and on, Qwen4 UD-Q4_K_XL with MTP off
  and on, and Qwen4 UD-Q8_K_XL with MTP off.
- w041gpu, P3, port only:
  - Flash-Next `--draft-tokens 14` with wide16 against
    `GUFO_DISABLE_WIDE16=1`: bit-equal, same greedy text.
  - Flash-Next d14 with config G's trimmed head (48696 ids): trim OK
    against the untrimmed run.
  - Qwen4 UD-Q4_K_XL MTP with the trimmed Q6_K head (qwen4-u10-union, 91617
    ids): trim OK.
  - The Qwen4 UD-Q8_K_XL trim leg used `--speculative off`, which the
    runner refuses: `--vocab-trim-set` needs mtp or dflash2. This was
    reproduced on the CPU.
- w041gpu-r (08:33Z): Qwen4 UD-Q8_K_XL with MTP, untrimmed against the
  dedicated trimmed Q8_0 head (91617 ids): trim OK on 4 rows, same greedy
  text, the `<tool_call>` logprob -0.00177 in both.
- P1/P4 (the gpu-test tree in the pinned nix container) failed in w041gpu
  with a 24g memory cap, and in w041gpu-r2 uncapped at 118 GiB available,
  the same way both times:
  - P1: 0/21, at the first HIP call ("out of memory", "invalid argument").
  - P4: "weight upload staging allocation failed".
  - The cgroup memory cap is therefore not the cause.
  - The test binaries load the same ROCr, HIP and hipBLASLt store paths as
    the image (ldd).
  - Leading cause: the saved dev environment (gpu-env.sh) exports
    TMPDIR=/tmp/nix-shell.r3vIrV, which does not exist in the container.
    ROCr creates its code-object temp files under $TMPDIR (getenv TMPDIR,
    /tmp fallback, mkstemp `_XXXXXX`), so HIP init fails. To be confirmed
    by the next window's probe.
- w041gpu-r3 (10:29Z, run-20261209T102849Z) confirmed the TMPDIR cause.
  It probed `qwen4exp.head_trim_ops` three ways:
  - T0, the r2 nix container unchanged: failed (TMPDIR=/tmp/nix-shell.r3vIrV).
  - T1, the same container with TMPDIR/TMP/TEMP/TEMPDIR=/tmp: passed.
  - T2, the port image as uid 1000 with the gufo wrapper's patched ROCr:
    passed.
- Then, in the nix container with TMPDIR=/tmp:
  - P1: all 21 `qwen4exp` GPU tests passed in 6.4 min (`-L gpu -LE
    external-model`). These include head_trim_ops, f16_projection_ops,
    routed_wmma_ops, wide_verification, wide_verification_wide16_off,
    lazy_head_after_batch, decode_graph and invalid_expert_routing.
  - P4: `qwen38_flash_next.decode_switch_session` passed in 517 s (unset,
    graphs-off, overlap-off and wide16-off, at draft limits 7 and 14).
  - The serving gufo was restored on 28c4ec6cb5c3.
- For future windows: the saved dev environment must not carry the
  exporting session's TMPDIR. The corrected gpu-env.sh sets
  TMPDIR/TMP/TEMP/TEMPDIR=/tmp.

## Still to run (nix host or devlab, one gate at a time)

```sh
nix shell --inputs-from . nixpkgs#clang-tools -c python3 tools/ci/check-format.py
cmake --preset cpu-test && cmake --build --preset pr
ctest --preset cpu-test -R 'qwen4_35b_a3b\.|qwen38_flash_next\.|qwen4exp\.|cache_retention|component_text_cache|openai_chat|text_generation_scheduler|serve_cli|cli_parity|gufo_help|qwen_draft_vocab'
```

GPU, Qwen4 UD-Q8_K_XL trimmed Q8_0 head (required before serving it): trimmed
rows == the full head, bit for bit, at every width the target head runs:
1..8 rows (`qwen4exp.routed_wmma_ops` CheckQ8HeadRows: compact copy and
flagged re-reads against `qwen4exp_mmq_q8_0_dense_vec_preq`), and in the
passes past eight rows (prefill tails, batched decode up to 64 rows, wide
copies), where #1679's F16 projection route (DenseF16Route: Q8_0, at least
2048 rows, at most 2560 columns) or the int8 WMMA route takes the head.
HeadProject keeps the full head for those calls on this path, so check that
they still produce the full head's logits and that a decode, a verification
and a batch with the trim on match a trim-off run on the scored tokens; then
the same comparison for Flash-Next's fused path, whose compact copy does go
through those routes (compact rows vs full rows at 9-64 rows).

GPU, trimmed head (new on v0.41): `qwen4exp.head_trim_ops` (the shared
kernels; FullHeadRead against v0.41.0's Q8_0 Dense bit for bit, which also
covers Qwen4's UD-Q8_K_XL head at 2048 columns), the Q6_K rows check in
`qwen4exp.routed_wmma_ops`, `qwen4exp.lazy_head_after_batch`, and the
trimmed head's rows against the full head in passes past eight rows (#1679's
F16 WMMA route takes Q8_0 heads of at least 2048 rows there: a compact copy
must score each row as the full head does). Then w257 L1-L4 on both Qwen4
heads.

GPU (window 1 in PLAN.md section 5): `qwen4exp.wide_verification` (stream
flags both ways; its executor sets Flash-Next's decode_switches and
wide16_verification) and `qwen4exp.wide_verification_wide16_off`, `hc_mix_ops`, `routed_wmma_ops`, `projection_ops`,
`qwen38_flash_next.decode_switch_session`, `depth_session_test` 7..14, and
the Qwen4 logits bit check against stock v0.41.0.
