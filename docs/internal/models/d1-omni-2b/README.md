# d1-Omni-2B implementation notes

Developer detail behind the [public model page](../../../models/d1-omni-2b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

The `d1` extension (`src/models/d1/`) is a text-only hand port of upstream
gufo's d1 decision path from its `lfm3` branch (`f1683b74`, merge base
`5131f348`). It holds the LFM3 backbone under `lfm3/`, in namespace
`gufo::models::d1::lfm3`, so it cannot clash with an out-of-tree `lfm3`
extension. Kernels, accumulation order and floating-point flags are
upstream's: the LFM3 operators build at `-O3` with no fast-math, as upstream
built them.

Kept from upstream: the LFM3 configuration, weights, tokenizer, engine and
HIP operators (causal and grouped bidirectional attention, row selection,
the split-FP16 Q8_0 prompt projections), the FP32 CPU oracle, and d1's prompt,
question parsing, packing and readout.

Dropped: vision, the audio encoder, boxes and their calibration tables, the
LFM3 chat template, sampling defaults and chat/VL/audio serving. Requests with
`images`, `files`, `media`, box questions or spoken instructions are rejected
with `std::invalid_argument` (HTTP 400). The provider reports
`Multimodal() == false` and refuses `--mmproj`.

The `d1-omni-2b` decision provider claims GGUFs with `general.architecture`
`lfm3`, `lfm3.attention.causal` false and `lfm3.decision.type`
`lfm3-d1-omni`. Without HIP, the provider is registered as unavailable.

The extension is discovered in development builds. It is not in
`extensions.lock`, so the shipped lock-mode package does not include it.
