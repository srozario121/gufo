# d1-Omni-2B quality

**Fork evidence is pending.** No numerical, operator or HTTP check of this
port has run on gfx1151 yet. The CPU contracts below are the only checks
that apply before then.

## CPU contracts

| Test | Covers |
| --- | --- |
| `d1.contract` | Max-pooled token forms before temperature scaling, ordinal median versus argmax, zero-temperature rejection |
| `d1.lfm3_config` | LFM3 metadata, the d1 decision type, rejection of unknown non-causal models and unsupported head grouping |
| `d1.prompt` | Control-token breaking, text question parsing and rejection of box, spoken, multiple-choice and media requests, the assistant suffix, packed token, group and slot layout |

## Pending gfx1151 checks

- `d1.ops` and `d1.lfm3_ops`: bidirectional and packed attention against FP64
  formulas at a `2e-6` tolerance, row selection, and the causal LFM3 operators.
- `d1_forward_probe` against the [tools/d1](../../../../tools/d1/README.md)
  teacher: exact prompt IDs, groups and slots, and selected logits within the
  fixed `0.002` gate.
- `tests/functional/d1.py` and `d1_packed.py`: text parity with llama.cpp
  `8642541b255bfb5dc39cd351a178be09013a55d6` at the fixed `0.02` probability
  gate, packing, replay, isolation and the text-only rejections.

## Upstream evidence

As of October 30, 2026, upstream gufo reported for its full d1 path at
`f1683b74`: across 15 packed prompts, selected logits within `0.000063` of the
FP32 teacher, and HTTP probabilities within `0.003213` of llama.cpp. That is
upstream's evidence for upstream's build, not for this port.
