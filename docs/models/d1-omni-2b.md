# d1-Omni-2B

d1-Omni-2B answers typed questions about a text state without generating
text. Gufo runs its Q8_0 GGUF on gfx1151 and answers `noul`, `choice` and
`score` questions about text; pictures, audio and boxes are not supported.

## Files

Download the backbone from
[LiquidAI/d1-Omni-2B-GGUF](https://huggingface.co/LiquidAI/d1-Omni-2B-GGUF/tree/c53ae0b1f92b17065e9158d34019c9ca1ea5bcf8):

```sh
hf download LiquidAI/d1-Omni-2B-GGUF d1-Omni-2B-Q8_0.gguf \
  --revision c53ae0b1f92b17065e9158d34019c9ca1ea5bcf8 \
  --local-dir models/d1-Omni-2B
```

You don't need the `mmproj` projector: Gufo refuses `--mmproj` for this
model.

## Serve

```sh
gufo serve decision --model models/d1-Omni-2B/d1-Omni-2B-Q8_0.gguf \
  --context 8192 --port 8080

curl http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' -d '{
    "state": "I was charged twice. Please refund one charge.",
    "questions": {
      "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
      "team": {"type": "choice", "instructions": "Which team should handle this?",
               "criteria": {"billing": "Charges and refunds", "shipping": "Delivery"}},
      "urgency": {"type": "score", "instructions": "How urgent is this?",
                  "criteria": ["Can wait", "Today", "Blocking the customer now"]}
    }
  }'
```

The response holds named `answers` and `usage`, with `output_tokens` always 0.

- **`noul`** returns `noul`, the probability of yes. Optional `criteria`
  `{"true": ..., "false": ...}` describes each side.
- **`choice`** returns the chosen label, `confidence` and `probabilities`.
  `criteria` names 1 to 255 options; a `null` description reuses the label.
- **`score`** returns the median level of 2 to 10 ordered `criteria`, its
  `confidence`, `probabilities` and a `legend`.

`state` is a string or any JSON value. Control-token spellings in your text
are broken up, so they can't change the prompt's framing. The model's own
per-type temperatures calibrate the probabilities.

## CLI

```sh
gufo decide --model models/d1-Omni-2B/d1-Omni-2B-Q8_0.gguf --request request.json

# Keep the model loaded; one JSON request per input line.
gufo decide --model models/d1-Omni-2B/d1-Omni-2B-Q8_0.gguf --jsonl < requests.jsonl
```

## Packed question sets

Gufo packs up to 16 questions after one copy of the state in a single
forward pass, as the model was trained. Set `"set_size": N` (1 to 128) to
change that; `1` asks each question on its own. More questions make more
packs. `usage.input_tokens` counts the packed tokens.

Each question reads the state and itself, not the other questions, but the
model's convolution and sliding-window layers run over the whole pack. So a
different set of questions or set size can change an answer slightly.

The context defaults to 8192 tokens and is capped at 16384. A pack that
doesn't fit returns an error; it is never truncated. Requests are answered
one at a time.

## Not supported

These return HTTP 400 (or exit code 2 from `gufo decide`):

- `images`, `files` (audio) and `media` fields;
- `box` and `boxes` questions, which need a picture;
- spoken (`input_audio`) instructions;
- multiple choice, and extraction or estimate question types.

Implementation notes, numerical checks and measurements are in the
[internal model notes](../internal/models/d1-omni-2b/README.md).
