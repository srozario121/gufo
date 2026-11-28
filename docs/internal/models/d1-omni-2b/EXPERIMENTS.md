# d1-Omni-2B implementation decisions

| Decision | Reason |
| --- | --- |
| Text-only hand port of upstream's d1 | Vision, audio and boxes need encoders and calibration outside the text path; the text path's shared calls are unchanged on this line. |
| Backbone inside the d1 extension, as `gufo::models::d1::lfm3` | Keeps model code with its only user and avoids a name, provider or symbol clash with an out-of-tree `lfm3` extension. |
| Keep upstream's kernels, accumulation order and `-O3` HIP flag | Re-applies upstream's numerics instead of rewriting them; the gfx1151 teacher parity check confirms the result. |
| Keep the full-vocabulary single-slot path for `set_size=1` | Upstream found a compact replacement moved probabilities by up to `1.3e-7`. |
| Refuse media, boxes and spoken instructions | Answering without the evidence would look like an answer about it. |
| Teacher fixtures carry no embeddings | The probe then exercises the production token embedding. |
