# Quantized HIP kernels

Adapted from `ggml-org/llama.cpp` at
`5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (MIT; see `LICENSE`).
The upstream source directory is `ggml/src/ggml-cuda`; Gufo builds these
sources with HIP for AMD Strix Halo (`gfx1151`).

`q4n_mmq.h` is the public adapter. It supplies Q8_0 dense projections and
Q4_K, Q5_K, Q5_1 and Q8_0 routed expert projections, including the paired
Q4_K gate/up path. `q4n_ggml_stubs.*` supplies the minimal context and scratch
pool without the ggml graph runtime. Gufo owns scheduling and HIP graphs.

The kernels use native HIP runtime, hipBLAS and HIP numeric types. The
upstream runtime aliases, NVIDIA capability dispatch and PTX branches have
been removed; retained matrix fragments use AMD WMMA/MFMA. Headers use the
`.hpp` suffix. Gufo owns scheduling and HIP graphs.

When importing an upstream fix, preserve the Gufo namespace, adapter and
HIP-only dispatch, update the pin, and run the Flash-Next operator tests
under `tests/models/qwen4_35b_a3b/` plus the AR/MTP session replay.
The routed GEMM test compares supported formats against a floating-point
reference and checks the paired adapter against two separate projections.
Build and validate through Nix as described in `AGENTS.md`.

Gufo additions: `mul_mat_vec_q6k_dense` (the Q6_K output head) also serves the
trimmed head (`head_trim.hpp`) through `q4n_mmq_q6_K_dense_vec_rows`: a launch
may read chosen weight rows, write only flagged inputs and use its own output
stride, with each row's arithmetic unchanged, so a row scores bit-identically
whichever rows a launch reads.
`mul_mat_vec_q8` and `mul_mat_vec_q8_ahead` take a `head_rows` template switch
(default off, so every existing instantiation is unchanged) for the trimmed
Q8_0 head: `q4n_mmq_q8_0_dense_vec_rows` launches the same ungated kernel
choice as `mul_mat_vec_q8_dispatch` for 1-8 inputs, over chosen rows and
flagged inputs, with the per-row arithmetic unchanged.
