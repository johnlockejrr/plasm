# qwen4 decode on gfx1151: measurements and limits

All numbers: Qwen4-35B-A3B Q4_K_M GGUF (32.76 GiB), Strix Halo, default (non-profile) engine, 80 generated tokens, greedy,
MTP_K=3 (B_VERIFY=4).  `tools/decode_bench.sh MODEL_DIR REPEATS BIN...` reproduces the table; run-to-run noise is under 1%
once the GPU is warm (the first run after a pause can be 10..12% slower).

## Speed

| prompt | tokens/step | ms/step | tok/s |
|---|---|---|---|
| story (high entropy) | 1.81 | 22.9 | 79 |
| number list (predictable) | 2.96 | 23.6 | 126 |
| code (predictable) | 2.96 | 23.7 | 125 |

The step cost does not depend on the prompt, only the number of accepted drafts does.  The MTP head and draft path are healthy:
acceptance is a property of the text.  Compare engines on the same mix of prompts, never on one.

## MTP_K sweep (builds need `make MTP_K=n`; `NASM_EXTRA=-DMTP_K=n` is silently overridden by the Makefile's own `-DMTP_K`)

| K | B_VERIFY | ms/step | tokens/step (story, list) | list tok/s |
|---|---|---|---|---|
| 3 | 4 | 23.6 | 1.81, 2.96 | 126 |
| 4 | 5 | 28.7 | 1.95, 3.20 | 111 |
| 5 | 6 | 31.8 | 2.10, 3.33 | 105 |

B > 4 leaves the fast B4 kernels and pays another draft pass: about +5 ms per step for 6..8% more tokens per step.  K=3 is the
optimum, and the layer-major prefill (which requires MTP_K=3) loses nothing.

## Where one step goes (`-DPLASM_PROFILE`, `profreport --kind decode`; the profile syncs after each dispatch, 31.8 ms/step wall,
GPU estimate 26.7 ms/step vs 23 ms real, so treat small kernels as ~3 us too long)

| part | ms/step | note |
|---|---|---|
| MoE experts (GU Q4K/Q5K/IQ4XS, DN Q5K/Q6K) | 8.4 | ~20..25 distinct experts x 40 layers x ~1.95 MB = 1.6..2.0 GB: ~190..240 GB/s, at the memory floor |
| dense Q4_0 GEMV (`GEMV_Q4_0_B4_FAST`) | 3.8 | 180 dispatches/step |
| hyper-connection chain | ~4.5 | `HC_COMB_NORM` 1.7 (79/step), Q8 GEMVs K=8192 / K=256 1.9 (336 MB of low-rank HC weights per step: at the floor), `QUANT_Q8_1` 0.8, `HC_PRE_MIX` 0.15 |
| `GEMV_BF16` (router) | 1.8 | 48/step, ~37 us each; K=2048 with 4 tokens loads ~8x more x than W per wave |
| LM head (verify, B4) | 1.4 | ~300 MB per step: floor |
| 3 draft passes | ~2.9 | `draft:LMHEAD_B1` 0.4 ms x 3, `draft:GEMV_Q5K` 0.8 |
| GDN + attention + router/dedup/misc | ~5 | |

1282 dispatches per step, 0.18 ms/step outside dispatches: the host is not a factor.

## What would move it, and how much

* Fewer bytes per accepted token is the only lever that reaches 150 tok/s on this GGUF: at 1.8 tokens/step that needs 12 ms/step,
  and the MoE and dense weight streams alone take about 12 ms.  A smaller expert quant or better acceptance (draft quality, a
  tree of candidates) is what would do it, not kernel tuning.
* Kernel-level items, each about 1 ms (4%) per step and independent: router `GEMV_BF16` with the activation block staged in LDS
  once per workgroup (shared with the prefill grouped modes, bit-identical possible); `HC_COMB_NORM` (only 16 workgroups, ~21 us);
  folding `QUANT_Q8_1` into its producer; a pruned-vocabulary draft head (verification keeps the output exact).  All together
  maybe 3..4 ms (23 -> 19.5 ms/step, +15%).
* Dead ends measured: K=4/5 (above); batching the router/SwiGLU/HC-norm dispatches in the prefill replay (no gain, command
  processor packets were already overlapped).
