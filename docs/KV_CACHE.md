# qwen4 KV cache type

The attention K/V caches are `float[max_seq, 2 kv-heads, 256]` per layer (11 layers incl. the MTP layer):
44 KiB per position, 1.4 GiB at 32K. The default build (`KV_TYPE=f16`) stores them as half precision instead:
22 KiB per position, half the memory and half the attention read traffic, so 64K context costs what 32K did.

    cd kernels/gfx1151/qwen4
    make clean && make                             # F16 is the default: 32K context, 0.7 GiB of cache
    make clean && make SEQ_LOG2=16                 # 64K context, 1.4 GiB of cache
    make clean && make KV_TYPE=f32                 # the old 4-byte cache (single-kernel attention)

Changed kernels: `k_qk_norm_rope` (stores `v_cvt_f16_f32` + `global_store_b16`), `k_gqa_gate_fast` (the kernel that
decodes and verifies; `global_load_b64` + `v_cvt_f32_f16`, math unchanged) and `k_gqa_gate` (reference B=1 kernel).
Only K/V are rounded to half; Q, the softmax and the output accumulation stay F32. K is stored after QK-RMSNorm
and RoPE, so its values are O(1) and well inside the half range.

Checking a build: `python3 -m plasm_serve.determinism` must still say DETERMINISTIC, and the printed top-1 logits
should stay close to the F32 build (differences of a few tenths are normal; batching alone moves them 0.2 to 0.5). `NASM_EXTRA=-DKV_F16 python3 toolchain/verify_port_gfx1151.py`
checks that the gfx1151 translation of the F16 kernels decodes cleanly.

## Split-KV attention (F16 builds)

The original decode attention kernel uses one wave per (token, head) and walks the positions serially, so
long contexts are latency-bound (about 7 us per position per step) rather than bandwidth-bound. F16 builds
now split the work ("flash-decoding"):

1. `k_gqa_split`: one wave32 per (token, head, chunk of 128 positions) runs an online softmax over its chunk
   and writes an unnormalised partial (m, l, O[256]).
2. `k_gqa_combine`: one wave per (token, head) merges the partials, 4 at a time, and applies sigmoid(gate).

The number of chunks is a power of two, at least 4, and large enough for the context; empty chunks write
m = -2^99, l = 0, O = 0 and drop out of the merge. Scratch is `ATTN_PART_BYTES` (16.5 MiB at 32K, 33 MiB at 64K).
`-DPLASM_NO_SPLIT_ATTN` (via `NASM_EXTRA=`) switches back to the single-kernel path for A/B runs.
F32 builds keep the single-kernel path.

Standalone hardware test (no model needed, needs `/dev/kfd`):

    cd kernels/gfx1151/qwen4 && make clean && make test-gqa

Measured on Strix Halo (Qwen4-35B-A3B Q4_K_M, F16): at 8037 tokens of context split-KV took prefill from 105.8 s to 48 s
and decode from 39.9 to 116 tok/s; at 2037 tokens decode went from 82 to 136 tok/s.
