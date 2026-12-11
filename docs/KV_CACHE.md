# qwen4 KV cache type

The attention K/V caches are `float[max_seq, 2 kv-heads, 256]` per layer (11 layers incl. the MTP layer):
44 KiB per position, 1.4 GiB at 32K. Building with `KV_TYPE=f16` stores them as half precision instead:
22 KiB per position, half the memory and half the attention read traffic, so 64K context costs what 32K did.

    cd kernels/gfx1151/qwen4
    make clean && make KV_TYPE=f16                 # 32K context, 0.7 GiB of cache
    make clean && make KV_TYPE=f16 SEQ_LOG2=16     # 64K context, 1.4 GiB of cache

Changed kernels: `k_qk_norm_rope` (stores `v_cvt_f16_f32` + `global_store_b16`), `k_gqa_gate_fast` (the kernel that
decodes and verifies; `global_load_b64` + `v_cvt_f32_f16`, math unchanged) and `k_gqa_gate` (reference B=1 kernel).
Only K/V are rounded to half; Q, the softmax and the output accumulation stay F32. K is stored after QK-RMSNorm
and RoPE, so its values are O(1) and well inside the half range.

Checking a build: `python3 -m plasm_serve.determinism` must still say DETERMINISTIC, and the printed top-1 logits
should stay within about 0.05 of the F32 build. `NASM_EXTRA=-DKV_F16 python3 toolchain/verify_port_gfx1151.py`
checks that the gfx1151 translation of the F16 kernels decodes cleanly.
