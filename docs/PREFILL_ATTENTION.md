# Prefill attention on WMMA (gfx1151) - `k_attn_pf_wmma`

Status: kernel hardware-verified standalone (0096: 10/10 cases; 5-7 TMAC/s warm, ~5x the old kernel).  Step 3 (0097): wired into the
layer-major prefill (on by default in layer-major builds since 0099; `-DPLASM_NO_ATTN_WMMA` selects the old VALU attention); `tools/attn_wmma_check.sh` measures accuracy (max |dlogit|, top-1) and
time-to-first-token against the split-KV attention.

## Why

Prefill time of qwen4 on Strix Halo fits `t(n) = 0.70 ms/tok * n + 3.5e-5 ms/tok^2 * n^2`.  The quadratic term is attention:
29 % of a 8K prompt, 45 % at 16K, 62 % at 32K.  The existing prefill attention (`k_gqa_split8` + `k_gqa_combine`) is VALU f32
code that re-streams K / V for every token and reaches ~1.2 TMAC/s (~4 % of the matrix peak the GEMMs get close to).

## What the kernel does

One workgroup = 4 waves = 16 consecutive tokens x the 4 query heads of one KV head (grid `tiles * 4`).  Per wave and 16-key block:
`S^T = K . Q^T` with 16 `v_wmma_f32_16x16x16_f16`, online softmax per lane in the exp2 domain (max / sum are completed with one
`v_permlanex16` each), `O^T += Vt . P^T` with 16 more WMMA; `O^T` (256 dims x 16 tokens) lives in 128 VGPRs.  The epilogue writes
`O / l * sigmoid(gate)` as f32 `[token * 16 + head][256]` - the same output as `k_gqa_split8 + k_gqa_combine`.

* Q is rounded to f16 once (`v_cvt_pk_rtz`), P is rounded to f16 before the PV product, K / V are the f16 cache.  Expect ~1e-3
  absolute differences against the f32 kernels (llama.cpp's f16 flash attention is at the same level).  Validate with
  logits / top-1 / NLL on a long prompt before it becomes the default.
* K block `[16 keys][528 B]` and the transposed V block `Vt[256 dims][48 B]` are staged through LDS (54528 B per workgroup); the
  next block is fetched into VGPRs while the current one is computed (two barriers per block).
* Only blocks that contain keys the first row of the tile may not see take the masked softmax path.
* The O rescale (`alpha`) is skipped when no lane's running max moved.

First version is LDS-bandwidth bound (operands of every WMMA come from LDS); expect ~2-3x on the attention term, not more.
Known inefficiencies left for step 2 (after the first measurement): V stores into `Vt` have 16-way bank conflicts, operand loads
are only one chunk ahead, two barriers per block, the epilogue uses 4-byte accesses.

## Tests (no GPU needed for the first three)

    cd kernels/gfx1151/qwen4
    python3 verify_attn_pf.py --selftest            # lane-level numpy model of the dataflow vs a float64 reference
    make -f Makefile.attn verify-attn               # assemble, decode with llvm-objdump, selftest
    make -f Makefile.attn emu-attn                  # EXECUTES the machine code (instruction-level emulator, ~3 min)
    make -f Makefile.attn test-attn                 # on the GPU: correctness cases
    make -f Makefile.attn bench-attn                # on the GPU: elapsed_ns of (1024,256) (3584,256) (7680,256) x 3 repeats

`emu_attn_pf.py` runs the disassembly of the built kernel for whole workgroups (4 waves, random interleaving, real barriers) and
flags missing `s_waitcnt` (a register read while its load is in flight), WMMA operands whose upper lanes do not duplicate the lower
ones, unaligned or out-of-range LDS / global accesses.  It cannot see hardware hazards, so the GPU run is still the real test.

The files live in `toolchain/gfx1151_patches/qwen4/` (the generated tree `kernels/gfx1151` is rebuilt from there by
`toolchain/port_gfx1201_to_gfx1151.py`; the kernel has no gfx1201 twin).

## Engine integration (0097, `-DPLASM_ATTN_WMMA`)

* `run_gqa_attn` with `g_attn8 = 2` records ONE dispatch (no partials, no combine) per group; `pf_km_replay` turns the recorded
  dispatches of all groups into a single dispatch over `4 * groups` tokens: token T of the pass lives at group 0's Q / gate / out
  + `(T >> 2) * PF_GRP_SPAN + (T & 3) * 16 KiB` (kernarg +0x30 ntok, +0x34 group stride) and sees `seq_len(group 0) + T` keys.
* No per-group partial regions: the kernel-major path is always taken (the split-KV path falls back to group-major when its
  partials exceed `ATTN_KM_CAP`).  Decode, MTP and the serial fallback keep the old kernels.
* Code slot `KSLOT_ATTN_PF_WMMA` (12 KiB), 54528 B LDS.  Build: `make NASM_EXTRA="... -DPLASM_ATTN_WMMA" build/qwen4_kfd`
  (the Makefile then also builds `k_attn_pf_wmma`).  gfx1151 only: the kernel has no gfx1201 twin.

## Accuracy verdict (0099)

Row-0 logit comparison on 85..7385-token prompts: WMMA vs the split-KV baseline differs by 0.8-1.9 (one top-1 flip at 7385 tokens);
the plain token-major build vs the same baseline differs by 1.5-1.9 (no top-1 flips).  Changing PF_GROUPS (128 vs 256) gives
bit-identical logits, so it is not a noise floor.  WMMA is therefore at the pipeline's own noise level (requantisation and router top-k
amplify any summation-order change) and is the default in layer-major builds.  Prefill ttft at 7385 tokens: 7033 ms -> 5495 ms.
