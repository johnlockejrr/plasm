# Large-batch prefill for qwen4 (Qwen4-35B-A3B Q4_K_M, Strix Halo gfx1151)

Status: design. Baseline measured on hardware, 1035-token prompt: ~185 tok/s (4 tokens per pass, KV-only MTP rows).
Target reference (Halogen, same model class): ~3,400 - 5,800 tok/s.

## What the profile says (docs/PROFILING.md)

| share of prefill wall | what |
|---|---|
| 42.5% | dense linears: Q4_0 B4 GEMV (attn/GDN projections, shared experts, LM head), BF16/F32 routers, PLE |
| 35.7% | MoE experts (gate/up B128, down B128, router, dedup) |
| 10.0% | hyper-connection kernels |
| 4.8% / 4.4% | GDN conv+delta / attention |

* Prefill at 6 tokens per pass (`MTP_K=5`) is only 8% faster than at 4 (200 vs 185 tok/s): the cost per pass grows with
  the number of tokens, so nothing is amortised yet.
* The B4 dense kernel assigns one workgroup to one output row and re-reads every token's Q8_1 activations for it
  (~9 KB of activations against ~1.1 KB of weights per row at 4 tokens). It is cache-bound, not DRAM-bound, and gets
  worse linearly with more tokens.

## Why MoE sets the batch size

With top-8 of 256 experts per token and N tokens per pass, the expected number of distinct experts per layer is
`256 * (1 - (1 - 8/256)^N)`:

| tokens per pass N | distinct experts / layer | expert bytes read per token | expert-only ceiling @215 GB/s |
|---|---|---|---|
| 4 | 31 | ~601 MB | ~360 tok/s |
| 16 | 102 | ~502 MB | ~430 tok/s |
| 64 | 222 | ~274 MB | ~790 tok/s |
| 128 | 252 | ~155 MB | ~1,400 tok/s |
| 256 | 256 | ~79 MB | ~2,700 tok/s |
| 512 | 256 | ~39 MB | ~5,500 tok/s |

Check against the hardware profile: at N=4 the expert-only ceiling is ~360 tok/s and the measured MoE category took 3,056 ms
for 1,035 tokens = ~340 tok/s, so the MoE kernels already run at the memory limit; only a larger N can speed them up.

(The ~20 GB total of all experts is derived from the measured Q4_K_M tensor sizes: 2,403 MB at 30.5 distinct experts.)

Reading all experts once per pass costs ~94 ms at 215 GB/s, so the expert part alone allows ~1,400 tok/s at N=128,
~2,700 at N=256 and ~5,400 at N=512. **Halogen-level prefill needs N >= 256 per pass and expert-grouped kernels**: the
batch must be large enough that every expert's weights are read once and reused by all tokens routed to it.
Dense weights are amortised much earlier (N around 32 - 64).

## Architecture

A second forward path, `qwen4_forward_prefill(tokens, n)`, N up to 256 (chunked), layer-major:

1. Own activation arena sized for N tokens (the current activation block is sized for 6 tokens).
2. Per layer, all N tokens move through each stage together:
   * HC norm / mix / combine, conv4+SiLU: element-wise per token, grid scaled by N (kernels need N-parametric strides).
   * GDN delta rule: the recurrence is sequential in tokens, parallel over heads (state is read and written once per pass,
     so it amortises). Chunked (parallel scan) form is a later optimisation.
   * Attention: `k_gqa_split` / `k_gqa_combine` already take `ntok` and a causal offset; reuse.
   * Dense projections: **tiled GEMM** (R rows x N tokens per workgroup, K streamed through LDS, DP4A on Q4_0 x Q8_1).
   * MoE: router for N tokens -> **bin tokens by expert** (histogram + scatter kernel, builds per-expert token lists)
     -> **grouped GEMM per expert** (gate/up fused, then down) for Q4_K / Q5_K / Q6_K / IQ4_XS expert weights, one weight
     pass per expert for all its tokens -> weighted scatter-add back.
3. Only the last prompt token needs logits; MTP KV rows use the existing KV-only mode (batched over N later).
4. The existing B=4 verify path is untouched (decode, prefix-cache tail, short prompts).

**Decision for P1: WMMA.** Whether the GEMMs use DP4A or WMMA: gfx1151 has `v_dot4_i32_iu8` and the INT8 WMMA bridge (2 `v_permlanex16` + 4
`v_cndmask` per WMMA, see kernels/gfx1151/README.md). Compute at N=256 is ~0.8 TMAC per pass of dense+expert work,
well inside DP4A reach; P1 reuses the existing hardware-verified WMMA Q4_0 kernel (16 tokens x 64 rows, X tile in LDS, exact int32 dots) and only adds the
token-tile loop, which is the lowest-risk way to get a GEMM when kernels can only be tested on the user's GPU.
Known limits of this first version: grid = M/64 workgroups only (small M under-fills the GPU), a workgroup re-reads its
weights from L2 once per 16-token tile; tiling over tokens x rows in 2D and 32-token tiles are tuning steps after the first numbers.

## How P2 reuses the existing 4-token code (decided after reading `forward_batch4`)

`forward_batch4` is ~1,000 lines. Most of its stage kernels already take the token count from the grid
(`k_hc_norm` groups, `k_hc_combine`, `k_hc_comb_norm`) or run per token (`%rep B_VERIFY`); only the MoE kernels
(<= 8 tokens: per-expert token mask and slot nibbles are 4-bit packed in a u32) and the GDN conv/delta kernels (<= 6
tokens, per-token state pointers in the kernarg) are really capped. So the prefill driver does not need new element-wise
kernels. Instead:

* The prefill arena is **group-major**: 4 consecutive copies of the normal activation block, one per 4-token group.
  Running an existing stage for group g is then the existing code with `rbx` = arena + g * ACT_SPAN.
* The layer body is split at the dense GEMM points; each chunk runs for groups 0..3 in order (GDN and PLE conv state is
  sequential across groups, so the order is preserved), then one `k_gemm_q4_0_nt` call covers all 16 tokens.
* The GEMM reads / writes tokens as `base + (t >> 2) * gstride + (t & 3) * stride` (kernarg `x_gstride`, `y_gstride`), so
  group-major activations feed it without copies (this patch).
* MoE stays per 4-token group until P4/P5, so P2 alone is capped by the MoE ceiling (~340 tok/s at 4 tokens per pass).
  Its value is the dispatch-count and dense-layer savings plus a driver that P4/P5 plug into.

## Milestones (each is a patch with a hardware-checkable result)

| # | milestone | check |
|---|---|---|
| P0 | this document + kernel inventory of everything that depends on `B_VERIFY` | review |
| P1 | `k_gemm_q4_0_nt`: the hardware-verified 16-token WMMA Q4_0 kernel with a token-tile loop inside each workgroup (N = 16 x n_tiles), standalone test `make test-gemm` | `verify_gemm.py --check` PASS on two shapes; ms, TMAC/s and W-stream GB/s at N=256 vs N=16 |
| P2a | GEMM group strides (`x_gstride`, `y_gstride`) so group-major activations feed the GEMM; `make test-gemm` case C | PASS incl. untouched padding |
| P2 (0043) | build flag `-DPLASM_LAYER_MAJOR`: `qwen4_forward_prefill16` (16 tokens = 4 groups, group-major arena at g_state + g * 4 MiB), per-group SEG_* stages + `k_gemm_q4_0_nt` for the 8 dense projections per layer (QKVZ/ssm_out or Q/K/V/attn_out, shared-expert gate/up/down) |
| P2 (plan) | prefill arena + layer-major driver using P1 for the dense projections only (MoE/GDN/attention still per 4 tokens inside the driver) | logits match the current path (batchcheck); tok/s up |
| P3 | N-parametric element-wise kernels (HC, conv, router, norm) | same, plus fewer dispatches per token |
| P4 | MoE binning kernel + grouped GEMM for the Q4_K gate/up experts (the largest expert tensor) | standalone test, then end-to-end |
| P5 | grouped GEMM for Q5_K / Q6_K / IQ4_XS and the down projections | end-to-end prefill at N=256 |
| P6 | chunked GDN, batched MTP KV rows, tuning (tile sizes, LDS, WMMA where compute-bound) | profile-driven |

Expected end state: roughly 6 - 9x today's prefill (1,000 - 1,500 tok/s) after P5, more after P6; each milestone is
measured with `plasm_serve.batchcheck` (logits vs the current path, ttft) and the `PLASM_PROFILE` build.

## Risks

* All kernels are hand-assembled RDNA and verified on hardware only; every milestone needs a standalone test first
  (pattern: `test_gqa.asm` + `verify_gqa_split.py`).
* GDN delta-rule numerics: batching must keep the exact sequential recurrence; the chunked form is not bit-identical.
* LDS/VGPR budgets decide tile sizes; expect iteration on hardware.

## Layer-major prefill driver (patch 0043)

Build: `make clean && make NASM_EXTRA=-DPLASM_LAYER_MAJOR` (MTP_K=3 only). The default build is byte-identical to before.
The prompt loop tries a 16-token pass first (needs > 16 tokens left and no snapshot position inside the chunk), then the
4-token pass, then single tokens. Differences from `forward_batch4`: embeddings and the layer-1 PLE staging are done per group
(the host staging buffers hold 4 tokens, with a SYS-acquire no-op dispatch after the CPU writes), the kernarg ring is
restarted after a `kfd_sync` at every layer, the HC-mix helpers keep the caller's rbx instead of reloading g_state.

## Expert-grouped MoE (P4a / P4b)

Expert quantisation of the target model (`python3 -m plasm_serve.experttypes`): gate/up Q4_K in layers 8-31,
IQ4_XS in layers 0-7, Q5_K in 32-40; down Q5_K in 0-31 and 40, Q6_K in 32-39 (layer 40 = MTP layer).

* **P4a `k_moe_bin`** (patch 0045, hardware PASS): one workgroup, thread e owns expert e and scans the pair ids in
  LDS in order -> stable, deterministic lists, no atomics.  Output: counts, 16-padded offsets, tile->expert table,
  padded pair-index lists (`0xFFFFFFFF` = padding).  Layout is documented in the kernel header.
* **P4b `k_moe_gu_q4k_grp`**: one workgroup = (16-token tile, 64 intermediate rows); gate and up of the same rows
  share the X tile, the result is `H[row][i] = silu(gate) * up` (f32, padded-row order) so the down kernel can read
  contiguous 16-row tiles.  Q4_K sub-blocks (32 elements) line up with Q8_1 blocks:
  `y += d*sc*dx*dot - dmin*m*sx`, dot = exact int32 from two `v_wmma_i32_16x16x16_iu8` (A = tokens from LDS,
  B = this lane's 16 contiguous qs bytes; the k order inside a slab is permuted identically on both operands, and
  the permutation is applied while storing X into LDS).  First version: all loads of a super-block are issued, then
  waited for; double-buffering the weight stream is a tuning step once correctness is proven.
* Next: quantise H to Q8_1 (N-parametric), grouped down kernels (Q5_K first, then Q6_K) with weighted scatter-add,
  then Q5_K and IQ4_XS gate/up variants.

Measured (patch 0048, gfx1151): `k_moe_gu_q4k_grp` streams unique Q4_K weights at 189 GB/s (N=256, 256 experts, 259 tiles,
1.59 ms per layer) and 164 GB/s at N=512; the loads alone take as long as the full kernel, math-only is 1.0 ms.

* **P4c `k_moe_dn_q5k_grp`**: same skeleton for the down projection (Q5_K, K=512, 2048 output rows, 64 rows per WG).
  X = `k_quant_q8_1` over the padded H rows (flat K = rows*512 works as-is: row r, block b at (16r+b)*40), so no
  gather is needed; output `O[row][2048]` in padded-row order.  The router-weighted combine over the 8 slots of a token
  is a separate gather kernel (needs a pair->row map from `k_moe_bin`), deterministic (no atomics).

Measured (patch 0049, gfx1151): `k_moe_dn_q5k_grp` streams unique Q5_K weights at 154 GB/s (N=256, 1.20 ms/layer)
and 128 GB/s at N=512.  Gate/up + down together are about 2.8 ms per layer at N=256.

* **P4c-2 `k_moe_combine`**: `k_moe_bin` also writes `rowmap[pair]` (padded row of each token/slot pair, +0xA000).
  One workgroup per token gathers its 8 rows of `O` through the map and sums `w[slot] * O[row]` in fixed slot order
  into `out[tok][2048]` (the layout `ACT_MOE_OUT` expects).  No atomics, so the result is bit-reproducible.

Measured (patch 0050, gfx1151): `k_moe_combine` takes 61 us per layer at N=256 and 172 us at N=512 (bit-exact slot order);
the new pair->row map in `k_moe_bin` is checked by `make test-bin`.

* **P4d `k_moe_gu_q5k_grp`**: the gate/up kernel for the Q5_K layers (32-40): same skeleton, 176 B super-blocks,
  16 B of `qh` per lane per matrix, bit s of qh folded into sub-block s (shared unpack with the Q5_K down kernel).
  Uses 136 VGPRs (qh of the up matrix lives in v128..131).

Measured (patch 0051, gfx1151): `k_moe_gu_q5k_grp` streams unique Q5_K weights at 201 GB/s (N=256, 1.84 ms/layer) and
185 GB/s at N=512; the loads alone take 1.81 ms.  (The first PASS/FAIL run of `test-gu5` failed only because the
harness's `IN_BYTES` was 64 KB short; the generators now check it against the .asm.)

* **P4e `k_moe_dn_q6k_grp`**: grouped down GEMM for the Q6_K layers (32-39).  Q6_K has 16-element groups with signed
  int8 scales and no min, so every 16-element group is one WMMA step (k = 16) with its own scale; X slabs are stored in
  natural element order (slab is = elements 16*is..16*is+15 of the Q8_1 block).  The 6-bit values are rebuilt per byte
  as ((nibble | hi2 << 4) + 0x60) ^ 0x80 = q6 - 32 (signed WMMA operand).  Super-blocks are 210 B, so the loads are
  unaligned b64/b128.

Measured (patch 0052, gfx1151): `k_moe_gu_q5k_grp` PASS (6e-07 of max), 199 GB/s at N=256; `k_moe_dn_q6k_grp` PASS (2.5e-07 of
max), 135 GB/s at N=256 and 158 GB/s at N=512.

* **P4f `k_moe_gu_iq4xs_grp`**: gate/up for the IQ4_XS layers (0-7).  136 B super-blocks, 6-bit scale per 32 elements, no min
  term; the 4-bit codes index the non-linear `kvalues_iq4nl` table, looked up four at a time with two `v_perm_b32`
  (entries 0..7 and 8..15, selector = nibble & 7) blended by bit 3 with `v_bfi_b32`.  Each sub-block is two chained WMMA
  steps (low nibbles = elements 0..15, high nibbles = 16..31, X slabs in natural order).  ALU-heavier than the K-quants
  (about 2x the instructions per sub-block), so this kernel is expected to be compute-bound.

### P4g (0055): grouped MoE wired into the layer-major driver (`-DPLASM_GROUPED_MOE`)

Build: `make clean && make NASM_EXTRA="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE"` (needs `PLASM_LAYER_MAJOR`, MTP_K=3).
Per layer the 16-token pass replaces the 4 x (expert dedup + gate/up + quantise + down) per-group sequence by
`pf_moe_grouped`: `k_moe_bin` -> `k_moe_gu_{q4k,q5k,iq4xs}_grp` -> `k_quant_q8_1` over the padded H rows ->
`k_moe_dn_{q5k,q6k}_grp` -> `k_moe_combine` (writes every group's `ACT_MOE_OUT`); the per-group post-FFN HC combine
(`SEG_FFN_C_TAIL`) is unchanged.  Every expert's weights are now read once per pass instead of once per 4 tokens.

* `k_moe_bin` reads the ids with a group stride (kernarg +0x14 `gextra`: pair p at `(p>>5) << (7+gextra)` + `(p&31)*4`; 0 = dense,
  15 = PF_GRP_SPAN) and `k_moe_combine` takes `wextra`/`oextra` (+0x20/+0x24) for the weights / output; defaults 0 keep the
  standalone tests valid (`test_comb` now zeroes them).
* Scratch (all inside the state BO, past the group arenas): bin 0x24000000, H f32 [2048][512], Hq8 [2048][640 B], O f32 [2048][2048];
  row bound = N*8 + 15*min(256, N*8) = 2048 for N=16.
* The default and `PLASM_LAYER_MAJOR`-only builds are unchanged (SEG_FFN_B / SEG_FFN_C are now compositions of the new sub-macros).
* Validate: `python3 -m plasm_serve.batchcheck` (logits vs the existing path; expect differences only at fp32 reassociation level because
  the combine sums the 8 slots in fixed order) and prefill tok/s.  Not yet exercised on hardware.

Note (0056): the first hardware run of P4g died with SIGBUS.  The grouped kernels are larger than their code slots once ported to gfx1151
(IQ4_XS gate/up 8.7 KiB, Q4_K/Q5_K gate/up 6.8/7.8 KiB, Q5_K down 4.4 KiB); each slot was overwritten by the next kernel's upload, so layer 0
(IQ4_XS) ran corrupted code.  Slots are now 12 KiB (gate/up) / 8 KiB (down) and main.asm has assembly-time guards (negative TIMES) that fail the
build if a kernel outgrows its slot.

Debug (0057): `-DPLASM_GMOE_STAGE=n` stops `pf_moe_grouped` after stage n (1 bin, 2 gate/up, 3 quantise, 4 down, 5 everything = default) to find
which kernel hangs; stages below 5 produce wrong output and are for bisecting only.

Debug (0059): `-DPLASM_GMOE_MASK=<bits>` (with `-DPLASM_GROUPED_MOE`) runs layer l through the grouped MoE iff bit l is set and through the old per-group
path otherwise (mask 0 = all old, must reproduce the layer-major result exactly).  First hardware result of P4g: coherent output, top-1 identical at
every length, prefill 290-298 tok/s vs 240-247 (+22%), but row-0 logit differences vs layer-major of 1-3, far above reassociation noise -> bisect by layer range.

### P4h (0060): N groups per pass (`-DPF_GROUPS=<g>`) and profiler buckets

`PF_GROUPS` (default 4 = unchanged) sets the number of 4-token groups per layer-major pass: PF_N = 4 * PF_GROUPS tokens (<= 512).  All group loops use it, the
dense GEMM gets n_tiles = PF_GROUPS / 4 (the kernel already loops over tiles with the 4-token group stride), the grouped MoE bounds scale with PF_N, and the
grouped-MoE scratch sits behind the group arenas (ST_TOTAL_SIZE grows to 896 MiB when PF_GROUPS is given on the command line; an assembly-time guard checks the fit).
The profiler now has 512 one-KiB buckets per phase, so the grouped-MoE kernels (code slots >= 0x60000) get their own rows.
Measured at PF_GROUPS=4 (profile of a 155-token prompt): grouped MoE 29% of wall, router GEMVs ~13%, hyper-connection kernels ~19%, dispatch overhead ~20% (39k dispatches).

Note (0061): the pass size is a runtime value (`g_pf_groups`).  The prompt loop tries PF_GROUPS groups first, then /4 down to 4 groups (16 tokens), then the old 4-token path,
so a build with a large PF_GROUPS no longer drops short prompts and tails onto the slow path.  PF_GROUPS must be a power of two >= 4.
Measured before this (0060, fallback straight to the 4-token path): 64 tokens/pass 344-403 tok/s; 256 tokens/pass only 190 (prompts < 256 tokens) / 303 (435 tokens).

## P5 (0062): kernel-major replay of the group-independent stages (`-DPLASM_KMAJOR`)

Profile of the 256-token build (435-token prompt, ~94k dispatches, ~10 us each in a normal run): the per-group
4-token kernels (router/shared-gate GEMVs 20 %, HC mix 20 %, quantise/SwiGLU/combine) now dominate; they are launch-
and barrier-bound, not bandwidth-bound.  Stages that are independent across the groups of a pass (SEG_PRE, SEG_FFN_A,
SEG_FFN_B_CORE, SEG_FFN_C_TAIL) are therefore run with `g_rec_on = 1`: `rec_enqueue` only records
{desc, kernarg, grid, block, lds, barrier}; `pf_km_replay` then issues dispatch 0 of every group, dispatch 1 of every
group, ...  The first group's dispatch keeps its recorded barrier, the rest use barrier 0, so the small kernels overlap.
Not converted: SEG_GDN_B (conv/delta state is sequential across groups) and SEG_ATTN_B (GQA split partials live in one
shared `g_attn_part` buffer).  No kernel changed, so numerics must be bit-identical to the group-major build.

Note 0063: attention joins the kernel-major replay.  With PLASM_KMAJOR the split-KV partials get one region per group
(`g_attn_gs_o` / `g_attn_gs_ml` / `g_attn_ml_off`, stride from the pass's largest chunk count; 512 MiB buffer).  If the
regions of a pass do not fit (very long context x many groups) that layer falls back to group-major attention.  Decode
and the 4-token path keep the single shared region (strides 0).  QK-norm/RoPE/KV-store of all groups is issued before
any GQA; GQA masks by each token's own position, so later groups' KV entries are never read early.

Note 0064: pass size is chosen per pass.  Every layer-major pass streams the whole dense + expert weight set (~20 GB,
about 100 ms at the APU's bandwidth), so prefill time ~ passes x sweep + tokens x compute; a 435-token prompt took 6 passes
with the power-of-two cascade.  Now G = the largest multiple of 4 groups <= PF_GROUPS with 4G < tokens left and no snapshot
position inside (e.g. 435 tokens -> one 432-token pass with PF_GROUPS=128).  PF_GROUPS=128 (512 tokens/pass) needs
ST_TOTAL_SIZE 1280 MiB (qwen4_consts.inc).

## D1 (0065): decode profile and the router GEMV

Decode profile (profile build, 254 tokens, 2.82 tokens/step): GEMV_Q4_0_B4_FAST 15 %, expert GU/DN ~21 % (at the
bandwidth roofline for 4 tokens), GEMV_BF16 (router) 6.7 % at ~19 GB/s, HC_COMB_NORM 5.9 % (only 16 workgroups),
HC mix GEMVs (K8192/K256) 6.5 %, small F32 / quantise kernels ~5 %, MTP draft ~10 %, host ~10 %.
k_gemv_bf16 B4 mode waited for memory twice per iteration (16 iterations, ~1 us DRAM latency each): now a 4x-unrolled
loop issues all loads of 4 iterations before one wait; the FMA order per accumulator is unchanged, so the result is
bit-identical (K % 512 != 0 falls back to the old loop).

D2 (0066): k_hc_comb_norm issued its 8 res/moe/shexp loads one at a time, each followed by a wait, and loaded the next
norm weights one at a time in pass 2 (~16 serial DRAM latencies in a 16-workgroup kernel, ~29 us per call, 79 calls per
decode step).  All loads (res, moe/block out, shexp out, norm weights) are now issued before a single wait; arithmetic and
its order are unchanged, so the output is bit-identical.  VGPRs 40 -> 56.

P3a (0067): router + shared-gate GEMVs for all groups in one dispatch.  The fresh 432-token profile (single pass): grouped
MoE ~110 ms (~2.75 ms/layer, at the expert-read floor), GEMM_Q4_0_NT 119 ms (~8 TFLOPS, far below the int8 WMMA peak),
and ~600 ms isolated GPU time in per-group kernels, of which the router GEMV BF16 alone is 165 ms.  k_gemv_bf16 and
k_gemv_f32 get a group dimension (kernarg +0x30 group stride, +0x34 log2 M; wg = group << log2 M | row), so the prefill
issues ONE dispatch per layer for every group (grid = M*32*G).  All other callers write 0 to +0x30 (no group dimension).
Not kernel-major replay: the dispatch is issued once, not per group.

### Fix: kernarg arena overflow on 512-token passes (0068)

The kernarg ring (reset once per layer after `kfd_sync`) held 5632 slots in a 1 MiB arena. A layer-major pass needs
about G x 45-50 slots between syncs (every group of every segment keeps its kernarg alive until the layer sync), so
G = 108 (432 tokens) just fitted and G = 128 (512 tokens) ran past the end of the arena: SIGBUS on the host write, or a
GPU wave fault (`sq_intr`, rc=-7) once the stale slots were read. Builds with `PF_GROUPS > 64` now use a 2 MiB arena,
and `rec_enqueue` fails cleanly with fatal 0xE0A2 if a kernarg pointer reaches the last 64 KiB of the arena.

### Stage-skip timing experiment (0069)

`-DPLASM_PF_SKIP=<mask>` leaves prefill stages out of the layer-major pass (bit0 dense GEMMs, 1 SEG_PRE, 2 GDN recurrence,
3 attention, 4 FFN_A, 5 router/top-k, 6 grouped MoE, 7 FFN_C tail). Outputs are garbage; the wall-time difference to the
unskipped build is each stage's real cost under kernel-major overlap, which the per-dispatch-sync profile cannot show.
`tools/pf_skip_bench.sh` builds and times all of them.

### P3b: group-batched dispatches in the kernel-major replay (0070)

Per-stage skip timings (0069) and the profile showed the per-group stages cost ~5 us per dispatch (92K dispatches per
435-token pass), not arithmetic. Kernels may now take a group dimension through three kernarg words:
`+0x30 gstride` (bytes, 0 = off), `+0x34 shift`, `+0x38 WGs per group`. A group-aware kernel computes
`group = wg >> shift`, `row = wg & ((1 << shift) - 1)`, ends at once if `row >= WGs per group`, and offsets its per-group
pointers (here y and x; weights are shared) by `group * gstride`.
`pf_km_replay` folds the G recorded dispatches of such a kernel into ONE dispatch of group 0's record (kernarg patched
in place, WGs per group rounded up to a power of two). Converted so far: `k_gemv_q8_b4_k8192`, `k_gemv_q8_b4_k256`,
`k_gemv_q8_b4_fast` (the hyper-connection down/up projections and the GDN beta/alpha GEMV): ~26K dispatches per pass.
`run_gemv_q8_b4` writes `+0x30 = 0`, so decode and group-major callers are unchanged.

### G1: software-pipelined dense GEMM (0071)

`k_gemm_q4_0_nt` issued every global load at the top of a K=128 step and used it in the same step, so the full memory
latency was exposed once per step (6.85 TMAC/s standalone, ~23% of the int8 WMMA peak, with weights read at only 15 GB/s).
The loads of step i+1 (X tile -> v64..69, W blocks -> v70..81) are now issued right after step i's data is in LDS / v20..31
and complete while step i computes; the per-block loadcnt waits inside the step are gone, 12 `v_mov` copy the W registers
at the top of the step, and the descriptor asks for 96 VGPRs. Same instructions, same accumulation order: the output is
bit-identical to the previous kernel.

### G1 result and GEMM bound experiment (0072)

0071 is exact but only gained ~5% standalone (6.85 -> 7.18 TMAC/s at N=256), so the exposed load latency was not the bound.
`make KEXTRA=-DGEMM_NO_MATH` / `-DGEMM_NO_WLOAD` build the standalone kernel without the WMMA/dequant steps / without the
weight loads (wrong results, timing only); `tools/gemm_bench.sh` runs the four combinations.

## 0073: prefill attention, 8 query heads per wave (`k_gqa_split8`)

Prefill fell from ~750 tok/s (2K tokens) to ~550 tok/s (7.6K) because `k_gqa_split` re-reads the full K/V rows once per
(token, query head): Qwen4 has 16 query heads sharing 2 KV heads, so each K/V row was fetched 8x from L2.
`k_gqa_split8` runs one wave per (token, KV head, 128-position chunk), keeps the 8 query heads' Q (64 VGPRs) and O (64 VGPRs)
in registers, loads each K/V row once and prefetches row t+1 while row t is computed.  The partial layout is identical
(head j of the wave is partial `b + (j << log2_nch)`), so `k_gqa_combine` is unchanged.  Used only while the layer-major
prefill runs its attention stage (`g_attn8`); decode / MTP / single-token paths keep `k_gqa_split`.
Test: `make clean && make KV_TYPE=f16 test-gqa8` (same float64 oracle and cases as `test-gqa`).

### 0073 result and 0074 (attention partial cap)
Hardware: 0073 gave 789 / 768 / 676 / 599 tok/s at 985 / 1935 / 3835 / 7635 tokens (was 753 / 748 / 688 / 552).  Skipping attention
at 7635 tokens gives ttft 8948 ms vs 12755 ms, i.e. attention still costs ~3.8 s.  With G=128 groups a pass needs
`G * 64 ids * nch * 1032 B` of partials; at nch=64 (context > ~4K) that is 528 MiB, just over the old 512 MiB cap, so every such pass
fell back to the group-major serial attention path (128 small dispatches + syncs).  0074 raises ATTN_KM_CAP to 1.5 GiB
(kernel-major up to nch=128, ~16K context).

### 0074 result and 0075 (lazy softmax rescale)
0074 (cap 1.5 GiB): 767 / 674 / 605 tok/s at 1935 / 3835 / 7635 - no real change, so the serial fallback was not the problem.
Attention at 7.6K tokens is ~3.7 s = ~510 ns per (token, kv head, position) per SIMD, i.e. VALU-issue bound: ~360 VALU ops per
position of k_gqa_split8 (64 dot FMAs, 48 reduction ops, ~100 softmax ops, 128 O-rescale/accumulate ops).  0075 puts the alpha
rescale (l and 64 O values, ~75 ops) behind an any-lane `score > m` branch; the result is bit-identical (alpha is exactly 1
otherwise).  Real fix for long context = WMMA flash attention (S^T = K Q^T, P^T straight from the C layout as the B operand,
V transposed through LDS), estimated ~5x on the attention stage; not started.

### 0075 result and 0076 (MTP KV rows without a host sync per token)
0075: 7635 tokens 12625 -> 11243 ms (679 tok/s); short-prompt logits unchanged.  Without attention that prompt is 8948 ms (853 tok/s),
so the non-attention stages (~1.17 ms/token) are now the bulk at every length.
0076: the blk.40 (MTP) KV-only rows of a layer-major pass were 4*G separate `qwen4_mtp_step` calls, each with a host embedding and a
`kfd_sync` (the earlier profile showed ~6500 dispatches / 68 ms per 435 tokens).  They are now issued back to back, 6 steps per
sync: each step embeds into its own HOST_EMB row (`g_mtp_slot`), the kernarg ring is reset only for slot 0, and `g_mtp_sync` marks the
step that syncs (every 6th and the last of the pass).  Decode / single-token / 4-token paths are unchanged (`g_mtp_defer` = 0).

### 0076 result and 0077 (kernel-major MTP KV rows)
0076: 985 tokens 1242 -> 1221 ms (small).  With every stage skipped (`PLASM_PF_SKIP=255`) the prompt still takes 396 ms at 985 tokens
(139 ms at 155): ~0.31 ms/token that is neither GEMM, MoE, GDN nor attention - the blk.40 KV rows, a chain of ~16 *dependent* tiny dispatches per
token (~20 us each; latency, not bandwidth).  0077 reuses the record / replay machinery: `pf_mtp_kv_rows` runs rounds of 8 tokens, each token's
recorded `qwen4_mtp_kv_rec` (the KV-only step minus embedding and sync) working in its own scratch ACT block (g_state + slot * PF_GRP_SPAN, which
never overlaps the trunk hidden at ACT_H_TRUNK it reads), and `pf_km_replay` (with g_pf_groups temporarily = 8) issues dispatch i of the 8 tokens
before i + 1, so the 16-step latency chain is paid once per 8 tokens.  Embeddings go to 8 rows in the unused 64 KiB tail of the arena.
Only KMAJOR builds; other builds keep the per-token loop (0076).

### 0077 result and 0078 (layer-1 PLE batched over the pass)
0077 (kernel-major MTP KV rows): 985 tokens 1221 -> 1191 ms, logits exact - so the MTP rows were not the floor.  Profile of a 985-token prompt
(`PLASM_PROFILE`): GEMV_BF16 = 2170 calls, 352 ms GPU - 985 x 2 are the layer-1 PLE key (32 MB) and value (8 MB) matrices, run per
token group (re-read 246 times) inside a per-group loop that also did the host lookup and a `kfd_sync` per group.
0078: the host stages the PLE rows of the whole pass (`KSLOT_PLE_STG`, 8 KiB per token, new region behind the kernarg ring; the ring limit is now
`KSLOT_RING_END`), one row-interleaved BF16 GEMV per matrix serves all groups (`k_gemv_bf16`: +0x38 x group stride, +0x3C interleave = log2(G')+1,
+0x40 G; wg = row << log2(G') | group, so the waves of one weight row run together and the matrix is fetched ~once per pass), the per-token norms /
gate (`SEG_PLE_NORM`) run kernel-major, and only the conv-state chain (`SEG_PLE_CONV`) stays group-major.  The router / shared-gate group
GEMVs now also set +0x38 / +0x3C.  KMAJOR builds only.

### 0078 result and 0079 (tile-interleaved PLE GEMV)
0078 was correct (logits exact) but ~2x slower: 985 tokens 2283 ms (was 1191).  The fully row-interleaved GEMV lets consecutive waves run different
groups, so a wave's 32 KiB of x rows is no longer re-read from L2 by the next rows (8192 rows x 246 groups x 32 KiB if it misses).  0079 interleaves
inside tiles of T = 8 groups only (`wg = tile << (log2 M + k) | row << k | g_low`, k = 3): each weight row is shared by 8 groups (8x less matrix traffic than
group-major) and a tile's x rows (256 KiB) stay in L2.

### 0079 / 0080 result and 0081 (PLE x rows in VRAM)
0079 ple_tile_bench (985 tokens, ttft): tile 1 group 1311 ms, 2: 1742, 4: 1871, 8: 2045 (0077: 1191).  Profile of tile 8: GEMV_BF16 222 calls, 637 ms;
the four batched PLE calls cost ~600 ms.  Total x bytes read are the same however the weights are shared (8192 rows x 985 tokens x 8 KiB = 64 GB for the key
matrix) and x lived in the host-coherent arena, which the GPU evidently does not serve from L2 (133 GB/s ~ DRAM rate; larger tiles only spread the reads over
more pages).  0081: the staged rows are copied (SEG_PLE_STAGE, kernel-major COPY_F32, 32 KiB per group) into each group's VRAM block `ACT_PLE_EMB` and the
GEMVs read x from there (x group stride PF_GRP_SPAN); default PLE_TILE_LOG2 = 0 (bench script sweeps 0..3).

## 0082: 1024-token layer-major passes (`PF_GROUPS=256`)

The grouped MoE streams the experts' weights once per pass (~20 GB), so its cost is per pass, not per token; a 1024-token
pass halves that traffic against 512-token passes.  Limits lifted:

- `k_moe_bin`: 8192 pairs (LDS 0x8400: ids[8192] + padded counts at +0x8000), tile table 64 entries per expert thread,
  output layout `tile_expert[768]` at +0x900, `list[12032]` at +0x2000, `rowmap[8192]` moved to +0xE000
  (`k_moe_combine` / `verify_bin.py` / the standalone tests follow; `verify_bin.py` gains a 1024-token case).
- `REC_MAX` 16384 recorded dispatches per stage; `KSLOT_RING_END` 0x300000 and `ST_TOTAL_SIZE` 0x70000000 for `PF_GROUPS > 128`.
- `PF_N` assertion is now `<= 1024`.  Attention partials (`ATTN_KM_CAP`, 1.5 GiB) keep 256-group passes kernel-major up to
  ~8K of context; beyond that attention falls back to the serial path.

Build: `make clean && make NASM_EXTRA="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=256" build/qwen4_kfd`.
The default stays `PF_GROUPS=128` until the 256 build is measured.

## 0083: faster k_moe_bin

The binning kernel is one workgroup that scans every pair three times; with one serial LDS read (and wait) per element it
cost ~1 ms per layer at 8192 pairs.  The count and scatter scans now issue 8 LDS reads per wait (unrolled; requires
`n_pairs % 8 == 0`, always true: 8 pairs per token), and the scatter stores sit behind an `s_cbranch_vccz`: only the wave
owning the expert of a pair stores (about 1 in 8 elements per wave).  Results are bit-identical (`make test-bin`).

## 0085: dense GEMM token-tile split

`k_gemm_q4_0_nt` launched only M/64 workgroups (8..128 for the dense projections), each walking all token tiles of the
pass: on a 40-CU GPU most CUs idled and the others ran with 1-3 waves per SIMD, too few to hide latency (dense GEMMs were
209 ms of a 948 ms 985-token prefill).  Kernarg +0x34 is now `split_shift`: S = 2^shift workgroups share one 64-row block
and each walks ceil(n_tiles/S) consecutive token tiles (workgroup w -> row block w >> shift, split w & (S-1); empty splits
exit).  The driver doubles S (up to 16, and never beyond the tile count) until the grid has >= 256 workgroups.  Weights are
re-read S times, but neighbouring splits run concurrently and hit in L2/MALL.  Arithmetic per tile is unchanged (bit-identical).
`test_gemm` covers shifts 1, 2 (with empty splits), 1 and 3.

## 0086: group-batched small kernels in the kernel-major replay

After 0085 the remaining per-group kernels (`k_scale_silu`, `k_hc_pre_mix`, `k_hc_comb_norm`: 6 dispatches per group per
layer, 256 groups x 40 layers = ~60K tiny dispatches per 1024-token pass, a few microseconds of command-processor time each)
are the bulk of the SEG_PRE / SEG_FFN_A / FFN tail stages.  `k_*_g` builds (`-DGROUPED`, wrappers that `%include` the
plain source) take the group in the workgroup id (`wg = group * WPG + local`, WPG a power of two) and add
`group * kernarg[+0x70]` to every per-group pointer (the weights pointer of `k_hc_comb_norm` and null optional pointers are
left alone).  `pf_km_replay` issues ONE dispatch of group 0's record with the batched slot, `kernarg[+0x70] = PF_GRP_SPAN` and
`grid * G` threads, exactly like the batched GEMVs.  The plain kernels (decode, serial prefill) are unchanged.

## 0087: Q8_0 WMMA GEMM for the hyper-connection low-rank projections

The profile of the 1024-token engine (summed per-dispatch time) shows the two batched Q8_0 GEMVs of the hyper-connection
mixes (`k_gemv_q8_b4_k8192`: down, M=260 K=8192; `k_gemv_q8_b4_k256`: up, M=8192 K=256) at ~110 ms, which together with
`k_hc_comb_norm` / `k_hc_pre_mix` (bandwidth bound, ~40 ms each) is all of SEG_PRE + SEG_FFN_A.  The GEMV re-reads the 2 MB of
weights from L2 once per 4-token group.  `k_gemm_q8_0_nt` (derived from `k_gemm_q4_0_nt`: same tiling, LDS X tile, token-tile
split) reads them once per 16 tokens through int8 WMMA; the weights are loaded straight into the B operand (no unpack, no -8
offset term).  Weight rows are clamped to M-1 per lane, so M need not be a multiple of 64 (the padded Y columns need
y_stride >= 4 * roundup(M, 64): 2048 B for M=260).  `pf_km_replay` turns the recorded K8192 / K256 GEMV dispatches into one
GEMM for all tokens of the pass (falling back to the batched GEMV if the Y row would overflow).  The accumulation order
differs from the GEMV (fp32 rounding only); `make test-gemm8` checks against a float64 reference.

## 0088: masked padded-column stores in the Q8_0 GEMM

`k_gemm_q8_0_nt` recomputes row M-1 for the padded rows (the weight rows are clamped) and used to store those padded
columns too, which is only safe if the rest of the token's y row is free.  The stores are now masked with `exec`
(`s90` = lane mask `row_base + col < M`, saved from the clamp compare), so only the M real columns are written.  This
turned out not to be the cause of the small logit differences 0087 introduced (those are fp32 summation order, amplified by
activation requantisation and router top-k flips; the output stayed closer to the reference than before).

## 0089: Q5_K WMMA GEMM for the MTP eh_proj

Each prompt token of a layer-major pass also runs the KV-only step of the MTP block (blk.40) so the MTP KV cache is filled
(`qwen4_mtp_kv_rec` / `pf_mtp_kv_rows`).  Its biggest cost was `eh_proj` (Q5_K 2048 x 4096 = 5.8 MB) applied to the 4
hyper-connection streams of every token as four separate GEMVs: 4 x 5.8 MB of weights per token, ~7800 `GEMV_Q5K` dispatches
per 1000 tokens, ~80-100 ms of a ~840 ms prefill.

`k_gemm_q5k_nt` is the Q5_K counterpart of the Q8_0 GEMM (same tiling, LDS X tile, token-tile split, clamped rows, masked
stores).  A Q5_K super-block (256 elements, 176 B) is two K=128 halves of the loop.  Per sub-block j (32 elements) each lane
rebuilds its 16 q values (0..31) in registers (`(qs >> 4*(j&1)) & 0x0F0F0F0F | ((qh >> j) & 1) << 4`, via a shifted
`0x10101010` mask), the two K=16 WMMAs give the exact int32 dot, and the epilogue per element is
`acc += (d*sc_j) * (d_x * dot) + (-dmin*m_j) * s_x` (`s_x` = the Q8_1 `d*sum(q)` field; the min term replaces the `-8*s_x` of
Q4_0).  `sc_j`, `m_j` come from the 12 packed scale bytes with `v_bfe` (j < 4: 6-bit fields; j >= 4: nibble + two high bits
borrowed from the first 8 bytes).  K must be a multiple of 256; `make test-gemm5` checks M=2048 K=4096 N=32 (the real shape),
M=130 (clamped rows + the padded columns must stay untouched), M=64 K=256 and M=8192 K=256 with empty splits against a
float64 ggml-layout reference.

Engine: with `PF_GROUPS >= 8` (so the rounds of `pf_mtp_kv_rows` are multiples of 4 slots) `qwen4_mtp_kv_rec` records ONE
descriptor per token for the 4 streams (token stride 8192 B in y, 5120 B in x) instead of four GEMVs;
`pf_km_replay` (`.gemm5`) merges the descriptors of a round into a single GEMM: slot = group of 4 streams (stride
`PF_GRP_SPAN`), 4 slots = one 16-token tile, split shift as in the Q4_0 / Q8_0 drivers.  The weights are read once per round
of 8 tokens instead of 32 times.  `attn_k` / `attn_v` / the HC mix GEMVs of the MTP block are small and stay per token.

## 0090 - GDN norm/gate batched across the groups of a pass

`SEG_GDN_B` ran four dependent dispatches per group and layer (BA GEMV, conv4+SiLU, delta rule, norm/gate). The delta
rule has to stay serial over the groups (the recurrent state), but the norm/gate epilogue only reads the delta kernel's
pre-norm output of its own group, so in the layer-major prefill it now runs once per layer for all groups:
`k_gdn_norm_gate_q8_g` (`-DGROUPED` build of `k_gdn_norm_gate_q8`; workgroup = group*128 + t*32 + hv; out_q8 / qkv_conv / z are
offset by group * kernarg[+0x70] = PF_GRP_SPAN). The decode / MTP path (`SEG_GDN_B` outside the group loop) is unchanged.
Numerics are unchanged (same per-element math), so the batchcheck must be bit-identical to the 0089 reference.

## 0091 - prefill delta kernel stores only the last checkpoint

`k_delta128_b4_fast` writes a 2 MB state checkpoint per token (S_out[0..3]) because the MTP verify path rolls back to any
of them. In the layer-major prefill only S_out[3] is read (it is the next group's S_in and, for the last group, the
pass-end state), so `k_delta128_b4_pf` (`-DPF_LAST` build of the same source) branches per token: tokens 0..2 run pass B
without the 16 b128 stores. Pass B is now a macro (`PASS_B_REPS store`); the decode build is byte-identical to before.
Numerics unchanged (same math, only dead stores removed), so batchcheck must still match `ref_g256e.json` exactly.

## 0092 - BA projection and conv1d of all groups leave the serial GDN chain

After 0090/0091 the per-group chain of a GDN layer was BA GEMV -> conv4+SiLU -> delta. Only the delta rule is truly serial
(recurrent state). The BA GEMV is independent per group (`PF_FOR_GROUPS_KM SEG_GDN_BA`, replayed through the existing
`.batch` path). The conv1d (k=4) of group g only needs the three previous tokens' inputs, i.e. tokens 1..3 of group g-1's
QKVZ (group 0: the conv state the pass starts from), so `k_conv4_silu_pf` (`-DGROUPED` build of `k_conv4_silu_b4`;
workgroup = group*32 + wg) computes every group in one dispatch, reading the history straight from the neighbouring group's
QKVZ block, and only the last group stores one conv checkpoint (st_out[3] of its final target slot = the pass-end state).
Intermediate checkpoints were never read in the layer-major prefill (same argument as 0091). Numerics unchanged.
`SEG_GDN_B` now only runs the delta kernel per group when `GDN_NORM_DEFER` is set (prefill); decode keeps the full macro.

## 0093 - dense Q4_0 GEMM: two token tiles per pass over the weights

Skip-bench of the 0092 engine (985 tokens, 724 ms): dense GEMMs 176 ms, grouped MoE 195, GDN 77, FFN_A 61, attention 43,
SEG_PRE 41, router 38, FFN_C tail 35.  `tools/gemm_bench.sh` on gfx1151 (N=256): full 0.618 ms, no-math 0.582, no-W-load 0.483,
neither 0.153; the WMMA B conversion (`R35_WMMA_NOCONV`) is free (0.617).  So the kernel is bound by the weight-load path, not by
VALU: with Q4_0's 18-byte block stride every W load instruction (u16 d / b64 qs per lane, 16 rows) touches 16 cache lines for
8..16 useful bytes each, ~8 such instructions per K=128 step per wave, and each of the n_tiles token tiles re-issues them.
`k_gemm_q4_0_nt` now processes two token tiles (2i, 2i+1) per pass over the weights: one set of W loads and one nibble unpack per
block feed both tiles (LDS 2 x 2560 B, accumulators v8..15 and v88..95, tile-1 X prefetch v82..87 via v61/v62 = v6/v7 + tile stride).
An odd last tile is computed twice and its second copy is not stored.  Same per-element arithmetic and accumulation order: the output
is bit-identical.  The kernel outgrew its 4 KiB code slot on gfx1151 (4116 B) and moved to an 8 KiB slot (`KSLOT_GEMM_Q4_0_NT2`);
the dispatch asks for 5120 B of LDS (`test_gemm.asm` too).

## 0103: group-batching router / shared SwiGLU did not pay (reverted)

0102 batched `MOE_ROUTER` (9880 calls) and the shared-expert `SWIGLU` (9920 calls) over the groups of a pass.  The logits were bit-identical
(`tools/pf_equal_check.sh`), but the real prefill was not faster: ttft 694 -> 705 ms (985 tokens), 2653 -> 2707 ms (4035), 5381 -> 5590 ms
(7385), i.e. 2-4% slower.  Lesson: the per-dispatch table of the PLASM_PROFILE build syncs after every dispatch, so it overstates the cost
of tiny kernels; in the normal kernel-major replay they already overlap and are not the bottleneck.  Decide targets with the skip-bench
(tools/pf_skip_bench.sh, real overlapped time), not with summed per-dispatch microseconds.  `tools/pf_equal_check.sh` stays for future
"must not move any number" changes.

## 0106: repeated filler hid the real prefill cost; benchmark on real text

`plasm_serve.batchcheck` (and with it every prefill number quoted above: 1400-1500 tok/s) used ONE sentence repeated N times as the prompt.
With identical tokens the MoE router sends almost every token to the same few experts, so the grouped MoE streams a small part of the
~19.5 GB of expert weights per pass.  The same engine through the HTTP server with prompts cut from different words (`tools/api_bench.py`)
measured 841 / 1058 / 1110 tok/s at 960 / 3740 / 7440 tokens (server-side ttft 1035-1170 ms for 959 tokens against 694 ms in batchcheck), and loom-serve
(same machine, same prompts) 3444 / 4175 / 3968.  `batchcheck --corpus FILE`, `tools/api_bench.py --corpus FILE`, and `CORPUS=FILE` for
pf_skip_bench / pf_equal_check now use real text (e.g. `cat docs/*.md README.md > /tmp/corpus.txt`).  Decode through the server on natural text:
85 tok/s (2.2 tokens/step) against 99 for loom.

## 0115: the "slow on new text" effect was the lazily faulted PLE shard

Prefill of a prompt the machine had not seen before ran about 30% slower (about 1000 against 1400 tok/s on a 6.3K-token prompt), and the same
prompt run again, even in a new engine process, was fast.  Shard 2 (the 11.5 GiB per-layer token embedding table) was mapped with a plain
MAP_PRIVATE and read row by row for each prompt token, so every token id used for the first time cost an NVMe page-in.  The server always
sees new text, which is why it measured 890-1110 tok/s while a repeated batchcheck prompt measured 1390-1400.  Shard 2 is now mapped with
MAP_POPULATE (startup reads it into the page cache once); -DPLASM_NO_PLE_POPULATE restores the lazy mapping.
Earlier "friendly text" results (offset 0 of the corpus) were fast only because that text had been run before.
