# Profiling the qwen4 engine

## Prefill (per-kernel table)

Build the engine with the profiler and run any prompt through `--serve` (or the CLI):

    cd kernels/gfx1151/qwen4
    make clean && make NASM_EXTRA=-DPLASM_PROFILE

The engine log then holds one `PROFBEGIN ... PROFEND` block per request (prefill only). Turn it into a table:

    cd serve
    python3 -m plasm_serve.profreport /tmp/engine.log          # the request that prefilled the most tokens

Every dispatch in a profile build is followed by a `kfd_sync` and timed with `CLOCK_MONOTONIC`, so the build is
slower than normal (prefill takes longer; only the ratios matter) and each row is enqueue + GPU time + sync latency.
The report estimates the fixed per-dispatch cost from the cheapest frequently-called kernel and shows a "GPU est."
column with it removed; "host/other" is wall time outside every dispatch.

Combine with `-DPLASM_NO_BATCH_PREFILL` to profile the single-token prefill path.

## Decode

The same build also profiles the decode loop (one `PROFBEGIN decode` block per request). Report it with

    python3 -m plasm_serve.profreport /tmp/engine.log --kind decode

It prints tokens per engine step, wall ms per step, dispatches per step and the time per step outside any dispatch
(host work plus the round trip to the Python frontend in serve mode).

## Findings (Strix Halo, Qwen4-35B-A3B Q4_K_M, 1035-token prompt, 4-token batches, profile build)

Wall 8.56 s in the profile build (about 6.1 s in the normal build, ~170 tok/s); 337k dispatches (325 per prompt token).

| share of wall | category |
|---|---|
| 42.5% | linear layers (GEMV: Q4_0 B4 fast, BF16, Q5_K, Q8, F32; LM head) |
| 35.7% | MoE experts and router (GU/DN B128 kernels dominate) |
| 10.0% | hyper-connections |
| 4.8% | GDN conv/delta |
| 4.4% | attention (split-KV) |
| 2.2% | copies and other |

* Weight-reading kernels are ~78% of prefill: with 4 tokens per pass every pass re-reads the weights. Large-batch
  prefill (more tokens per weight read, WMMA GEMM-style kernels, expert-grouped MoE) is the main lever.
* The single-token MTP step that fills the blk.40 KV rows (one per prompt token) ran the whole layer (attention, FFN,
  MoE) although only K and V are needed. Prompt positions now use `do_lm_head = 2` (KV only); build with
  `-DPLASM_NO_MTP_KV_ONLY` for the old behaviour.
* Each dispatch costs a few microseconds of fixed overhead; fewer, fatter dispatches help too.

## Stage timer (real overlapped time, 0107)

The per-dispatch profile syncs after every dispatch, which both hides the overlap of the many tiny per-group kernels and, on real text,
disagrees with the stage skip bench (that one changes the data: a skipped stage makes the rest run on garbage, with different MoE routing and,
because the chip is power limited, different clocks).  `tools/stage_prof.sh` builds with `-DPLASM_PROFILE -DPLASM_STAGE_PROF`: dispatches run
as in the normal engine, the GPU is synced only at the stage boundaries of the layer loop (`STG n` in main.asm) and the elapsed time is charged to
the stage that was running.  Rows `STG_PRE / MIXER / FFN_A / ROUTER / MOE / TAIL / GEMM / OTHER`; GEMM is every dense Q4_0 projection
(wrapped separately), the others exclude it.  Use real text (`CORPUS=/tmp/corpus.txt`), never repeated filler.

Result (6735-token real-text prompt, same engine otherwise): per-dispatch-synced profile 7.0 s, normal engine 7.0 s, stage timer 4.8 s (1395 tok/s).
Stage shares of that 4.8 s: MoE 28%, dense GEMMs 23%, mixer (GDN recurrence/conv + attention) 16%, SEG_PRE 11%, FFN_A 9%, other 4%, tail 3%, router 2%.
The speedup from syncing at stage boundaries is itself the finding: `-DPLASM_STAGE_SYNC` (sync only) and `-DPLASM_STAGE_SYNC_GEMM` (also after every dense
GEMM) isolate it, `tools/sync_bench.sh` compares them with the normal engine.
