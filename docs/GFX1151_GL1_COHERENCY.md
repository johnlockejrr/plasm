# gfx1151: GL1 invalidate is required between dependent dispatches

**Symptom.** On Strix Halo the qwen4 engine was not deterministic: the same prompt gave different
first-token logits on every run (differences up to ~10), different answers, garbled digits in
quoted prompts.  Short prompts mostly passed.  It was present before any serve-mode work.

**Cause.** The barrier / system-barrier `ACQUIRE_MEM` packets used the RDNA4 cache-control words
(`0x000101C0`, `0x0001C1C1`).  RDNA3.5 has a GL1 cache that RDNA4 does not; without `GL1_INV`
(GCR_CNTL bit 9) a dispatch could read stale lines of buffers rewritten since the previous token
(host-written embedding and n-gram rows, activations).

**Fix.** gfx1151 uses `0x000103C0` (barrier) and `0x0001C3F1` (system), see
`toolchain/port_gfx1201_to_gfx1151.py`.  gfx1201 is unchanged.

**Evidence.** `python3 -m plasm_serve.determinism` (same prompt, 8 runs, logits compared bit for bit):
stock = 8 distinct results after prefill and after the first verify step; with the extra bit =
1 distinct result in both.  Forcing a barrier on every dispatch (`-DPLASM_BAR_ALL`) alone did not help,
so no barrier flag is missing.  `toolchain/gcr_experiment.sh` reproduces the comparison.
