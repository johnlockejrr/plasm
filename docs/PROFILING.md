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
