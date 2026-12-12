#!/bin/bash
# Times the 985-token prompt with the layer-1 PLE GEMV tiled over 1, 2, 4 and 8 groups (see docs/PREFILL_DESIGN.md, 0079).
# usage: tools/ple_tile_bench.sh   (run from the repo root; needs $MD and $GGUF, binaries are kept in $BINS)
set -e
BINS=${BINS:-/mnt/data/work/plasm-bins}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
for k in 0 1 2 3; do
  (cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null && make NASM_EXTRA="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=128 -DPLE_TILE_LOG2=$k" build/qwen4_kfd >/dev/null && cp build/qwen4_kfd "$BINS/qwen4_ple_t$k")
  echo "== tile 2^$k groups =="
  (cd "$ROOT/serve" && python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_ple_t$k" --model-dir "$MD" --gguf "$GGUF" --repeats 95 --extra 0 --engine-log /tmp/ple_t$k.log | tail -1)
done
(cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null && make >/dev/null)
