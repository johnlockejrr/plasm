#!/usr/bin/env bash
# Where does the layer-major prefill pass spend its real (overlapped) time?
# Builds the engine once per PLASM_PF_SKIP mask (one prefill stage left out per build; outputs are garbage, only the
# time matters) and prints the prefill time for a ~435-token and a ~985-token prompt.
#   usage (from the repo root):  tools/pf_skip_bench.sh   [MD=... GGUF=... must be exported]
# Ctrl-C to stop; never kill -9 (it wedges the GPU).
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BINS=${BINS:-/mnt/data/work/plasm-bins}
PFG=${PFG:-256}      # 4-token groups per pass (256 = 1024-token passes); skip binaries are named per PFG
BASE="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=$PFG"
declare -A NAME=( [0]="nothing skipped" [1]="dense GEMMs" [2]="SEG_PRE" [4]="GDN recurrence" [8]="attention" \
                  [16]="FFN_A" [32]="router+topk (FFN_B)" [64]="grouped MoE" [128]="FFN_C tail" )
for m in 0 1 2 4 8 16 32 64 128; do
  bin=$BINS/qwen4_skip${PFG}_$m
  if [ ! -x "$bin" ]; then
    ( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && \
      make NASM_EXTRA="$BASE -DPLASM_PF_SKIP=$m" build/qwen4_kfd >/tmp/skip_build_$m.log 2>&1 && cp build/qwen4_kfd "$bin" ) \
      || { echo "build failed for mask $m (see /tmp/skip_build_$m.log)"; continue; }
  fi
  echo "== skip mask $m: ${NAME[$m]}"
  ( cd "$ROOT/serve" && python3 -m plasm_serve.batchcheck --engine "$bin" --model-dir "$MD" --gguf "$GGUF" \
      --repeats 40,95 --extra 0 --save /tmp/skip_$m.json --engine-log /tmp/skip_$m.log 2>&1 | grep -E "recorded|Error" )
done
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
