#!/bin/bash
# Which barrier/cache setting makes the qwen4 engine deterministic on gfx1151?
# usage: toolchain/gcr_experiment.sh <model-dir> <first-shard.gguf> [runs]
set -u
MODEL_DIR=$1; GGUF=$2; RUNS=${3:-8}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
Q=$ROOT/kernels/gfx1151/qwen4
declare -A V
V[0-default]=""
V[1-barrier-everywhere]="-DPLASM_BAR_ALL"
V[2-add-GL1-invalidate]="-DPLASM_GCR_BAR=0x000103C0 -DPLASM_GCR_SYS=0x0001C3F1"
V[3-both]="-DPLASM_BAR_ALL -DPLASM_GCR_BAR=0x000103C0 -DPLASM_GCR_SYS=0x0001C3F1"
for k in $(printf '%s\n' "${!V[@]}" | sort); do
  echo "=================== $k  (${V[$k]:-no flags})"
  (cd "$Q" && rm -f build/kfd.o build/qwen4_kfd && make NASM_EXTRA="${V[$k]}" >/dev/null 2>&1) || { echo "build failed"; continue; }
  (cd "$ROOT/serve" && python3 -m plasm_serve.determinism --engine "$Q/build/qwen4_kfd" \
      --model-dir "$MODEL_DIR" --gguf "$GGUF" --runs "$RUNS" | grep -E "distinct|VERDICT")
done
# leave the default build in place
(cd "$Q" && rm -f build/kfd.o build/qwen4_kfd && make >/dev/null 2>&1)
