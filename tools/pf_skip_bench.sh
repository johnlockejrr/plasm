#!/usr/bin/env bash
# Where does the layer-major prefill pass spend its real (overlapped) time?
# Builds the engine once per PLASM_PF_SKIP mask (one prefill stage left out per build; outputs are garbage, only the
# time matters) and prints the prefill time per prompt (REPS, default ~985 and ~4035 tokens). Binaries: qwen4_skipw<PFG>_<mask>.
#   usage (from the repo root):  tools/pf_skip_bench.sh   [MD=... GGUF=... must be exported]
# Ctrl-C to stop; never kill -9 (it wedges the GPU).
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BINS=${BINS:-/mnt/data/work/plasm-bins}
PFG=${PFG:-256}      # 4-token groups per pass (256 = 1024-token passes); skip binaries are named per PFG
REPS=${REPS:-95,400}   # ~985 and ~4035-token prompts (linear part dominates; the WMMA attention is the default since 0099)
BASE="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=$PFG"
declare -A NAME=( [0]="nothing skipped" [1]="dense GEMMs" [2]="SEG_PRE" [4]="GDN recurrence" [8]="attention" \
                  [16]="FFN_A" [32]="router+topk (FFN_B)" [64]="grouped MoE" [128]="FFN_C tail" )
# CORPUS=/tmp/corpus.txt: real text as the prompt filler (see batchcheck --corpus)
MASKS=${MASKS:-0 1 2 4 8 16 32 64 128}   # e.g. MASKS="0 64" for just the total and the grouped MoE
for m in $MASKS; do
  bin=$BINS/qwen4_skipw${PFG}_$m
  if [ ! -x "$bin" ]; then
    ( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && \
      make NASM_EXTRA="$BASE -DPLASM_PF_SKIP=$m" build/qwen4_kfd >/tmp/skip_build_$m.log 2>&1 && cp build/qwen4_kfd "$bin" ) \
      || { echo "build failed for mask $m (see /tmp/skip_build_$m.log)"; continue; }
  fi
  echo "== skip mask $m: ${NAME[$m]}"
  ( cd "$ROOT/serve" && python3 -m plasm_serve.batchcheck --engine "$bin" --model-dir "$MD" --gguf "$GGUF" \
      --repeats "$REPS" --extra 0 ${CORPUS:+--corpus "$CORPUS"} --save /tmp/skip_$m.json --engine-log /tmp/skip_$m.log 2>&1 | grep -E "recorded|Error" )
done
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
