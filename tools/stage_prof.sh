#!/usr/bin/env bash
# Where does the REAL (overlapped, intact-data) layer-major prefill time go?  Builds the engine with -DPLASM_PROFILE -DPLASM_STAGE_PROF (the
# GPU is synced only at stage boundaries, not after every dispatch, and no stage is skipped), runs one prompt of real text and prints the
# per-stage table (STG_PRE, STG_MIXER, STG_FFN_A, STG_ROUTER, STG_MOE, STG_TAIL, STG_GEMM = all dense projections, STG_OTHER).
#   usage (from the repo root):  CORPUS=/tmp/corpus.txt MD=... GGUF=... tools/stage_prof.sh [REPEATS=400]
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
CORPUS=${CORPUS:-/tmp/corpus.txt}
[ -f "$CORPUS" ] || { echo "no corpus: cat docs/*.md README.md > /tmp/corpus.txt"; exit 1; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BINS=${BINS:-/mnt/data/work/plasm-bins}
REPS=${1:-400}
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && \
  make NASM_EXTRA="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=256 -DPLASM_PROFILE -DPLASM_STAGE_PROF" build/qwen4_kfd >/tmp/stage_build.log 2>&1 \
  && cp build/qwen4_kfd "$BINS/qwen4_stage" ) || { echo "build failed (see /tmp/stage_build.log)"; exit 1; }
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
cd "$ROOT/serve"
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_stage" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 --corpus "$CORPUS" \
  --engine-log /tmp/stage.log 2>&1 | tail -n 2
sed -i 's/PROFBEGIN/\nPROFBEGIN/g' /tmp/stage.log
python3 -m plasm_serve.profreport /tmp/stage.log | grep -E "^prefill|^kernel|STG_" 
