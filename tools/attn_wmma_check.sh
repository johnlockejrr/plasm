#!/usr/bin/env bash
# WMMA flash-attention prefill (-DPLASM_ATTN_WMMA, gfx1151): accuracy and speed against the split-KV VALU attention.
# Builds two layer-major engines (same flags, +/- PLASM_ATTN_WMMA), runs plasm_serve.batchcheck cold on the baseline (--save)
# and on the WMMA build (--ref: max|dlogit| of the first decode step and whether top-1 agrees), prints the time to first token.
#   usage (from the repo root):  MD=... GGUF=... tools/attn_wmma_check.sh [REPEATS]      (default 5,40,95,400,735 ~ 0.1K..7.6K tokens)
# Ctrl-C to stop; never kill -9 (it wedges the GPU).
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BINS=${BINS:-/mnt/data/work/plasm-bins}
REPS=${1:-5,40,95,400,735}
BASE="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=256"
build() {   # name flags
  ( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make NASM_EXTRA="$2" build/qwen4_kfd >/tmp/attn_build_$1.log 2>&1 \
    && cp build/qwen4_kfd "$BINS/$1" ) || { echo "build of $1 failed (see /tmp/attn_build_$1.log)"; exit 1; }
}
build qwen4_attn_base "$BASE -DPLASM_NO_ATTN_WMMA"
build qwen4_attn_wmma "$BASE"
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
cd "$ROOT/serve"
echo "== baseline (k_gqa_split8 + k_gqa_combine)"
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_attn_base" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 \
  --save /tmp/attn_base.json --engine-log /tmp/attn_base.log 2>&1 | tail -n 12
echo "== WMMA flash attention, compared with the baseline"
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_attn_wmma" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 \
  --ref /tmp/attn_base.json --engine-log /tmp/attn_wmma.log 2>&1 | tail -n 12
