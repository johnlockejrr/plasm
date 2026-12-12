#!/usr/bin/env bash
# Noise floor of the row-0 logit comparison: the baseline engine built with a different pass size (PF_GROUPS=128 instead of 256)
# changes only fp32 summation order / tile splits, so its max|dlogit| against the PF_GROUPS=256 baseline (saved by
# tools/attn_wmma_check.sh in /tmp/attn_base.json) is the level any harmless change shows.  Compare it with the WMMA numbers.
#   usage (from the repo root):  MD=... GGUF=... tools/attn_noise_floor.sh [REPEATS]     (run attn_wmma_check.sh first, same REPEATS)
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BINS=${BINS:-/mnt/data/work/plasm-bins}
REPS=${1:-5,40,95,400,735}
[ -f /tmp/attn_base.json ] || { echo "run tools/attn_wmma_check.sh first (it writes /tmp/attn_base.json)"; exit 1; }
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && \
  make NASM_EXTRA="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=128" build/qwen4_kfd >/tmp/attn_build_pf128.log 2>&1 \
  && cp build/qwen4_kfd "$BINS/qwen4_attn_base128" ) || { echo "build failed (see /tmp/attn_build_pf128.log)"; exit 1; }
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
cd "$ROOT/serve"
echo "== baseline PF_GROUPS=128 vs baseline PF_GROUPS=256 (noise floor)"
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_attn_base128" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 \
  --ref /tmp/attn_base.json --engine-log /tmp/attn_base128.log 2>&1 | tail -n 12
