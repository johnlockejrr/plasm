#!/usr/bin/env bash
# Does unordered wave launch (dispatch initiator ORDER_MODE, bit 6; PAL/RADV/RadeonSI set it) speed up prefill on varied text?
# Builds the layer-major engine twice from the same sources (A = current 0x8005, B = -DPLASM_DISPATCH_INIT=0x8045), checks that B gives
# identical logits, then alternates A/B on ~6.5K-token prompts from corpus offsets 0 and 5000 with power/clock samples.
#   usage (repo root):  MD=... GGUF=... [CORPUS=/tmp/corpus.txt] tools/order_bench.sh [ROUNDS=3]
set -u
: "${MD:?}"; : "${GGUF:?}"
ROOT=$(cd "$(dirname "$0")/.." && pwd); BINS=${BINS:-/mnt/data/work/plasm-bins}; N=${1:-3}; CORPUS=${CORPUS:-/tmp/corpus.txt}
F="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=256"
build() {  # name extra
  ( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make NASM_EXTRA="$F $2" build/qwen4_kfd >/tmp/order_build_$1.log 2>&1 && cp build/qwen4_kfd "$BINS/qwen4_$1" ) \
    || { echo "build $1 failed (see /tmp/order_build_$1.log)"; exit 1; }
}
build ordA ""
build ordB "-DPLASM_DISPATCH_INIT=0x8045"
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
cd "$ROOT/serve"
echo "== correctness: B vs A (all diffs must be 0.0000)"
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_ordA" --model-dir "$MD" --gguf "$GGUF" --repeats 20,95 --extra 0,1 --corpus "$CORPUS" --save /tmp/ord_A.json >/dev/null 2>&1
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_ordB" --model-dir "$MD" --gguf "$GGUF" --repeats 20,95 --extra 0,1 --corpus "$CORPUS" --ref /tmp/ord_A.json 2>&1 | tail -n 4
cd "$ROOT"
for off in 0 5000; do
  echo "== offset $off (first A run warms the page cache)"
  OFFSET=$off CORPUS="$CORPUS" tools/ab_repeat.sh "$BINS/qwen4_ordA" "$BINS/qwen4_ordB" "$N" 400
done
