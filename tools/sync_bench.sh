#!/usr/bin/env bash
# Does syncing the GPU at the stage boundaries of the layer-major prefill make it faster?  (tools/stage_prof.sh showed 4.8 s for a 6735-token
# real-text prompt where the normal engine needs 7.0 s; the only difference is ~7 syncs per layer plus the timer.)
# Builds A = normal layer-major, B = + -DPLASM_STAGE_SYNC (sync at the stage boundaries), C = B + -DPLASM_STAGE_SYNC_GEMM (also after every dense GEMM)
# and runs plasm_serve.batchcheck on real text with each.  B and C do the same arithmetic: all logit differences vs A must be 0.0000.
#   usage (from the repo root):  CORPUS=/tmp/corpus.txt MD=... GGUF=... tools/sync_bench.sh [REPEATS=95,400]
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
CORPUS=${CORPUS:-/tmp/corpus.txt}
[ -f "$CORPUS" ] || { echo "no corpus: cat docs/*.md README.md > /tmp/corpus.txt"; exit 1; }
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BINS=${BINS:-/mnt/data/work/plasm-bins}
REPS=${1:-95,400}
BASE="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=256"
build() {   # name flags
  ( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make NASM_EXTRA="$2" build/qwen4_kfd >/tmp/sync_build_$1.log 2>&1 \
    && cp build/qwen4_kfd "$BINS/$1" ) || { echo "build of $1 failed (see /tmp/sync_build_$1.log)"; exit 1; }
}
build qwen4_syncA "$BASE"
build qwen4_syncB "$BASE -DPLASM_STAGE_SYNC"
build qwen4_syncC "$BASE -DPLASM_STAGE_SYNC -DPLASM_STAGE_SYNC_GEMM"
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
cd "$ROOT/serve"
echo "== A: normal"
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_syncA" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 --corpus "$CORPUS" --save /tmp/sync_A.json --engine-log /tmp/sync_A.log 2>&1 | tail -n 3
for v in B C; do
  echo "== $v vs A (differences must be 0.0000)"
  python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_sync$v" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 --corpus "$CORPUS" --ref /tmp/sync_A.json --engine-log /tmp/sync_$v.log 2>&1 | tail -n 3
done
