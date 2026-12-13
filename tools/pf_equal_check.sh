#!/usr/bin/env bash
# A prefill change that must not move any number (batching dispatches, fusing launches): the new layer-major engine has to give
# bit-identical row-0 logits to a previously built one.  Runs OLD (--save) and NEW (--ref) through plasm_serve.batchcheck; every
# max|d| must print 0.0000 (same top-1, same drafts), only ttft / tok/s may change.
#   usage (from the repo root):  MD=... GGUF=... tools/pf_equal_check.sh /path/to/old_engine [REPEATS]
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
OLD=${1:?usage: tools/pf_equal_check.sh OLD_ENGINE [REPEATS]}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
BINS=${BINS:-/mnt/data/work/plasm-bins}
REPS=${2:-5,40,95,400,735}
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && \
  make NASM_EXTRA="-DPLASM_LAYER_MAJOR -DPLASM_GROUPED_MOE -DPLASM_KMAJOR -DPF_GROUPS=256" build/qwen4_kfd >/tmp/pfeq_build.log 2>&1 \
  && cp build/qwen4_kfd "$BINS/qwen4_new" ) || { echo "build failed (see /tmp/pfeq_build.log)"; exit 1; }
( cd "$ROOT/kernels/gfx1151/qwen4" && make clean >/dev/null 2>&1 && make >/dev/null 2>&1; true )
cd "$ROOT/serve"
echo "== OLD: $OLD"
python3 -m plasm_serve.batchcheck --engine "$OLD" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 ${CORPUS:+--corpus "$CORPUS"} --save /tmp/pfeq_old.json --engine-log /tmp/pfeq_old.log 2>&1 | tail -n 7
echo "== NEW vs OLD (all differences must be 0.0000)"
python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_new" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 ${CORPUS:+--corpus "$CORPUS"} --ref /tmp/pfeq_old.json --engine-log /tmp/pfeq_new.log 2>&1 | tail -n 7
