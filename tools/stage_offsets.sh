#!/usr/bin/env bash
# Which stage gets slower on "unfriendly" text?  Runs the existing stage-timer engine (qwen4_stage, built by tools/stage_prof.sh) on ~6.5K-token
# prompts from several corpus offsets (a throwaway run first to warm the page cache), prints the per-stage ms and the GPU power/clock.
#   usage (repo root):  MD=... GGUF=... [CORPUS=...] tools/stage_offsets.sh [REPEATS=400] [OFFSETS="0 5000 10000"]
set -u
: "${MD:?}"; : "${GGUF:?}"
CORPUS=${CORPUS:-/tmp/corpus.txt}; REPS=${1:-400}; OFFS=${2:-"0 5000 10000"}
BINS=${BINS:-/mnt/data/work/plasm-bins}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HW=""; for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = amdgpu ] && HW=$h; done
sample() { while true; do p=$(cat "$HW/power1_input" 2>/dev/null || cat "$HW/power1_average" 2>/dev/null || echo 0); f=$(cat "$HW/freq1_input" 2>/dev/null || echo 0); echo "$((p/1000000)) $((f/1000000))" >> "$1"; sleep 0.5; done; }
cd "$ROOT/serve"
for off in 0 $OFFS; do
  rm -f /tmp/so_hw.txt; touch /tmp/so_hw.txt
  [ -n "$HW" ] && { sample /tmp/so_hw.txt & SP=$!; }
  python3 -m plasm_serve.batchcheck --engine "$BINS/qwen4_stage" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 --corpus "$CORPUS" \
    --offset "$off" --engine-log /tmp/so.log 2>&1 | tail -n 1 | sed "s/^/offset $off: /"
  [ -n "$HW" ] && { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
  awk '{p+=$1; if($1>pm)pm=$1; f+=$2; n++} END{if(n) printf "   power avg %.0f max %.0f W, clock avg %.0f MHz\n", p/n, pm, f/n}' /tmp/so_hw.txt
  sed -i 's/PROFBEGIN/\nPROFBEGIN/g' /tmp/so.log
  python3 -m plasm_serve.profreport /tmp/so.log | grep -E "STG_" | sed 's/^/   /'
done
