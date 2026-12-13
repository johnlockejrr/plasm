#!/usr/bin/env bash
# Run-to-run variance and A/B check on real text: alternates engines A and B, N rounds, one ~6.7K-token prompt each (batchcheck --corpus),
# and samples the GPU's power / clock (amdgpu hwmon) while it runs.  Same-machine, one process at a time.
#   usage (from the repo root):  CORPUS=/tmp/corpus.txt MD=... GGUF=... tools/ab_repeat.sh ENGINE_A ENGINE_B [ROUNDS=3] [REPEATS=400]
set -u
: "${MD:?export MD first}"; : "${GGUF:?export GGUF first}"
A=${1:?usage: tools/ab_repeat.sh ENGINE_A ENGINE_B [ROUNDS] [REPEATS]}; B=${2:?}
N=${3:-3}; REPS=${4:-400}
CORPUS=${CORPUS:-/tmp/corpus.txt}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HW=""
[ -n "${NOSAMPLE:-}" ] || \
for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = amdgpu ] && HW=$h; done
sample() {   # file: "power_W clock_MHz" every 0.5 s until killed
  while true; do
    p=$(cat "$HW/power1_input" 2>/dev/null || cat "$HW/power1_average" 2>/dev/null || echo 0)
    f=$(cat "$HW/freq1_input" 2>/dev/null || echo 0)
    echo "$((p/1000000)) $((f/1000000))" >> "$1"; sleep 0.5
  done
}
cd "$ROOT/serve"
for i in $(seq 1 "$N"); do
  for e in "$A" "$B"; do
    rm -f /tmp/ab_hw.txt; touch /tmp/ab_hw.txt
    if [ -n "$HW" ]; then sample /tmp/ab_hw.txt & SP=$!; fi
    out=$(python3 -m plasm_serve.batchcheck --engine "$e" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 --corpus "$CORPUS" --offset "${OFFSET:-0}" 2>&1 | tail -n 1)
    [ -n "$HW" ] && { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
    hw=$(awk '{p+=$1; if($1>pm)pm=$1; f+=$2; n++} END{if(n) printf "power avg %.0f max %.0f W, clock avg %.0f MHz (%d samples)", p/n, pm, f/n, n}' /tmp/ab_hw.txt)
    echo "round $i  $(basename $e): $out   [$hw]"
  done
done
