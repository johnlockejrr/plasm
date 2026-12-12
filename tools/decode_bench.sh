#!/bin/bash
# Decode benchmark for qwen4 engines: tokens/step and ms/step per prompt, repeats interleaved across binaries.
#   tools/decode_bench.sh MODEL_DIR REPEATS BIN [BIN...]
# Prompts: a high-entropy one (story), a predictable one (number list) and code.  Output per run:
#   binary | prompt | tok/s | ms/step | tokens/step
# Use the default (non-profile) engine; a -DPLASM_PROFILE build syncs after every dispatch and runs ~25% slower.
set -u
MD=${1:?model dir}; REPS=${2:?repeats}; shift 2
[ $# -ge 1 ] || { echo "usage: $0 MODEL_DIR REPEATS BIN [BIN...]"; exit 1; }
P_STORY="Write a long, detailed story about a lighthouse keeper and the sea."
P_LIST="List the numbers from 1 to 60 as English words, one per line."
P_CODE="Write a Python function that reads a CSV file and prints the sum of each numeric column, with comments."
for r in $(seq "$REPS"); do
  for b in "$@"; do
    for name in story list code; do
      case $name in story) p=$P_STORY;; list) p=$P_LIST;; code) p=$P_CODE;; esac
      line=$("$b" --model-dir "$MD" "$p" 2>/dev/null | grep -a "Decoded tokens") || continue
      echo "$line" | awk -v b="$(basename "$b")" -v n="$name" '{
        for (i = 1; i <= NF; i++) {
          if ($i == "(ms):") ms = $(i+1)
          if ($i == "steps:") st = $(i+1)
          if ($i == "x100):") sp = $(i+1) / 100
          if ($i == "(x100):") ts = $(i+1) / 100
        }
        printf "%-16s %-6s %7.1f tok/s %6.1f ms/step %5.2f tok/step\n", b, n, sp, ms / st, ts }'
    done
  done
done
