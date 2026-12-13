#!/usr/bin/env bash
# Does prefill speed depend on WHICH real text is in the prompt?  One engine, ~6.7K-token prompts taken from different places
# of the corpus (batchcheck --offset), one batchcheck process (one engine start), same prompt length each time.
#   OFFSETS="5000 5000 2500 5000" overrides the order of the runs (each run is a fresh engine process).
#   usage (repo root):  MD=... GGUF=... [CORPUS=/tmp/corpus.txt] tools/offset_sweep.sh ENGINE [REPEATS=400]
set -u
: "${MD:?}"; : "${GGUF:?}"
E=${1:?usage: tools/offset_sweep.sh ENGINE [REPEATS]}; REPS=${2:-400}; CORPUS=${CORPUS:-/tmp/corpus.txt}
cd "$(dirname "$0")/../serve"
for off in ${OFFSETS:-0 0 2500 5000 7500 10000 12500 0}; do
  out=$(python3 -m plasm_serve.batchcheck --engine "$E" --model-dir "$MD" --gguf "$GGUF" --repeats "$REPS" --extra 0 --corpus "$CORPUS" --offset $off 2>&1 | tail -n 1)
  echo "offset $off: $out"
done
