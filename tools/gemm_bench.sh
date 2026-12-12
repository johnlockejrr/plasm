#!/usr/bin/env bash
# What limits the dense prefill GEMM k_gemm_q4_0_nt?  Builds the standalone test with parts of the kernel left out
# (results are wrong in the reduced variants, only the bench lines matter) and prints the benchmark of each.
#   usage (from the repo root):  tools/gemm_bench.sh
set -u
cd "$(dirname "$0")/../kernels/gfx1151/qwen4" || exit 1
for v in "" "-DGEMM_NO_MATH" "-DGEMM_NO_WLOAD" "-DGEMM_NO_MATH -DGEMM_NO_WLOAD"; do
  echo "== variant: ${v:-full kernel}"
  rm -rf build
  make KEXTRA="$v" test-gemm 2>&1 | grep -E "^bench|PASS|FAIL|rror"
done
rm -rf build
