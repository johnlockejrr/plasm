#!/usr/bin/env python3
"""verify_comb.py - oracle + benchmark report for k_moe_bin (rowmap) -> k_moe_combine (test_comb.asm).

  python3 verify_comb.py --gen     # writes build/comb_in.bin
  ./build/test_comb                # runs on the GPU (needs /dev/kfd)
  python3 verify_comb.py --check   # compares build/comb_out.bin, prints timing of build/comb_time.bin
  python3 verify_comb.py --selftest
Case A: N=40 tokens, 12 experts, random O rows and weights; out[t] = sum_slot w * O[rowmap[pair]] (slot order).
Cases B/C: N=256 / 512 over 256 experts, timing only (zero data).
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

from verify_bin import oracle as bin_oracle, ROWMAP_OFF
import verify_gu as gu

NOUT = 2048
CASE_A, CASE_B, CASE_C = gu.CASE_A, gu.CASE_B, gu.CASE_C
FILE_W, FILE_O, O_ROWS = 0xC040, 0x10040, 512
IN_BYTES = FILE_O + O_ROWS * NOUT * 4


def gen():
    rng = np.random.default_rng(20261214)
    Path("build").mkdir(exist_ok=True)
    blob = bytearray(IN_BYTES)
    hdr = struct.pack("<6I", CASE_A["N"] * 8, CASE_A["N"], CASE_B["N"] * 8, CASE_B["N"], CASE_C["N"] * 8, CASE_C["N"])
    blob[0:len(hdr)] = hdr
    blob[0x40:0x40 + 16384] = gu.make_ids(rng, **CASE_A).tobytes()
    blob[0x4040:0x4040 + 16384] = gu.make_ids(rng, **CASE_B).tobytes()
    blob[0x8040:0x8040 + 16384] = gu.make_ids(rng, **CASE_C).tobytes()
    w = rng.uniform(0.0, 0.3, size=4096).astype(np.float32)
    blob[FILE_W:FILE_W + 16384] = w.tobytes()
    o = rng.normal(0, 1.0, size=(O_ROWS, NOUT)).astype(np.float32)
    blob[FILE_O:FILE_O + o.nbytes] = o.tobytes()
    Path("build/comb_in.bin").write_bytes(bytes(blob))
    print("wrote build/comb_in.bin (%d bytes)" % len(blob))


def expected(data):
    N = CASE_A["N"]
    ids = np.frombuffer(data, dtype=np.uint32, count=4096, offset=0x40)
    binout = bin_oracle(N * 8, ids)
    rowmap = np.frombuffer(binout, dtype=np.uint32, count=N * 8, offset=ROWMAP_OFF)
    w = np.frombuffer(data, dtype=np.float32, count=N * 8, offset=FILE_W).astype(np.float64)
    o = np.frombuffer(data, dtype=np.float32, count=O_ROWS * NOUT, offset=FILE_O).reshape(O_ROWS, NOUT).astype(np.float64)
    ref = np.zeros((N, NOUT))
    for t in range(N):
        for s in range(8):
            ref[t] += w[t * 8 + s] * o[rowmap[t * 8 + s]]
    return ref


def check():
    data = Path("build/comb_in.bin").read_bytes()
    ref = expected(data)
    N = CASE_A["N"]
    got = np.frombuffer(Path("build/comb_out.bin").read_bytes(), dtype=np.float32, count=N * NOUT).reshape(N, NOUT)
    scale = np.abs(ref).max()
    err = np.abs(got.astype(np.float64) - ref).max()
    print("out: max|ref| = %.4g, max abs err = %.3g (%.2e of max)" % (scale, err, err / scale))
    t = Path("build/comb_time.bin")
    if t.exists():
        ns_b, iters, ns_c = struct.unpack("<3Q", t.read_bytes()[:24])
        for label, case, ns in (("N=256", CASE_B, ns_b), ("N=512", CASE_C, ns_c)):
            nbytes = case["N"] * (8 + 1) * NOUT * 4
            print("bench %s %.1f us / dispatch, %.1f GB/s (reads 8 rows + writes 1 row per token)"
                  % (label, ns / iters / 1e3, nbytes * iters / ns))
    ok = err / scale < 2e-6
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def selftest():
    rng = np.random.default_rng(3)
    ids = gu.make_ids(rng, **CASE_A)
    o = bin_oracle(CASE_A["N"] * 8, ids)
    n_tiles, total = struct.unpack_from("<II", o, 0)
    rowmap = np.frombuffer(o, dtype=np.uint32, count=CASE_A["N"] * 8, offset=ROWMAP_OFF)
    rows = np.frombuffer(o, dtype=np.uint32, count=total, offset=0x2000)
    assert all(rows[rowmap[i]] == i for i in range(CASE_A["N"] * 8)) and total <= O_ROWS
    print("selftest OK (padded rows %d)" % total)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.gen:
        gen()
    elif a.check:
        sys.exit(check())
    else:
        ap.print_help()
