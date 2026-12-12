#!/usr/bin/env python3
"""verify_bin.py - oracle for k_moe_bin (test_bin.asm).

  python3 verify_bin.py --gen       # writes build/bin_in.bin
  ./build/test_bin                  # runs on the GPU (needs /dev/kfd)
  python3 verify_bin.py --check     # compares build/bin_out.bin
  python3 verify_bin.py --selftest  # oracle sanity only (no GPU)

Cases (token count N, 8 distinct experts per token like a real top-8):
  0: N=6    1: N=64    2: N=256    3: N=512, 4: N=1024 skewed (experts 0..3 chosen by every token -> N entries each)
Expected output (see k_moe_bin.asm): n_tiles, total_rows, count[256], off[256], tile_expert[], list[] with
ascending pair index per expert, 0xFFFFFFFF padding to a multiple of 16, and zeros everywhere else.
"""
import argparse
import random
import struct
import sys
from pathlib import Path

import numpy as np

CASES = [6, 64, 256, 512, 1024]
OUT_CASE = 0x16000
ROWMAP_OFF = 0xE000
LIST_OFF, TILE_OFF, OFF_OFF, CNT_OFF = 0x2000, 0x900, 0x500, 0x100
LIST_MAX = 12032


def make_ids(n_tok, case, rng):
    ids = np.zeros(8192, dtype=np.uint32)
    for t in range(n_tok):
        if case >= 3:
            rest = rng.sample(range(4, 256), 4)
            sel = [0, 1, 2, 3] + rest
            rng.shuffle(sel)
        else:
            sel = rng.sample(range(256), 8)
        ids[t * 8:(t + 1) * 8] = sel
    ids[n_tok * 8:] = 0xDEADBEEF          # unused tail must be ignored
    return ids


def oracle(n_pairs, ids):
    lists = [[] for _ in range(256)]
    for i in range(n_pairs):
        lists[int(ids[i])].append(i)
    cnt = [len(l) for l in lists]
    pc = [(c + 15) & ~15 for c in cnt]
    off = [sum(pc[:e]) for e in range(256)]
    total = sum(pc)
    out = bytearray(OUT_CASE)
    struct.pack_into("<II", out, 0, total // 16, total)
    struct.pack_into("<256I", out, CNT_OFF, *cnt)
    struct.pack_into("<256I", out, OFF_OFF, *off)
    tiles = []
    for e in range(256):
        tiles += [e] * (pc[e] // 16)
    struct.pack_into("<%dI" % len(tiles), out, TILE_OFF, *tiles)
    rows = [0xFFFFFFFF] * total
    for e in range(256):
        for r, i in enumerate(lists[e]):
            rows[off[e] + r] = i
    struct.pack_into("<%dI" % total, out, LIST_OFF, *rows)
    for r, i in enumerate(rows):
        if i != 0xFFFFFFFF:
            struct.pack_into("<I", out, ROWMAP_OFF + 4 * i, r)
    return bytes(out)


def gen():
    rng = random.Random(7)
    Path("build").mkdir(exist_ok=True)
    blob = bytearray(struct.pack("<%dI" % len(CASES), *[n * 8 for n in CASES]).ljust(64, b"\0"))
    for c, n in enumerate(CASES):
        blob += make_ids(n, c, rng).tobytes()
    Path("build/bin_in.bin").write_bytes(bytes(blob))
    print("wrote build/bin_in.bin (%d bytes)" % len(blob))


def exp_all():
    data = Path("build/bin_in.bin").read_bytes()
    n_pairs = struct.unpack_from("<%dI" % len(CASES), data, 0)
    res = []
    for c in range(len(CASES)):
        ids = np.frombuffer(data, dtype=np.uint32, count=8192, offset=64 + c * 32768)
        res.append(oracle(n_pairs[c], ids))
    return res


def check():
    got = Path("build/bin_out.bin").read_bytes()
    ok = True
    for c, exp in enumerate(exp_all()):
        g = got[c * OUT_CASE:(c + 1) * OUT_CASE]
        if g == exp:
            print("case %d (N=%d): PASS" % (c, CASES[c]))
            continue
        ok = False
        ga, ea = np.frombuffer(g, dtype=np.uint32), np.frombuffer(exp, dtype=np.uint32)
        bad = np.nonzero(ga != ea)[0]
        print("case %d (N=%d): FAIL, %d words differ, first at byte 0x%X (got 0x%08X want 0x%08X)"
              % (c, CASES[c], len(bad), bad[0] * 4, ga[bad[0]], ea[bad[0]]))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def selftest():
    rng = random.Random(1)
    for c, n in enumerate(CASES):
        ids = make_ids(n, c, rng)
        o = oracle(n * 8, ids)
        n_tiles, total = struct.unpack_from("<II", o, 0)
        assert total == n_tiles * 16 and total <= LIST_MAX, (c, total)
        cnt = struct.unpack_from("<256I", o, CNT_OFF)
        assert sum(cnt) == n * 8
        rows = struct.unpack_from("<%dI" % total, o, LIST_OFF)
        assert sum(1 for r in rows if r != 0xFFFFFFFF) == n * 8
        print("selftest case %d: tiles=%d total=%d max_count=%d" % (c, n_tiles, total, max(cnt)))
    print("selftest OK")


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
