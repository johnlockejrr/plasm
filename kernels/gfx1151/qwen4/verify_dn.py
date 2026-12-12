#!/usr/bin/env python3
"""verify_dn.py - oracle + benchmark report for k_moe_bin -> k_quant_q8_1 -> k_moe_dn_q5k_grp (test_dn.asm).

  python3 verify_dn.py --gen        # writes build/dn_in.bin
  ./build/test_dn                   # runs on the GPU (needs /dev/kfd)
  python3 verify_dn.py --check      # compares build/dn_out.bin, prints the timing of build/dn_time.bin
  python3 verify_dn.py --selftest   # oracle sanity only

Case A (correctness): N=40 tokens, 12 experts (top-8 distinct); H rows (random f32, padded-row order) are quantised to
Q8_1 ON THE GPU and the oracle reads the GPU's quantised rows back from the output, so only the down kernel is checked.
Case B/C (bandwidth): N=256 / 512 tokens over all 256 experts, zero weights, timed only.
Down tensor: Q5_K [E][2048][512].
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

from verify_bin import oracle as bin_oracle, LIST_OFF, TILE_OFF, OUT_CASE
import verify_gu as gu

KD, NOUT = 512, 2048
NSB = KD // 256
ROWB = NSB * 176
EXPB = NOUT * ROWB
XROW = (KD // 32) * 40
CASE_A, CASE_B, CASE_C = gu.CASE_A, gu.CASE_B, gu.CASE_C
FILE_H, FILE_W = 0x10000, 0x110000
H_ROWS_MAX = 512
FILE_BYTES = FILE_W + CASE_A["E"] * EXPB
XQ_BYTES, O_BYTES = 0x100000, 0x400000


def make_w(rng, E):
    raw = rng.integers(0, 256, size=(E, NOUT, NSB, 176), dtype=np.uint8)
    d = rng.uniform(0.002, 0.02, size=(E, NOUT, NSB)).astype(np.float16)
    dm = rng.uniform(0.002, 0.02, size=(E, NOUT, NSB)).astype(np.float16)
    raw[..., 0:2] = d.view(np.uint8).reshape(E, NOUT, NSB, 2)
    raw[..., 2:4] = dm.view(np.uint8).reshape(E, NOUT, NSB, 2)
    return raw


def decode_w(raw):
    E = raw.shape[0]
    d = raw[..., 0:2].copy().view(np.float16).astype(np.float64).reshape(E, NOUT, NSB)
    dm = raw[..., 2:4].copy().view(np.float16).astype(np.float64).reshape(E, NOUT, NSB)
    sc_b = raw[..., 4:16].astype(np.int64)
    sc = np.zeros((E, NOUT, NSB, 8), dtype=np.int64)
    mn = np.zeros((E, NOUT, NSB, 8), dtype=np.int64)
    for j in range(8):
        if j < 4:
            sc[..., j] = sc_b[..., j] & 63
            mn[..., j] = sc_b[..., j + 4] & 63
        else:
            sc[..., j] = (sc_b[..., j + 4] & 15) | ((sc_b[..., j - 4] >> 6) << 4)
            mn[..., j] = (sc_b[..., j + 4] >> 4) | ((sc_b[..., j] >> 6) << 4)
    qh = raw[..., 16:48].astype(np.int64)                       # [E, NOUT, NSB, 32]
    qs = raw[..., 48:176].astype(np.int64).reshape(E, NOUT, NSB, 4, 32)
    q = np.zeros((E, NOUT, NSB, 8, 32), dtype=np.int64)
    for c in range(4):
        q[:, :, :, 2 * c, :] = (qs[:, :, :, c, :] & 15) | (((qh >> (2 * c)) & 1) << 4)
        q[:, :, :, 2 * c + 1, :] = (qs[:, :, :, c, :] >> 4) | (((qh >> (2 * c + 1)) & 1) << 4)
    dfull = np.repeat(d[..., None], 8, axis=3).reshape(E, NOUT, NSB * 8)
    dmfull = np.repeat(dm[..., None], 8, axis=3).reshape(E, NOUT, NSB * 8)
    return dfull, dmfull, sc.reshape(E, NOUT, NSB * 8), mn.reshape(E, NOUT, NSB * 8), q.reshape(E, NOUT, NSB * 8, 32)


def expert_out(w, qx, dx, sx):
    d, dm, sc, mn, q = w
    dot = np.einsum("isk,tsk->its", q, qx.astype(np.int64)).astype(np.float64)
    term = (d * sc)[:, None, :] * dx[None].astype(np.float64) * dot
    term = term - (dm * mn)[:, None, :] * sx[None].astype(np.float64)
    return term.sum(axis=2).T


def gen():
    rng = np.random.default_rng(20261213)
    Path("build").mkdir(exist_ok=True)
    blob = bytearray(FILE_BYTES)
    hdr = struct.pack("<12I", CASE_A["N"] * 8, CASE_A["N"], CASE_A["E"], gu.n_wg(**CASE_A) * 4,
                      CASE_B["N"] * 8, CASE_B["N"], CASE_B["E"], gu.n_wg(**CASE_B) * 4,
                      CASE_C["N"] * 8, CASE_C["N"], CASE_C["E"], gu.n_wg(**CASE_C) * 4)
    blob[0:len(hdr)] = hdr
    blob[0x40:0x40 + 16384] = gu.make_ids(rng, **CASE_A).tobytes()
    blob[0x4040:0x4040 + 16384] = gu.make_ids(rng, **CASE_B).tobytes()
    blob[0x8040:0x8040 + 16384] = gu.make_ids(rng, **CASE_C).tobytes()
    h = rng.normal(0, 0.5, size=(H_ROWS_MAX, KD)).astype(np.float32)
    blob[FILE_H:FILE_H + h.nbytes] = h.tobytes()
    w = make_w(rng, CASE_A["E"]).tobytes()
    blob[FILE_W:FILE_W + len(w)] = w
    Path("build/dn_in.bin").write_bytes(bytes(blob))
    print("wrote build/dn_in.bin (%d bytes)" % len(blob))


def check():
    data = Path("build/dn_in.bin").read_bytes()
    N, E = CASE_A["N"], CASE_A["E"]
    ids = np.frombuffer(data, dtype=np.uint32, count=4096, offset=0x40)
    binout = bin_oracle(N * 8, ids)
    n_tiles, total = struct.unpack_from("<II", binout, 0)
    rows = np.frombuffer(binout, dtype=np.uint32, count=total, offset=LIST_OFF)
    tiles = np.frombuffer(binout, dtype=np.uint32, count=n_tiles, offset=TILE_OFF)
    raw = np.frombuffer(data, dtype=np.uint8, count=E * EXPB, offset=FILE_W).reshape(E, NOUT, NSB, 176)
    wd = decode_w(raw)
    got = Path("build/dn_out.bin").read_bytes()
    xq = np.frombuffer(got, dtype=np.uint8, count=total * XROW, offset=0).reshape(total, KD // 32, 40)
    o = np.frombuffer(got, dtype=np.float32, count=total * NOUT, offset=XQ_BYTES).reshape(total, NOUT)
    dx = xq[..., 0:4].copy().view(np.float32).reshape(total, KD // 32)
    sx = xq[..., 4:8].copy().view(np.float32).reshape(total, KD // 32)
    qx = xq[..., 8:40].copy().view(np.int8).reshape(total, KD // 32, 32)
    ref = np.zeros((total, NOUT))
    for e in range(E):
        sel = np.nonzero(np.repeat(tiles, 16) == e)[0]
        if len(sel) == 0:
            continue
        ref[sel] = expert_out(tuple(a[e] for a in wd), qx[sel], dx[sel], sx[sel])
    valid = rows != 0xFFFFFFFF
    scale = np.abs(ref[valid]).max()
    err = np.abs(o[valid].astype(np.float64) - ref[valid]).max()
    print("O rows: %d valid of %d padded, max|ref| = %.4g, max abs err = %.3g (%.2e of max)" % (valid.sum(), total, scale, err, err / scale))
    tail = np.frombuffer(got, dtype=np.float32, count=NOUT * 16, offset=XQ_BYTES + total * NOUT * 4)
    print("rows past the padded total untouched:", bool(np.all(tail == 0)))
    good = err / scale < 3e-4 and bool(np.all(tail == 0))
    t = Path("build/dn_time.bin")
    if t.exists():
        ns_b, iters, ns_c = struct.unpack("<3Q", t.read_bytes()[:24])
        for label, case, ns, off in (("N=256", CASE_B, ns_b, 0x4040), ("N=512", CASE_C, ns_c, 0x8040)):
            ids2 = np.frombuffer(data, dtype=np.uint32, count=case["N"] * 8, offset=off)
            cnt = np.bincount(ids2, minlength=256)
            ex, tl = int((cnt > 0).sum()), int(((cnt + 15) // 16).sum())
            print("bench %s %.3f ms / dispatch, %.1f GB/s unique Q5_K weights (%d experts, %d tiles)"
                  % (label, ns / iters / 1e6, ex * EXPB * iters / ns, ex, tl))
    print("PASS" if good else "FAIL")
    return 0 if good else 1


def selftest():
    rng = np.random.default_rng(1)
    raw = make_w(rng, 1)
    w = decode_w(raw)
    assert w[4].max() <= 31 and w[4].max() > 15
    xb, qx, dx, sx = gu.make_x(rng, 2)
    xb = xb.reshape(2, 64, 40)[:, :16, :]
    qx16, dx16, sx16 = qx[:, :16], dx[:, :16], sx[:, :16]
    y = expert_out(tuple(a[0] for a in w), qx16, dx16, sx16)
    e, i, t = 0, 7, 1
    acc = 0.0
    for s in range(16):
        for l in range(32):
            val = w[0][e, i, s] * w[2][e, i, s] * w[4][e, i, s, l] - w[1][e, i, s] * w[3][e, i, s]
            acc += float(val) * float(dx16[t, s]) * int(qx16[t, s, l])
    assert abs(acc - y[t, i]) < 1e-6 * max(1, abs(acc)), (acc, y[t, i])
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
