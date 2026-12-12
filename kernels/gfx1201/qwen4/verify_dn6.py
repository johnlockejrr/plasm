#!/usr/bin/env python3
"""verify_dn6.py - oracle + benchmark report for k_moe_bin -> k_quant_q8_1 -> k_moe_dn_q6k_grp (test_dn6.asm).

  python3 verify_dn6.py --gen | ./build/test_dn6 | python3 verify_dn6.py --check | --selftest
Same cases as verify_dn.py with Q6_K down weights [E][2048][512] (210 B super-blocks, int8 scale per 16 elements, no min).
"""
import argparse
import re
import struct
import sys
from pathlib import Path

import numpy as np

from verify_bin import oracle as bin_oracle, LIST_OFF, TILE_OFF
import verify_gu as gu

KD, NOUT = 512, 2048
NSB = KD // 256
ROWB = NSB * 210
EXPB = NOUT * ROWB
XROW = (KD // 32) * 40
CASE_A, CASE_B, CASE_C = gu.CASE_A, gu.CASE_B, gu.CASE_C
FILE_H, FILE_W = 0x10000, 0x110000
H_ROWS_MAX = 512
FILE_BYTES = FILE_W + CASE_A["E"] * EXPB
XQ_BYTES = 0x100000


def make_w(rng, E):
    raw = rng.integers(0, 256, size=(E, NOUT, NSB, 210), dtype=np.uint8)
    d = rng.uniform(0.0005, 0.004, size=(E, NOUT, NSB)).astype(np.float16)
    raw[..., 208:210] = d.view(np.uint8).reshape(E, NOUT, NSB, 2)
    return raw


def decode_w(raw):
    """-> (d [E,O,NSB*16 groups], sc int [E,O,32], q signed [E,O,NSB*256])"""
    E = raw.shape[0]
    ql = raw[..., 0:128].astype(np.int64).reshape(E, NOUT, NSB, 2, 2, 32)      # [h][which][l]
    qh = raw[..., 128:192].astype(np.int64).reshape(E, NOUT, NSB, 2, 32)       # [h][l]
    sc = raw[..., 192:208].copy().view(np.int8).astype(np.int64).reshape(E, NOUT, NSB * 16)
    d = raw[..., 208:210].copy().view(np.float16).astype(np.float64).reshape(E, NOUT, NSB)
    q = np.zeros((E, NOUT, NSB, 2, 4, 32), dtype=np.int64)
    for qd in range(4):
        nib = (ql[:, :, :, :, qd & 1, :] >> (4 * (qd >> 1))) & 15
        hi = (qh >> (2 * qd)) & 3
        q[:, :, :, :, qd, :] = (nib | (hi << 4)) - 32
    dg = np.repeat(d, 16, axis=2)                                               # d per 16-element group
    return dg, sc, q.reshape(E, NOUT, NSB * 256)


def expert_out(w, qx, dx):
    """w for ONE expert: dg [O,32], sc [O,32], q [O,512]; qx [T,16,32] int8, dx [T,16] -> y [T,O]"""
    dg, sc, q = w
    T = qx.shape[0]
    qg = q.reshape(NOUT, 32, 16)
    xg = qx.astype(np.int64).reshape(T, 32, 16)
    dot = np.einsum("ojk,tjk->otj", qg, xg).astype(np.float64)
    dxg = np.repeat(dx.astype(np.float64), 2, axis=1)                           # [T,32]
    return np.einsum("oj,otj,tj->to", dg * sc, dot, dxg)


def gen():
    rng = np.random.default_rng(20261216)
    Path("build").mkdir(exist_ok=True)
    blob = bytearray(FILE_BYTES)
    asm = Path("test_dn6.asm").read_text()
    want = int(re.search(r"%define\s+IN_BYTES\s+(\d+)", asm).group(1))
    assert want == len(blob), "IN_BYTES in test_dn6.asm (%d) != generated file size (%d)" % (want, len(blob))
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
    Path("build/dn6_in.bin").write_bytes(bytes(blob))
    print("wrote build/dn6_in.bin (%d bytes)" % len(blob))


def check():
    data = Path("build/dn6_in.bin").read_bytes()
    N, E = CASE_A["N"], CASE_A["E"]
    ids = np.frombuffer(data, dtype=np.uint32, count=4096, offset=0x40)
    binout = bin_oracle(N * 8, ids)
    n_tiles, total = struct.unpack_from("<II", binout, 0)
    rows = np.frombuffer(binout, dtype=np.uint32, count=total, offset=LIST_OFF)
    tiles = np.frombuffer(binout, dtype=np.uint32, count=n_tiles, offset=TILE_OFF)
    raw = np.frombuffer(data, dtype=np.uint8, count=E * EXPB, offset=FILE_W).reshape(E, NOUT, NSB, 210)
    wd = decode_w(raw)
    got = Path("build/dn6_out.bin").read_bytes()
    xq = np.frombuffer(got, dtype=np.uint8, count=total * XROW, offset=0).reshape(total, KD // 32, 40)
    o = np.frombuffer(got, dtype=np.float32, count=total * NOUT, offset=XQ_BYTES).reshape(total, NOUT)
    dx = xq[..., 0:4].copy().view(np.float32).reshape(total, KD // 32)
    qx = xq[..., 8:40].copy().view(np.int8).reshape(total, KD // 32, 32)
    ref = np.zeros((total, NOUT))
    for e in range(E):
        sel = np.nonzero(np.repeat(tiles, 16) == e)[0]
        if len(sel):
            ref[sel] = expert_out(tuple(a[e] for a in wd), qx[sel], dx[sel])
    valid = rows != 0xFFFFFFFF
    scale = np.abs(ref[valid]).max()
    err = np.abs(o[valid].astype(np.float64) - ref[valid]).max()
    print("O rows: %d valid of %d padded, max|ref| = %.4g, max abs err = %.3g (%.2e of max)" % (valid.sum(), total, scale, err, err / scale))
    tail = np.frombuffer(got, dtype=np.float32, count=NOUT * 16, offset=XQ_BYTES + total * NOUT * 4)
    print("rows past the padded total untouched:", bool(np.all(tail == 0)))
    good = err / scale < 3e-4 and bool(np.all(tail == 0))
    t = Path("build/dn6_time.bin")
    if t.exists():
        ns_b, iters, ns_c = struct.unpack("<3Q", t.read_bytes()[:24])
        for label, case, ns, off in (("N=256", CASE_B, ns_b, 0x4040), ("N=512", CASE_C, ns_c, 0x8040)):
            ids2 = np.frombuffer(data, dtype=np.uint32, count=case["N"] * 8, offset=off)
            cnt = np.bincount(ids2, minlength=256)
            ex, tl = int((cnt > 0).sum()), int(((cnt + 15) // 16).sum())
            print("bench %s %.3f ms / dispatch, %.1f GB/s unique Q6_K weights (%d experts, %d tiles)"
                  % (label, ns / iters / 1e6, ex * EXPB * iters / ns, ex, tl))
    print("PASS" if good else "FAIL")
    return 0 if good else 1


def selftest():
    rng = np.random.default_rng(1)
    raw = make_w(rng, 1)
    dg, sc, q = decode_w(raw)
    assert q.min() >= -32 and q.max() <= 31 and q.min() < -20 and q.max() > 20
    xb, qx, dx, sx = gu.make_x(rng, 2)
    qx, dx = qx[:, :16], dx[:, :16]
    y = expert_out((dg[0], sc[0], q[0]), qx, dx)
    # direct dequant of one element following ggml dequantize_row_q6_K
    o, t = 11, 1
    blk = raw[0, o]
    acc = 0.0
    for sb in range(NSB):
        b = blk[sb]
        ql, qh, scl = b[0:128], b[128:192], b[192:208].view(np.int8)
        d = float(b[208:210].view(np.float16)[0])
        for h in range(2):
            for l in range(32):
                is_ = l // 16
                vals = [
                    ((int(ql[64 * h + l]) & 15) | (((int(qh[32 * h + l]) >> 0) & 3) << 4)) - 32,
                    ((int(ql[64 * h + l + 32]) & 15) | (((int(qh[32 * h + l]) >> 2) & 3) << 4)) - 32,
                    ((int(ql[64 * h + l]) >> 4) | (((int(qh[32 * h + l]) >> 4) & 3) << 4)) - 32,
                    ((int(ql[64 * h + l + 32]) >> 4) | (((int(qh[32 * h + l]) >> 6) & 3) << 4)) - 32,
                ]
                for qd in range(4):
                    e = 256 * sb + 128 * h + 32 * qd + l
                    acc += d * int(scl[8 * h + 2 * qd + is_]) * vals[qd] * float(dx[t, e // 32]) * int(qx[t, e // 32, e % 32])
    assert abs(acc - y[t, o]) < 1e-6 * max(1, abs(acc)), (acc, y[t, o])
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
