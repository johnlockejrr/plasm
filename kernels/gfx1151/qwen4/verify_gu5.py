#!/usr/bin/env python3
"""verify_gu5.py - oracle + benchmark report for k_moe_bin -> k_moe_gu_q5k_grp (test_gu5.asm).

  python3 verify_gu5.py --gen | ./build/test_gu5 | python3 verify_gu5.py --check | --selftest
Same cases as verify_gu.py (A: N=40 / 12 experts, K=2048, I=512; B/C: N=256 / 512 over 256 experts, timing only) with
Q5_K gate/up weights (176 B / super-block, 5th bit of sub-block s = bit s of qh[l]).
"""
import argparse
import re
import struct
import sys
from pathlib import Path

import numpy as np

import verify_gu as g
from verify_bin import oracle as bin_oracle, LIST_OFF, OUT_CASE

K, I, NSB = g.K, g.I, g.NSB
ROWB = NSB * 176
EXPB = I * ROWB
NTOK_X = g.NTOK_X
CASE_A, CASE_B, CASE_C = g.CASE_A, g.CASE_B, g.CASE_C
FILE_X, FILE_WG, FILE_WU = 0x10000, 0x1F0000, 0xA30000
FILE_BYTES = FILE_WU + CASE_A["E"] * EXPB
H_BYTES = g.H_BYTES


def make_w(rng, E):
    raw = rng.integers(0, 256, size=(E, I, NSB, 176), dtype=np.uint8)
    d = rng.uniform(0.002, 0.02, size=(E, I, NSB)).astype(np.float16)
    dm = rng.uniform(0.002, 0.02, size=(E, I, NSB)).astype(np.float16)
    raw[..., 0:2] = d.view(np.uint8).reshape(E, I, NSB, 2)
    raw[..., 2:4] = dm.view(np.uint8).reshape(E, I, NSB, 2)
    return raw


def decode_w(raw):
    E = raw.shape[0]
    d = raw[..., 0:2].copy().view(np.float16).astype(np.float64).reshape(E, I, NSB)
    dm = raw[..., 2:4].copy().view(np.float16).astype(np.float64).reshape(E, I, NSB)
    sc_b = raw[..., 4:16].astype(np.int64)
    sc = np.zeros((E, I, NSB, 8), dtype=np.int64)
    mn = np.zeros((E, I, NSB, 8), dtype=np.int64)
    for j in range(8):
        if j < 4:
            sc[..., j] = sc_b[..., j] & 63
            mn[..., j] = sc_b[..., j + 4] & 63
        else:
            sc[..., j] = (sc_b[..., j + 4] & 15) | ((sc_b[..., j - 4] >> 6) << 4)
            mn[..., j] = (sc_b[..., j + 4] >> 4) | ((sc_b[..., j] >> 6) << 4)
    qh = raw[..., 16:48].astype(np.int64)
    qs = raw[..., 48:176].astype(np.int64).reshape(E, I, NSB, 4, 32)
    q = np.zeros((E, I, NSB, 8, 32), dtype=np.int64)
    for c in range(4):
        q[:, :, :, 2 * c, :] = (qs[:, :, :, c, :] & 15) | (((qh >> (2 * c)) & 1) << 4)
        q[:, :, :, 2 * c + 1, :] = (qs[:, :, :, c, :] >> 4) | (((qh >> (2 * c + 1)) & 1) << 4)
    dfull = np.repeat(d[..., None], 8, axis=3).reshape(E, I, NSB * 8)
    dmfull = np.repeat(dm[..., None], 8, axis=3).reshape(E, I, NSB * 8)
    return dfull, dmfull, sc.reshape(E, I, NSB * 8), mn.reshape(E, I, NSB * 8), q.reshape(E, I, NSB * 8, 32)


def gen():
    rng = np.random.default_rng(20261215)
    Path("build").mkdir(exist_ok=True)
    blob = bytearray(FILE_BYTES)
    want = int(re.search(r"%define\s+IN_BYTES\s+(\d+)", Path("test_gu5.asm").read_text()).group(1))
    assert want == len(blob), "IN_BYTES in test_gu5.asm (%d) != generated file size (%d)" % (want, len(blob))
    hdr = struct.pack("<12I", CASE_A["N"] * 8, CASE_A["N"], CASE_A["E"], g.n_wg(**CASE_A),
                      CASE_B["N"] * 8, CASE_B["N"], CASE_B["E"], g.n_wg(**CASE_B),
                      CASE_C["N"] * 8, CASE_C["N"], CASE_C["E"], g.n_wg(**CASE_C))
    blob[0:len(hdr)] = hdr
    blob[0x40:0x40 + 16384] = g.make_ids(rng, **CASE_A).tobytes()
    blob[0x4040:0x4040 + 16384] = g.make_ids(rng, **CASE_B).tobytes()
    blob[0x8040:0x8040 + 16384] = g.make_ids(rng, **CASE_C).tobytes()
    xb, _, _, _ = g.make_x(rng, NTOK_X)
    blob[FILE_X:FILE_X + xb.size] = xb.tobytes()
    wg = make_w(rng, CASE_A["E"]).tobytes()
    wu = make_w(rng, CASE_A["E"]).tobytes()
    blob[FILE_WG:FILE_WG + len(wg)] = wg
    blob[FILE_WU:FILE_WU + len(wu)] = wu
    Path("build/gu5_in.bin").write_bytes(bytes(blob))
    print("wrote build/gu5_in.bin (%d bytes)" % len(blob))


def reference():
    data = Path("build/gu5_in.bin").read_bytes()
    N, E = CASE_A["N"], CASE_A["E"]
    ids = np.frombuffer(data, dtype=np.uint32, count=4096, offset=0x40)
    xb = np.frombuffer(data, dtype=np.uint8, count=NTOK_X * g.XROW, offset=FILE_X).reshape(NTOK_X, K // 32, 40)
    wg = np.frombuffer(data, dtype=np.uint8, count=E * EXPB, offset=FILE_WG).reshape(E, I, NSB, 176)
    wu = np.frombuffer(data, dtype=np.uint8, count=E * EXPB, offset=FILE_WU).reshape(E, I, NSB, 176)
    dx = xb[:N, :, 0:4].copy().view(np.float32).reshape(N, K // 32)
    sx = xb[:N, :, 4:8].copy().view(np.float32).reshape(N, K // 32)
    qx = xb[:N, :, 8:40].copy().view(np.int8).reshape(N, K // 32, 32)
    binout = bin_oracle(N * 8, ids)
    n_tiles, total = struct.unpack_from("<II", binout, 0)
    rows = np.frombuffer(binout, dtype=np.uint32, count=total, offset=LIST_OFF)
    H = np.zeros((total, I), dtype=np.float64)
    wgd, wud = decode_w(wg), decode_w(wu)
    for e in range(E):
        sel = np.nonzero((rows != 0xFFFFFFFF) & (ids[np.minimum(rows, 4095)] == e))[0]
        if len(sel) == 0:
            continue
        toks = (rows[sel] >> 3).astype(np.int64)
        gg = g.expert_out(tuple(a[e] for a in wgd), qx[toks], dx[toks], sx[toks])
        uu = g.expert_out(tuple(a[e] for a in wud), qx[toks], dx[toks], sx[toks])
        H[sel] = gg / (1.0 + np.exp(-gg)) * uu
    return ids, rows, H, total, data


def check():
    ids, rows, H, total, data = reference()
    got = Path("build/gu5_out.bin").read_bytes()
    ok = got[:OUT_CASE] == bin_oracle(CASE_A["N"] * 8, ids)
    print("binning output:", "PASS" if ok else "FAIL")
    h = np.frombuffer(got, dtype=np.float32, offset=OUT_CASE, count=H_BYTES // 4).reshape(-1, I)
    valid = rows != 0xFFFFFFFF
    ref = H[valid]
    out = h[:total][valid].astype(np.float64)
    scale = np.abs(ref).max()
    err = np.abs(out - ref).max()
    print("H rows: %d valid of %d padded, max|ref| = %.4g, max abs err = %.3g (%.2e of max)" % (valid.sum(), total, scale, err, err / scale))
    tail = h[total:total + 64]
    print("rows past the padded total untouched:", bool(np.all(tail == 0)))
    good = err / scale < 3e-4 and bool(np.all(tail == 0)) and ok
    t = Path("build/gu5_time.bin")
    if t.exists():
        ns, iters, n_wg_b, ns_nomath, ns_nowload, ns_c, n_wg_c = struct.unpack("<7Q", t.read_bytes()[:56])

        def stats(off, case):
            i2 = np.frombuffer(data, dtype=np.uint32, count=case["N"] * 8, offset=off)
            cnt = np.bincount(i2, minlength=256)
            return int((cnt > 0).sum()), int(((cnt + 15) // 16).sum())
        eb, tb = stats(0x4040, CASE_B)
        ec, tc = stats(0x8040, CASE_C)
        for label, v in (("full", ns), ("no math (loads only)", ns_nomath), ("no W loads (math only)", ns_nowload)):
            print("bench N=%d %-24s %.3f ms / dispatch, %.1f GB/s unique Q5_K weights (%d experts, %d tiles)"
                  % (CASE_B["N"], label, v / iters / 1e6, eb * 2 * EXPB * iters / v, eb, tb))
        print("bench N=%d %-24s %.3f ms / dispatch, %.1f GB/s unique Q5_K weights (%d experts, %d tiles)"
              % (CASE_C["N"], "full", ns_c / iters / 1e6, ec * 2 * EXPB * iters / ns_c, ec, tc))
    print("PASS" if good else "FAIL")
    return 0 if good else 1


def selftest():
    rng = np.random.default_rng(1)
    w = decode_w(make_w(rng, 1))
    assert w[4].max() <= 31 and w[4].max() > 15
    xb, qx, dx, sx = g.make_x(rng, 3)
    y = g.expert_out(tuple(a[0] for a in w), qx, dx, sx)
    e, i, t = 0, 5, 1
    acc = 0.0
    for s in range(64):
        for l in range(32):
            val = w[0][e, i, s] * w[2][e, i, s] * w[4][e, i, s, l] - w[1][e, i, s] * w[3][e, i, s]
            acc += float(val) * float(dx[t, s]) * int(qx[t, s, l])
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
