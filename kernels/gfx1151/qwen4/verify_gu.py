#!/usr/bin/env python3
"""verify_gu.py - oracle + benchmark report for k_moe_bin -> k_moe_gu_q4k_grp (test_gu.asm).

  python3 verify_gu.py --gen        # writes build/gu_in.bin
  ./build/test_gu                   # runs on the GPU (needs /dev/kfd)
  python3 verify_gu.py --check      # compares build/gu_out.bin, prints the timing of build/gu_time.bin
  python3 verify_gu.py --selftest   # oracle sanity only

Case A (correctness): N=40 tokens, 12 experts, top-8 distinct, K=2048, I=512 (the real expert shape).
Case B/C (bandwidth): N=256 / N=512 tokens over all 256 experts (the real prefill routing shape); the weights are
never read back, only timed.
Oracle: per sub-block (32 elements)  y += d*sc*dx*dot_int - dmin*m*sx, h = silu(gate) * up  (float64).
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

from verify_bin import oracle as bin_oracle, LIST_OFF, TILE_OFF, OFF_OFF, CNT_OFF, OUT_CASE

K, I = 2048, 512
NSB = K // 256                      # super-blocks per row
ROWB = NSB * 144
EXPB = I * ROWB
XROW = (K // 32) * 40               # bytes per token row (Q8_1)
NTOK_X = 512
CASE_A = dict(N=40, E=12)
CASE_B = dict(N=256, E=256)
CASE_C = dict(N=512, E=256)
FILE_X, FILE_WG, FILE_WU = 0x10000, 0x1F0000, 0x8F0000
FILE_BYTES = FILE_WU + CASE_A["E"] * EXPB
H_BYTES = 0x200000


def make_w(rng, E):
    raw = rng.integers(0, 256, size=(E, I, NSB, 144), dtype=np.uint8)
    d = rng.uniform(0.002, 0.02, size=(E, I, NSB)).astype(np.float16)
    dm = rng.uniform(0.002, 0.02, size=(E, I, NSB)).astype(np.float16)
    raw[..., 0:2] = d.view(np.uint8).reshape(E, I, NSB, 2)
    raw[..., 2:4] = dm.view(np.uint8).reshape(E, I, NSB, 2)
    return raw


def make_x(rng, n):
    x = rng.normal(0, 0.004, size=(n, K // 32, 32)).astype(np.float32)
    amax = np.abs(x).max(axis=2)
    dx = (amax / 127.0).astype(np.float32)
    dx[dx == 0] = 1.0
    qx = np.clip(np.rint(x / dx[..., None]), -127, 127).astype(np.int8)
    sx = (dx * qx.astype(np.int32).sum(axis=2)).astype(np.float32)
    blk = np.zeros((n, K // 32, 40), dtype=np.uint8)
    blk[..., 0:4] = dx.view(np.uint8).reshape(n, K // 32, 4)
    blk[..., 4:8] = sx.view(np.uint8).reshape(n, K // 32, 4)
    blk[..., 8:40] = qx.view(np.uint8)
    return blk.reshape(n, XROW), qx, dx, sx


def make_ids(rng, N, E):
    ids = np.zeros(4096, dtype=np.uint32)
    for t in range(N):
        ids[t * 8:(t + 1) * 8] = rng.permutation(E)[:8]
    ids[N * 8:] = 0xDEADBEEF
    return ids


def n_wg(N, E):
    return (N * 8 // 16 + E) * 8


def decode_w(raw):
    """raw [E, I, NSB, 144] -> d [E,I,64 sub], dmin, sc, m (float64), q [E,I,64,32] int64"""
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
    qs = raw[..., 16:144].astype(np.int64).reshape(E, I, NSB, 4, 32)
    q = np.zeros((E, I, NSB, 8, 32), dtype=np.int64)
    q[:, :, :, 0::2, :] = qs & 15
    q[:, :, :, 1::2, :] = qs >> 4
    dfull = np.repeat(d[..., None], 8, axis=3).reshape(E, I, NSB * 8)
    dmfull = np.repeat(dm[..., None], 8, axis=3).reshape(E, I, NSB * 8)
    return dfull, dmfull, sc.reshape(E, I, NSB * 8), mn.reshape(E, I, NSB * 8), q.reshape(E, I, NSB * 8, 32)


def expert_out(w, qx, dx, sx):
    """w: decoded tuple for ONE expert [I,...]; tokens [T, 64, 32] -> y [T, I] float64"""
    d, dm, sc, mn, q = w
    dot = np.einsum("isk,tsk->its", q, qx.astype(np.int64)).astype(np.float64)       # [I, T, 64]
    term = (d * sc)[:, None, :] * dx[None].astype(np.float64).transpose(0, 1, 2) * dot
    term = term - (dm * mn)[:, None, :] * sx[None].astype(np.float64)
    return term.sum(axis=2).T


def gen():
    rng = np.random.default_rng(20261212)
    Path("build").mkdir(exist_ok=True)
    blob = bytearray(FILE_BYTES)
    hdr = struct.pack("<12I", CASE_A["N"] * 8, CASE_A["N"], CASE_A["E"], n_wg(**CASE_A),
                      CASE_B["N"] * 8, CASE_B["N"], CASE_B["E"], n_wg(**CASE_B),
                      CASE_C["N"] * 8, CASE_C["N"], CASE_C["E"], n_wg(**CASE_C))
    blob[0:len(hdr)] = hdr
    blob[0x40:0x40 + 16384] = make_ids(rng, **CASE_A).tobytes()
    ids_b = make_ids(rng, **CASE_B)
    ids_c = make_ids(rng, **CASE_C)
    blob[0x4040:0x4040 + 16384] = ids_b.tobytes()
    blob[0x8040:0x8040 + 16384] = ids_c.tobytes()
    xb, _, _, _ = make_x(rng, NTOK_X)
    blob[FILE_X:FILE_X + xb.size] = xb.tobytes()
    wg = make_w(rng, CASE_A["E"]).tobytes()
    wu = make_w(rng, CASE_A["E"]).tobytes()
    blob[FILE_WG:FILE_WG + len(wg)] = wg
    blob[FILE_WU:FILE_WU + len(wu)] = wu
    Path("build/gu_in.bin").write_bytes(bytes(blob))
    print("wrote build/gu_in.bin (%d bytes)" % len(blob))


def load_in():
    data = Path("build/gu_in.bin").read_bytes()
    N, E = CASE_A["N"], CASE_A["E"]
    ids = np.frombuffer(data, dtype=np.uint32, count=4096, offset=0x40)
    xb = np.frombuffer(data, dtype=np.uint8, count=NTOK_X * XROW, offset=FILE_X).reshape(NTOK_X, K // 32, 40)
    wg = np.frombuffer(data, dtype=np.uint8, count=E * EXPB, offset=FILE_WG).reshape(E, I, NSB, 144)
    wu = np.frombuffer(data, dtype=np.uint8, count=E * EXPB, offset=FILE_WU).reshape(E, I, NSB, 144)
    return ids, xb, wg, wu


def reference():
    ids, xb, wg, wu = load_in()
    N, E = CASE_A["N"], CASE_A["E"]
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
        g = expert_out(tuple(a[e] for a in wgd), qx[toks], dx[toks], sx[toks])
        u = expert_out(tuple(a[e] for a in wud), qx[toks], dx[toks], sx[toks])
        H[sel] = g / (1.0 + np.exp(-g)) * u
    return rows, H, total


def check():
    rows, H, total = reference()
    got = Path("build/gu_out.bin").read_bytes()
    binraw = got[:OUT_CASE]
    ids = load_in()[0]
    exp_bin = bin_oracle(CASE_A["N"] * 8, ids)
    ok = binraw == exp_bin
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
    # timing
    t = Path("build/gu_time.bin")
    if t.exists():
        ns, iters, n_wg_b, ns_nomath, ns_nowload, ns_c, n_wg_c = struct.unpack("<7Q", t.read_bytes()[:56])
        data = Path("build/gu_in.bin").read_bytes()

        def stats(off, case):
            ids = np.frombuffer(data, dtype=np.uint32, count=case["N"] * 8, offset=off)
            cnt = np.bincount(ids, minlength=256)
            return int((cnt > 0).sum()), int(((cnt + 15) // 16).sum())
        eb, tb = stats(0x4040, CASE_B)
        ec, tc = stats(0x8040, CASE_C)
        for label, v in (("full", ns), ("no math (loads only)", ns_nomath), ("no W loads (math only)", ns_nowload)):
            print("bench N=%d %-24s %.3f ms / dispatch, %.1f GB/s unique Q4_K weights (%d experts, %d tiles)"
                  % (CASE_B["N"], label, v / iters / 1e6, eb * 2 * EXPB * iters / v, eb, tb))
        print("bench N=%d %-24s %.3f ms / dispatch, %.1f GB/s unique Q4_K weights (%d experts, %d tiles)"
              % (CASE_C["N"], "full", ns_c / iters / 1e6, ec * 2 * EXPB * iters / ns_c, ec, tc))
    print("PASS" if good else "FAIL")
    return 0 if good else 1


def selftest():
    rng = np.random.default_rng(1)
    raw = make_w(rng, 1)
    w = decode_w(raw)
    assert w[4].max() <= 15 and w[2].max() <= 63 and w[3].max() <= 63
    xb, qx, dx, sx = make_x(rng, 3)
    y = expert_out(tuple(a[0] for a in w), qx, dx, sx)
    assert y.shape == (3, I)
    # direct dequant cross-check for one element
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
