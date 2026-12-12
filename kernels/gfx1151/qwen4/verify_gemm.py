#!/usr/bin/env python3
"""verify_gemm.py - oracle + benchmark report for k_gemm_q4_0_nt (test_gemm.asm).

  python3 verify_gemm.py --gen       # writes build/gemm_in.bin
  ./build/test_gemm                  # runs on the GPU (needs /dev/kfd)
  python3 verify_gemm.py --check     # compares build/gemm_out.bin, prints timings

Shapes: A = M512 K2048 N64, B = M128 K4096 N32.  Q4_0 block = f16 d + 16 bytes (low nibble = elem j,
high nibble = elem j+16); Q8_1 block = f32 d, f32 s (= d * sum(qs)), 32 x i8.
Reference: y[t, m] = sum over blocks of d_w * (d_x * dot(nibble, qx) - 8 * s_x)   (float64).
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

SHAPES = [("A", 512, 2048, 64), ("B", 128, 4096, 32), ("C", 128, 2048, 32)]
IN_BYTES = 1452032
XG_PAD = 1280          # case C: bytes between 4-token X groups beyond 4 * x_stride
YG_PAD = 256           # case C: same for Y
OUT_C = 8 * (4 * 128 * 4 + YG_PAD)
OUT_A = 64 * 512 * 4
OUT_B = 32 * 128 * 4


def make_w(rng, M, K):
    nb = K // 32
    d = (rng.random((M, nb)) * 0.1 + 0.01).astype(np.float16)
    q = rng.integers(0, 16, size=(M, nb, 32), dtype=np.uint8)
    qs = (q[:, :, :16] | (q[:, :, 16:] << 4)).astype(np.uint8)
    raw = np.empty((M, nb, 18), dtype=np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(M, nb, 2)
    raw[:, :, 2:] = qs
    return d.astype(np.float64), q, raw


def make_x(rng, N, K):
    nb = K // 32
    d = (rng.random((N, nb)) * 0.05 + 0.005).astype(np.float32)
    q = rng.integers(-127, 128, size=(N, nb, 32), dtype=np.int8)
    s = (d * q.astype(np.int32).sum(axis=2)).astype(np.float32)
    raw = np.empty((N, nb, 40), dtype=np.uint8)
    raw[:, :, 0:4] = d.view(np.uint8).reshape(N, nb, 4)
    raw[:, :, 4:8] = s.view(np.uint8).reshape(N, nb, 4)
    raw[:, :, 8:] = q.view(np.uint8)
    return d.astype(np.float64), s.astype(np.float64), q, raw


def reference(wd, wq, xd, xs, xq):
    dot = np.einsum("mbk,nbk->nmb", wq.astype(np.int32), xq.astype(np.int32)).astype(np.float64)
    part = wd[None, :, :] * (xd[:, None, :] * dot - 8.0 * xs[:, None, :])
    return part.sum(axis=2), (np.abs(wd[None, :, :]) * (np.abs(xd[:, None, :] * dot) + 8.0 * np.abs(xs[:, None, :]))).sum(axis=2)


def build():
    rng = np.random.default_rng(20261212)
    blobs, refs = [], []
    for name, M, K, N in SHAPES:
        wd, wq, wraw = make_w(rng, M, K)
        xd, xs, xq, xraw = make_x(rng, N, K)
        xb = xraw.tobytes()
        if name == "C":                      # pad every 4-token group
            row = K // 32 * 40
            xb = b"".join(xb[g * 4 * row:(g + 1) * 4 * row] + bytes(XG_PAD) for g in range(N // 4))
        blobs += [wraw.tobytes(), xb]
        refs.append(reference(wd, wq, xd, xs, xq))
    return b"".join(blobs), refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true", help="check the reference against a plain dequantised dot product")
    args = ap.parse_args()
    if args.selftest:
        rng = np.random.default_rng(1)
        wd, wq, wraw = make_w(rng, 8, 256)
        xd, xs, xq, xraw = make_x(rng, 3, 256)
        ref, _ = reference(wd, wq, xd, xs, xq)
        w = (wd[:, :, None] * (wq.astype(np.float64) - 8.0)).reshape(8, 256)
        x = (xd[:, :, None] * xq.astype(np.float64)).reshape(3, 256)
        err = np.abs(x @ w.T - ref).max() / np.abs(ref).max()
        # byte layout: decode the raw blobs again
        nib = np.concatenate([wraw[:, :, 2:] & 15, wraw[:, :, 2:] >> 4], axis=2)
        assert (nib == wq).all(), "Q4_0 nibble layout"
        assert (xraw[:, :, 8:].view(np.int8) == xq).all(), "Q8_1 layout"
        print(f"selftest: relative error {err:.2e}")
        sys.exit(0 if err < 1e-5 else 1)
    blob, refs = build()
    assert len(blob) == IN_BYTES, len(blob)
    Path("build").mkdir(exist_ok=True)
    if args.gen:
        Path("build/gemm_in.bin").write_bytes(blob)
        print(f"wrote build/gemm_in.bin ({len(blob)} bytes)")
        return
    if not args.check:
        ap.error("--gen or --check")
    out = Path("build/gemm_out.bin").read_bytes()
    ya = np.frombuffer(out[:OUT_A], dtype="<f4").reshape(64, 512).astype(np.float64)
    yb = np.frombuffer(out[OUT_A:OUT_A + OUT_B], dtype="<f4").reshape(32, 128).astype(np.float64)
    yc_raw = out[OUT_A + OUT_B:OUT_A + OUT_B + OUT_C]
    row = 128 * 4
    yc = np.concatenate([np.frombuffer(yc_raw[g * (4 * row + YG_PAD):g * (4 * row + YG_PAD) + 4 * row], dtype="<f4").reshape(4, 128) for g in range(8)]).astype(np.float64)
    pad_ok = all(not any(yc_raw[g * (4 * row + YG_PAD) + 4 * row:(g + 1) * (4 * row + YG_PAD)]) for g in range(8))
    ns256, ns16 = struct.unpack("<QQ", out[OUT_A + OUT_B + OUT_C:OUT_A + OUT_B + OUT_C + 16])
    ok = True
    for (name, M, K, N), y, (ref, mag) in zip(SHAPES, (ya, yb, yc), refs):
        err = np.abs(y - ref)
        rel = (err / np.maximum(mag, 1e-30)).max()
        tiles = N // 16
        bad = int((err > 1e-4 * mag + 1e-6).sum())
        per_tile = [float((np.abs(y[t * 16:(t + 1) * 16] - ref[t * 16:(t + 1) * 16]) / np.maximum(mag[t * 16:(t + 1) * 16], 1e-30)).max()) for t in range(tiles)]
        print(f"case {name} M={M} K={K} N={N}: max err/|terms| {rel:.2e}  bad={bad}/{y.size}  per-tile " + " ".join(f"{p:.1e}" for p in per_tile))
        if bad or not np.isfinite(y).all():
            ok = False
        if name == "C":
            print(f"  group padding untouched: {pad_ok}")
            ok &= pad_ok
    # benchmark (M=8192 K=2048)
    M, K = 8192, 2048
    for label, ns, n in (("N=256 (16 tiles)", ns256, 256), ("N=16  (1 tile)  ", ns16, 16)):
        t = ns / 20 / 1e9
        wbytes = M * (K // 32) * 18
        macs = M * K * n
        print(f"bench {label}: {t * 1e3:7.3f} ms/dispatch  {n / t:9.0f} tok/s-equivalent  {macs / t / 1e12:6.2f} TMAC/s  W-stream {wbytes / t / 1e9:6.1f} GB/s")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
