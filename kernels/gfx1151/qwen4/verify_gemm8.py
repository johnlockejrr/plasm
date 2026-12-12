#!/usr/bin/env python3
"""verify_gemm8.py - oracle for k_gemm_q8_0_nt (test_gemm8.asm).

  python3 verify_gemm8.py --selftest   # oracle sanity (no GPU)
  python3 verify_gemm8.py --gen        # writes build/gemm8_in.bin
  ./build/test_gemm8                   # runs on the GPU (needs /dev/kfd)
  python3 verify_gemm8.py --check      # compares build/gemm8_out.bin

Q8_0 block = f16 d + 32 x int8 (34 B); Q8_1 block = f32 d, f32 s, 32 x i8 (40 B).
Reference: y[t, m] = sum over blocks of d_w * d_x * dot(q_w, q_x)   (float64).
Only columns m < M are checked (the kernel also writes the padded columns up to roundup(M, 64)).
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

# name, M, K, N, y_stride (bytes per token), split_shift
CASES = [("A", 260, 8192, 64, 2048, 1), ("B", 8192, 256, 32, 32768, 2), ("C", 130, 512, 48, 1024, 1)]


def make_w(rng, M, K):
    nb = K // 32
    d = (rng.random((M, nb)) * 0.02 + 0.002).astype(np.float16)
    q = rng.integers(-127, 128, size=(M, nb, 32), dtype=np.int8)
    raw = np.empty((M, nb, 34), dtype=np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(M, nb, 2)
    raw[:, :, 2:] = q.view(np.uint8)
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
    return d.astype(np.float64), q, raw


def reference(wd, wq, xd, xq):
    dot = np.einsum("mbk,nbk->nmb", wq.astype(np.int32), xq.astype(np.int32)).astype(np.float64)
    terms = wd[None, :, :] * xd[:, None, :] * dot
    return terms.sum(axis=2), np.abs(terms).sum(axis=2)


def build():
    rng = np.random.default_rng(20261213)
    blobs, refs, table = [], [], []
    off = 128
    for name, M, K, N, ys, sh in CASES:
        wd, wq, wraw = make_w(rng, M, K)
        xd, xq, xraw = make_x(rng, N, K)
        wb, xb = wraw.tobytes(), xraw.tobytes()
        woff = off
        off += (len(wb) + 63) // 64 * 64
        xoff = off
        off += (len(xb) + 63) // 64 * 64
        table.append(struct.pack("<8I", M, K, N, ys, sh, woff, xoff, 0))
        blobs += [(woff, wb), (xoff, xb)]
        refs.append(reference(wd, wq, xd, xq))
    blob = bytearray(off)
    blob[:128] = b"".join(table).ljust(128, b"\0")
    for o, b in blobs:
        blob[o:o + len(b)] = b
    return bytes(blob), refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        rng = np.random.default_rng(1)
        wd, wq, wraw = make_w(rng, 8, 256)
        xd, xq, xraw = make_x(rng, 3, 256)
        ref, _ = reference(wd, wq, xd, xq)
        w = (wd[:, :, None] * wq.astype(np.float64)).reshape(8, 256)
        x = (xd[:, :, None] * xq.astype(np.float64)).reshape(3, 256)
        err = np.abs(x @ w.T - ref).max() / np.abs(ref).max()
        assert (wraw[:, :, 2:].view(np.int8) == wq).all() and (xraw[:, :, 8:].view(np.int8) == xq).all()
        print(f"selftest: relative error {err:.2e}")
        sys.exit(0 if err < 1e-5 else 1)
    blob, refs = build()
    Path("build").mkdir(exist_ok=True)
    if a.gen:
        Path("build/gemm8_in.bin").write_bytes(blob)
        print(f"wrote build/gemm8_in.bin ({len(blob)} bytes)")
        return
    out = Path("build/gemm8_out.bin").read_bytes()
    ok = True
    for c, ((name, M, K, N, ys, sh), (ref, mag)) in enumerate(zip(CASES, refs)):
        area = out[c * 0x400000:(c + 1) * 0x400000]
        y = np.frombuffer(area, dtype="<f4", count=N * ys // 4).reshape(N, ys // 4)[:, :M].astype(np.float64)
        err = np.abs(y - ref)
        bad = int((err > 1e-4 * mag + 1e-6).sum())
        rel = (err / np.maximum(mag, 1e-30)).max()
        tiles = N // 16
        per_tile = [float((err[t * 16:(t + 1) * 16] / np.maximum(mag[t * 16:(t + 1) * 16], 1e-30)).max()) for t in range(tiles)]
        print(f"case {name} M={M} K={K} N={N} shift={sh}: max err/|terms| {rel:.2e}  bad={bad}/{y.size}  per-tile " + " ".join(f"{p:.1e}" for p in per_tile))
        if bad or not np.isfinite(y).all():
            ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
