#!/usr/bin/env python3
"""verify_gemm5.py - oracle for k_gemm_q5k_nt (test_gemm5.asm).

  python3 verify_gemm5.py --selftest   # oracle sanity (no GPU)
  python3 verify_gemm5.py --gen        # writes build/gemm5_in.bin
  ./build/test_gemm5                   # runs on the GPU (needs /dev/kfd)
  python3 verify_gemm5.py --check      # compares build/gemm5_out.bin

Q5_K super-block (256 elements, 176 B): f16 d, f16 dmin, scales[12], qh[32], qs[128] (ggml block_q5_K);
Q8_1 block (32 elements, 40 B here): f32 d, f32 s = d * sum(q), 32 x i8.
Reference: y[t, m] = sum over sub-blocks of  d_x * d*sc * dot(q_w, q_x)  -  dmin*m * s_x   (float64), decoded with the ggml
get_scale_min_k4 / dequantize_row_q5_K layout (independent of the kernel's unpacking).
The kernel must not store the padded columns M..y_stride/4 (they stay 0 in the test's zero-filled output).
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

# name, M, K, N, y_stride (bytes per token), split_shift
CASES = [("A", 2048, 4096, 32, 8192, 1), ("B", 130, 512, 48, 1024, 1), ("C", 64, 256, 16, 512, 0), ("D", 8192, 256, 64, 32768, 2)]


def pack_scales(sc, mn):
    """sc, mn: (M, nsb, 8) uint8 6-bit -> (M, nsb, 12) as ggml quantize_row_q5_K_ref."""
    M, nsb, _ = sc.shape
    out = np.zeros((M, nsb, 12), dtype=np.uint8)
    for j in range(8):
        ls, lm = sc[:, :, j], mn[:, :, j]
        if j < 4:
            out[:, :, j] = ls
            out[:, :, j + 4] = lm
        else:
            out[:, :, j + 4] = (ls & 0xF) | ((lm & 0xF) << 4)
            out[:, :, j - 4] |= (ls >> 4) << 6
            out[:, :, j] |= (lm >> 4) << 6
    return out


def get_scale_min_k4(j, q):
    """ggml get_scale_min_k4 on q (..., 12) -> (sc, m) of sub-block j."""
    if j < 4:
        return q[..., j] & 63, q[..., j + 4] & 63
    return (q[..., j + 4] & 0xF) | ((q[..., j - 4] >> 6) << 4), (q[..., j + 4] >> 4) | ((q[..., j] >> 6) << 4)


def make_w(rng, M, K):
    nsb = K // 256
    d = (rng.random((M, nsb)) * 0.01 + 0.001).astype(np.float16)
    dmin = (rng.random((M, nsb)) * 0.01 + 0.001).astype(np.float16)
    sc = rng.integers(0, 64, size=(M, nsb, 8), dtype=np.uint8)
    mn = rng.integers(0, 64, size=(M, nsb, 8), dtype=np.uint8)
    q = rng.integers(0, 32, size=(M, nsb, 8, 32), dtype=np.uint8)          # q[m, sb, j, i]
    raw = np.zeros((M, nsb, 176), dtype=np.uint8)
    raw[:, :, 0:2] = d.view(np.uint8).reshape(M, nsb, 2)
    raw[:, :, 2:4] = dmin.view(np.uint8).reshape(M, nsb, 2)
    raw[:, :, 4:16] = pack_scales(sc, mn)
    qh = np.zeros((M, nsb, 32), dtype=np.uint8)
    for j in range(8):
        qh |= ((q[:, :, j, :] >> 4) & 1) << j
    raw[:, :, 16:48] = qh
    for g in range(4):
        raw[:, :, 48 + g * 32: 80 + g * 32] = (q[:, :, 2 * g, :] & 15) | ((q[:, :, 2 * g + 1, :] & 15) << 4)
    return d, dmin, raw, q


def decode_w(raw):
    """Independent decode of the raw bytes (ggml layout) -> d, dmin, sc[8], m[8], q[8][32]."""
    M, nsb, _ = raw.shape
    d = raw[:, :, 0:2].copy().view(np.float16).reshape(M, nsb).astype(np.float64)
    dmin = raw[:, :, 2:4].copy().view(np.float16).reshape(M, nsb).astype(np.float64)
    scales, qh, qs = raw[:, :, 4:16], raw[:, :, 16:48], raw[:, :, 48:176]
    sc = np.zeros((M, nsb, 8)); mn = np.zeros((M, nsb, 8)); q = np.zeros((M, nsb, 8, 32))
    u1, u2 = 1, 2
    for g in range(4):
        ql = qs[:, :, g * 32:(g + 1) * 32]
        for half, (j, u, shift) in enumerate(((2 * g, u1, 0), (2 * g + 1, u2, 4))):
            s, m = get_scale_min_k4(j, scales)
            sc[:, :, j], mn[:, :, j] = s, m
            q[:, :, j, :] = ((ql >> shift) & 15) + np.where((qh & u) != 0, 16, 0)
        u1 <<= 2
        u2 <<= 2
    return d, dmin, sc, mn, q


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


def reference(raw, xd, xs, xq):
    d, dmin, sc, mn, q = decode_w(raw)
    M, nsb = d.shape
    N = xd.shape[0]
    xq = xq.astype(np.float64).reshape(N, nsb, 8, 32)
    xd = xd.reshape(N, nsb, 8)
    xs = xs.reshape(N, nsb, 8)
    dot = np.einsum("msjl,nsjl->nmsj", q, xq)
    t1 = d[None, :, :, None] * sc[None] * xd[:, None] * dot
    t2 = dmin[None, :, :, None] * mn[None] * xs[:, None]
    y = (t1 - t2).sum(axis=(2, 3))
    mag = (np.abs(t1) + np.abs(t2)).sum(axis=(2, 3))
    return y, mag


def build():
    rng = np.random.default_rng(20261214)
    blobs, refs, table = [], [], []
    off = 128
    for name, M, K, N, ys, sh in CASES:
        d, dmin, wraw, q = make_w(rng, M, K)
        xd, xs, xq, xraw = make_x(rng, N, K)
        wb, xb = wraw.tobytes(), xraw.tobytes()
        woff = off
        off += (len(wb) + 63) // 64 * 64
        xoff = off
        off += (len(xb) + 63) // 64 * 64
        table.append(struct.pack("<8I", M, K, N, ys, sh, woff, xoff, 0))
        blobs += [(woff, wb), (xoff, xb)]
        refs.append(reference(wraw, xd, xs, xq))
    blob = bytearray(off)
    blob[:128] = b"".join(table).ljust(128, b"\0")
    for o, b in blobs:
        blob[o:o + len(b)] = b
    assert off < 0xFF0000, "input exceeds the test's input area"
    return bytes(blob), refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        rng = np.random.default_rng(1)
        d, dmin, wraw, q = make_w(rng, 8, 512)
        dd, ddmin, sc, mn, qq = decode_w(wraw)
        assert (qq == q).all(), "q round trip"
        # scales/mins round trip against the generator
        rng2 = np.random.default_rng(2)
        sc0 = rng2.integers(0, 64, size=(3, 2, 8), dtype=np.uint8)
        mn0 = rng2.integers(0, 64, size=(3, 2, 8), dtype=np.uint8)
        packed = pack_scales(sc0, mn0)
        for j in range(8):
            s, m = get_scale_min_k4(j, packed)
            assert (s == sc0[:, :, j]).all() and (m == mn0[:, :, j]).all(), f"scale round trip j={j}"
        xd, xs, xq, xraw = make_x(rng, 3, 512)
        ref, mag = reference(wraw, xd, xs, xq)
        # dense dequantised matmul
        w = (dd[:, :, None, None] * sc[:, :, :, None] * qq - ddmin[:, :, None, None] * mn[:, :, :, None]).reshape(8, 512)
        x = (xd[:, :, None] * xq.astype(np.float64)).reshape(3, 512)
        err = np.abs(x @ w.T - ref).max() / np.abs(ref).max()
        print(f"selftest: relative error {err:.2e}")
        sys.exit(0 if err < 1e-4 else 1)
    blob, refs = build()
    Path("build").mkdir(exist_ok=True)
    if a.gen:
        Path("build/gemm5_in.bin").write_bytes(blob)
        print(f"wrote build/gemm5_in.bin ({len(blob)} bytes)")
        return
    out = Path("build/gemm5_out.bin").read_bytes()
    ok = True
    for c, ((name, M, K, N, ys, sh), (ref, mag)) in enumerate(zip(CASES, refs)):
        area = out[c * 0x400000:(c + 1) * 0x400000]
        full = np.frombuffer(area, dtype="<f4", count=N * ys // 4).reshape(N, ys // 4).astype(np.float64)
        y = full[:, :M]
        pad = full[:, M:]
        err = np.abs(y - ref)
        bad = int((err > 1e-4 * mag + 1e-6).sum())
        pad_bad = int((pad != 0).sum())
        rel = (err / np.maximum(mag, 1e-30)).max()
        tiles = N // 16
        per_tile = [float((err[t * 16:(t + 1) * 16] / np.maximum(mag[t * 16:(t + 1) * 16], 1e-30)).max()) for t in range(tiles)]
        print(f"case {name} M={M} K={K} N={N} shift={sh}: max err/|terms| {rel:.2e}  bad={bad}/{y.size}  padded-column writes={pad_bad}  per-tile " + " ".join(f"{p:.1e}" for p in per_tile))
        if bad or pad_bad or not np.isfinite(y).all():
            ok = False
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
