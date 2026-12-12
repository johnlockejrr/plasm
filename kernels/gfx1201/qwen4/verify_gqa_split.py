#!/usr/bin/env python3
"""verify_gqa_split.py - test data + reference for k_gqa_split / k_gqa_combine (split-KV GQA decode, F16 KV cache).

    python3 verify_gqa_split.py --selftest   # numpy emulation of the kernels' index math vs. plain softmax (no GPU)
    python3 verify_gqa_split.py --gen        # write build/gqa_job.bin
    ./build/test_gqa                         # needs /dev/kfd; writes build/gqa_out.bin
    python3 verify_gqa_split.py --check      # compare with the float64 reference

(`make test-gqa` runs gen, the test and check.)
"""
import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")
JOB = os.path.join(BUILD, "gqa_job.bin")
OUT = os.path.join(BUILD, "gqa_out.bin")
SPLIT8 = "--split8" in sys.argv        # test k_gqa_split8 (8 query heads per wave) instead of k_gqa_split

MAX_SEQ = 4096                      # cache rows allocated in the test
SCALE = np.float32(0.0625)
CASES = [(1, 1), (1, 4), (127, 4), (129, 4), (1000, 4), (3000, 4), (4093, 1), (2047, 4)]   # (seq_len, ntok)
OUT_STRIDE = 64 * 1024              # bytes reserved for one case's output (nhid <= 64 -> 64 KiB)


def nch_for(seq_len, ntok):
    """Same rule as the host code: ceil((seq_len + ntok - 1) / 128), at least 4, rounded up to a power of two."""
    need = max(4, (seq_len + ntok - 1 + 127) // 128)
    n = 4
    while n < need:
        n *= 2
    return n


def make_data(seed=1234):
    rng = np.random.default_rng(seed)
    K = (rng.standard_normal((MAX_SEQ, 2, 256)) * 1.5).astype(np.float16)
    V = rng.standard_normal((MAX_SEQ, 2, 256)).astype(np.float16)
    return rng, K, V


def case_inputs(rng, ntok):
    nhid = ntok * 16
    Q = (rng.standard_normal((nhid, 256)) * 1.0).astype(np.float32)
    G = (rng.standard_normal((nhid, 256)) * 2.0).astype(np.float32)
    return Q, G


def reference(Q, G, K, V, seq_len, ntok):
    out = np.zeros_like(Q, dtype=np.float64)
    Kd, Vd = K.astype(np.float64), V.astype(np.float64)
    for hid in range(ntok * 16):
        tok, h = divmod(hid, 16)
        kvh = h // 8
        n = seq_len + tok
        s = (Kd[:n, kvh, :] @ Q[hid].astype(np.float64)) * float(SCALE)
        p = np.exp(s - s.max())
        p /= p.sum()
        o = p @ Vd[:n, kvh, :]
        out[hid] = o / (1.0 + np.exp(-G[hid].astype(np.float64)))
    return out


def emulate(Q, G, K, V, seq_len, ntok):
    """float32 emulation of the two kernels, including the tgid decode, empty chunks and the 4-at-a-time merge."""
    nhid, nch = ntok * 16, nch_for(seq_len, ntok)
    log2 = nch.bit_length() - 1
    partO = np.zeros((nhid * nch, 256), np.float32)
    partM = np.full(nhid * nch, np.float32(-2.0 ** 99), np.float32)
    partL = np.zeros(nhid * nch, np.float32)
    LOG2E = np.float32(1.4426950408889634)
    for tgid in range(nhid << log2):
        chunk, hid = tgid & (nch - 1), tgid >> log2
        tok, kvh = hid >> 4, (hid >> 3) & 1
        seq_t = seq_len + tok
        start, end = chunk * 128, min(chunk * 128 + 128, seq_t)
        m, l, o = np.float32(-2.0 ** 99), np.float32(0), np.zeros(256, np.float32)
        for t in range(start, end):
            s = np.float32(np.dot(K[t, kvh].astype(np.float32), Q[hid])) * SCALE
            nm = max(m, s)
            alpha, p = np.exp2((m - nm) * LOG2E), np.exp2((s - nm) * LOG2E)
            l = l * alpha + p
            o = o * alpha + p * V[t, kvh].astype(np.float32)
            m = nm
        partO[tgid], partM[tgid], partL[tgid] = o, m, l
    out = np.zeros((nhid, 256), np.float32)
    for hid in range(nhid):
        M, L, O = np.float32(-2.0 ** 99), np.float32(0), np.zeros(256, np.float32)
        base = hid * nch
        for c in range(0, nch, 4):
            for i in range(4):
                mi, li, Oi = partM[base + c + i], partL[base + c + i], partO[base + c + i]
                Mn = max(mi, M)
                a, b = np.exp2((M - Mn) * LOG2E), np.exp2((mi - Mn) * LOG2E)
                L = L * a + li * b
                O = O * a + Oi * b
                M = Mn
        out[hid] = O / L / (np.float32(1) + np.exp2(G[hid] * np.float32(-1.4426950408889634)))
    return out


def tolerance_ok(got, ref, label, rtol=2e-3, atol=2e-3):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > (atol + rtol * np.abs(ref))
    print(f"  {label}: max abs err {err.max():.3e}  (max |ref| {np.abs(ref).max():.3f})  {'OK' if not bad.any() else 'FAIL'}")
    return not bad.any()


def selftest():
    rng, K, V = make_data()
    ok = True
    for seq_len, ntok in CASES:
        if seq_len > 1500:           # keep the python emulation fast; the GPU test runs all of them
            continue
        Q, G = case_inputs(rng, ntok)
        ok &= tolerance_ok(emulate(Q, G, K, V, seq_len, ntok), reference(Q, G, K, V, seq_len, ntok),
                           f"seq_len={seq_len} ntok={ntok} nch={nch_for(seq_len, ntok)}", 1e-4, 1e-4)
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def gen():
    rng, K, V = make_data()
    os.makedirs(BUILD, exist_ok=True)
    img = bytearray()
    relocs = []
    disp = []

    def alloc(nbytes, align=4096):
        off = (len(img) + align - 1) // align * align
        img.extend(bytes(off + nbytes - len(img)))
        return off

    def put(off, arr):
        b = arr.tobytes()
        img[off:off + len(b)] = b

    out_base = alloc(OUT_STRIDE * len(CASES))
    k_off, v_off = alloc(K.nbytes), alloc(V.nbytes)
    put(k_off, K)
    put(v_off, V)
    for ci, (seq_len, ntok) in enumerate(CASES):
        nhid, nch = ntok * 16, nch_for(seq_len, ntok)
        Q, G = case_inputs(rng, ntok)
        q_off, g_off = alloc(Q.nbytes), alloc(G.nbytes)
        po_off, pm_off = alloc(nhid * nch * 1024), alloc(nhid * nch * 8)
        put(q_off, Q)
        put(g_off, G)
        ka1, ka2 = alloc(128, 128), alloc(128, 128)
        log2 = nch.bit_length() - 1
        # split kernarg
        for o, v in ((0x00, po_off), (0x08, q_off), (0x10, k_off), (0x18, v_off), (0x20, pm_off)):
            img[ka1 + o:ka1 + o + 8] = struct.pack("<Q", v)
            relocs.append(ka1 + o)
        img[ka1 + 0x28:ka1 + 0x38] = struct.pack("<IfII", seq_len, float(SCALE), log2, 0)
        # combine kernarg
        for o, v in ((0x00, out_base + ci * OUT_STRIDE), (0x08, po_off), (0x10, pm_off), (0x18, g_off)):
            img[ka2 + o:ka2 + o + 8] = struct.pack("<Q", v)
            relocs.append(ka2 + o)
        img[ka2 + 0x20:ka2 + 0x24] = struct.pack("<I", nch)
        if SPLIT8:
            disp.append((2, ((ntok * 2) << log2) * 32, 32, 0, ka1))
        else:
            disp.append((0, (nhid << log2) * 32, 32, 0, ka1))
        disp.append((1, nhid * 32, 32, 0, ka2))
    # keep the inputs for --check (same generator order)
    ndisp, nreloc = len(disp), len(relocs)
    tab = b"".join(struct.pack("<IIIIQQ", k, g, b, l, ka, 0) for k, g, b, l, ka in disp)
    tab += b"".join(struct.pack("<Q", r) for r in relocs)
    img_start = (0x40 + len(tab) + 4095) // 4096 * 4096
    total = img_start + len(img)
    hdr = struct.pack("<IIQQQQ", ndisp, nreloc, total, out_base, OUT_STRIDE * len(CASES), img_start).ljust(0x40, b"\0")
    with open(JOB, "wb") as f:
        f.write(hdr + tab + bytes(img_start - 0x40 - len(tab)) + bytes(img))
    print(f"wrote {JOB}: {len(CASES)} cases, {ndisp} dispatches, {total / 1e6:.1f} MB")
    return 0


def check():
    rng, K, V = make_data()
    raw = np.fromfile(OUT, dtype=np.uint8)
    ok = True
    for ci, (seq_len, ntok) in enumerate(CASES):
        nhid = ntok * 16
        Q, G = case_inputs(rng, ntok)
        got = raw[ci * OUT_STRIDE: ci * OUT_STRIDE + nhid * 1024].view(np.float32).reshape(nhid, 256)
        ok &= tolerance_ok(got, reference(Q, G, K, V, seq_len, ntok),
                           f"seq_len={seq_len:5d} ntok={ntok} nch={nch_for(seq_len, ntok):3d}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--gen", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--split8", action="store_true", help="--gen: dispatch k_gqa_split8 (one wave per token and KV head) instead of k_gqa_split")
    a = ap.parse_args()
    sys.exit(selftest() if a.selftest else gen() if a.gen else check())
