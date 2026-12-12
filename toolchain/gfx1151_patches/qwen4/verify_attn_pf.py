#!/usr/bin/env python3
"""verify_attn_pf.py - test data, lane-level model and reference for k_attn_pf_wmma (flash-style prefill attention, f16 WMMA).

    python3 verify_attn_pf.py --selftest      # lane-level numpy model of the kernel's dataflow vs float64 reference (no GPU)
    python3 verify_attn_pf.py --gen           # write build/gqa_job.bin (the job format of test_attn / emu_attn_pf.py)
    ./build/test_attn                         # needs /dev/kfd; writes build/gqa_out.bin and prints the elapsed time per dispatch
    python3 verify_attn_pf.py --check         # compare with the float64 reference
    python3 verify_attn_pf.py --gen --bench   # timing cases only (large seq_len x ntok): run test_attn, read the "elapsed" lines

(`make -f Makefile.attn test-attn` runs selftest, gen, the test and check.)

The kernel computes, for ntok query tokens (token t sees the first seq_len + t cache positions) and 16 query heads that share
2 KV heads:   out[t, h, :] = softmax(scale * K[:n, kvh] @ q) @ V[:n, kvh] * sigmoid(gate[t, h, :])
exactly what k_gqa_split8 + k_gqa_combine compute, but with f16 WMMA tiles: Q is rounded to f16 once, probabilities are rounded
to f16 before the PV product (both round toward zero, v_cvt_pk_rtz), K / V are the f16 cache values, accumulation and softmax
statistics are f32.  Expect ~1e-3 relative differences from the f32 kernels (the level of llama.cpp's f16 flash attention).
"""
import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
BUILD = os.path.join(HERE, "build")
JOB = os.path.join(BUILD, "gqa_job.bin")
OUT = os.path.join(BUILD, "gqa_out.bin")

SCALE = np.float32(0.0625)
LOG2E = np.float32(1.4426950408889634)
KIDX = 0                              # kernel slot in the job player (buffer + KIDX * 0x4000; this kernel is ~11 KB)
LDS_BYTES = 54528
OUT_STRIDE = 1 << 20                  # bytes reserved for one case's output (at least)
CASES = [(1, 1), (1, 4), (15, 3), (16, 16), (127, 4), (129, 17), (1000, 4), (1000, 40), (2047, 33), (3000, 17)]   # (seq_len, ntok)
BENCH = [(1024, 256), (3584, 256), (7680, 256)]                                                                  # (seq_len, ntok)
BENCH_REPEATS = 3                     # dispatches per bench case (the first is cold)
NEG = np.float32(-2e30)               # masked score (below the running-max initial value -1e30)
M0 = np.float32(-1e30)


def make_kv(seed=1234, max_seq=4160):
    rng = np.random.default_rng(seed)
    K = (rng.standard_normal((max_seq, 2, 256)) * 1.5).astype(np.float16)
    V = rng.standard_normal((max_seq, 2, 256)).astype(np.float16)
    return rng, K, V


def case_inputs(rng, ntok):
    Q = rng.standard_normal((ntok * 16, 256)).astype(np.float32)
    G = (rng.standard_normal((ntok * 16, 256)) * 2.0).astype(np.float32)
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
        out[hid] = (p @ Vd[:n, kvh, :]) / (1.0 + np.exp(-G[hid].astype(np.float64)))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Lane-level model of one wave (32 lanes) of the kernel.  Names follow the assembly (see k_attn_pf_wmma.asm).
# ---------------------------------------------------------------------------------------------------------------------
def wmma_f16(A, B, C):
    """gfx11 v_wmma_f32_16x16x16_f16.  A, B: [32 lanes][16] f16 (lanes 16..31 duplicate lanes 0..15); C: [8 vgprs][32 lanes] f32.
    A matrix row m = lane m, B matrix column n = lane n.  D[2*i + l//16][l % 16] is returned in vgpr i of lane l."""
    assert np.array_equal(A[:16], A[16:]) and np.array_equal(B[:16], B[16:]), "operands of lanes 16..31 must duplicate lanes 0..15"
    Am = A[:16].astype(np.float32)                 # [m][k]
    Bm = B[:16].astype(np.float32).T               # [k][n]
    Dm = Am @ Bm                                   # [m][n]
    D = np.zeros((8, 32), np.float32)
    for i in range(8):
        for l in range(32):
            D[i, l] = C[i, l] + Dm[2 * i + l // 16, l % 16]
    return D


def permlanex16(x):
    """x: [..., 32] -> value of lane l ^ 16 (identity lane selects)."""
    return np.concatenate([x[..., 16:], x[..., :16]], axis=-1)


def f16r(x):
    return np.asarray(x, np.float32).astype(np.float16)


def emulate_wave(Q, G, K, V, seq_len, ntok, tile, kvh, head):
    """One wave = 16 consecutive tokens (tile) of one query head.  Returns out rows [16, 256] (rows beyond ntok are junk)."""
    tok0 = tile * 16
    tlast = min(tok0 + 15, ntok - 1)
    n_max = seq_len + tlast
    nblocks = (n_max + 15) // 16
    lane = np.arange(32)
    r, h = lane % 16, lane // 16
    tokc = np.minimum(tok0 + r, ntok - 1)                    # per-lane clamped token
    nrow = (seq_len + tokc).astype(np.int64)                 # keys visible to the row
    qrow = f16r(Q[tokc * 16 + head])                         # [32][256]  Q B operand source (lane r = row r)
    m = np.full(32, M0, np.float32)
    l = np.zeros(32, np.float32)
    O = np.zeros((16, 8, 32), np.float32)                    # O^T tiles: [tile t][vgpr i][lane]
    sc = np.float32(SCALE * LOG2E)
    for kb in range(nblocks):
        kg = kb * 16 + np.arange(16)
        valid_k = kg < n_max
        Kb = np.where(valid_k[:, None], K[np.minimum(kg, n_max - 1), kvh], np.float16(0))
        Vb = np.where(valid_k[:, None], V[np.minimum(kg, n_max - 1), kvh], np.float16(0))
        # ---- S^T = K Q^T : 16 WMMA over 16-dim chunks; A lane = key (l % 16), B lane = query row (l % 16)
        S = np.zeros((8, 32), np.float32)
        for c in range(16):
            A = np.tile(Kb[:, 16 * c:16 * c + 16], (2, 1))   # lanes 0..15 = keys, 16..31 duplicate
            B = qrow[:, 16 * c:16 * c + 16]
            S = wmma_f16(A, B, S)
        # lane (r, h), vgpr i  <->  key 2i + h of the block, query row r
        s = S * sc
        keyidx = kb * 16 + 2 * np.arange(8)[:, None] + h[None, :]            # [8][32]
        s = np.where(keyidx < nrow[None, :], s, NEG)
        blkmax = s.max(axis=0)
        blkmax = np.maximum(blkmax, permlanex16(blkmax))
        m_new = np.maximum(m, blkmax)
        alpha = np.exp2(m - m_new).astype(np.float32)
        p = np.exp2(s - m_new[None, :]).astype(np.float32)                   # masked -> exp2(-1e30) = 0
        lsum = p.sum(axis=0)
        lsum = lsum + permlanex16(lsum)
        l = l * alpha + lsum
        m = m_new
        O *= alpha[None, None, :]
        # ---- pack P^T to the PV B operand: slot s <-> key s.  pk_e = (p_2e, p_2e+1) as f16 pair of this lane's parity,
        # exchanged with lane^16 via permlanex16, then dword 2e = (h0.lo, h1.lo), dword 2e+1 = (h0.hi, h1.hi) by v_perm_b32
        own = f16r(p)                                                         # [8][32]  (own parity = h; vgpr i <-> key 2i + h)
        partner = permlanex16(own)
        B16 = np.zeros((32, 16), np.float16)
        for lane_i in range(32):
            for d in range(8):
                h0v = own[d, lane_i] if h[lane_i] == 0 else partner[d, lane_i]
                h1v = partner[d, lane_i] if h[lane_i] == 0 else own[d, lane_i]
                B16[lane_i, 2 * d], B16[lane_i, 2 * d + 1] = h0v, h1v
        # ---- V^T A operand per dim tile: lane = dim (l % 16), slot s = key s
        Vt = Vb.T                                                             # [256 dims][16 slots]
        for t in range(16):
            A = np.tile(Vt[16 * t:16 * t + 16, :], (2, 1))
            O[t] = wmma_f16(A, B16, O[t])
    # ---- epilogue: lane (r, h), tile t, vgpr i holds dim 16 t + 2 i + h of row r
    out = np.zeros((16, 256), np.float32)
    invl = (np.float32(1) / l).astype(np.float32)
    for t in range(16):
        for i in range(8):
            for lane_i in range(32):
                rr, hh = lane_i % 16, lane_i // 16
                d = 16 * t + 2 * i + hh
                out[rr, d] = O[t, i, lane_i] * invl[lane_i]
    gate = G[np.minimum(tok0 + np.arange(16), ntok - 1) * 16 + head]
    return out / (np.float32(1) + np.exp2(gate * np.float32(-LOG2E)))


def emulate(Q, G, K, V, seq_len, ntok):
    out = np.zeros((ntok * 16, 256), np.float32)
    for tile in range((ntok + 15) // 16):
        for head in range(16):
            o = emulate_wave(Q, G, K, V, seq_len, ntok, tile, head // 8, head)
            for rr in range(16):
                t = tile * 16 + rr
                if t < ntok:
                    out[t * 16 + head] = o[rr]
    return out


def tolerance_ok(got, ref, label, rtol=6e-3, atol=3e-3):
    err = np.abs(got.astype(np.float64) - ref)
    bad = err > (atol + rtol * np.abs(ref))
    print(f"  {label}: max abs err {err.max():.3e}  (max |ref| {np.abs(ref).max():.3f})  {'OK' if not bad.any() else 'FAIL'}")
    return not bad.any()


def selftest():
    rng, K, V = make_kv()
    ok = True
    for seq_len, ntok in CASES:
        if (seq_len + ntok) * ntok > 20000:         # keep the python model fast; the GPU test runs every case
            continue
        Q, G = case_inputs(rng, ntok)
        ok &= tolerance_ok(emulate(Q, G, K, V, seq_len, ntok), reference(Q, G, K, V, seq_len, ntok),
                           f"seq_len={seq_len:5d} ntok={ntok:3d}")
    print("selftest:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------------------------
# Job file for test_attn / emu_attn_pf.py (generic dispatch player, same format as test_gqa)
# ---------------------------------------------------------------------------------------------------------------------
GSTRIDES = {5: 3 * 65536, 7: 65536 + 4096 * 3}   # cases whose token groups are NOT contiguous (like the layer-major prefill's group blocks)


def gstride_of(ci):
    return GSTRIDES.get(ci, 65536)


def kernarg(out, q, k, v, g, seq_len, ntok, gstride):
    return struct.pack("<QQQQQIfII", out, q, k, v, g, seq_len, float(SCALE * LOG2E), ntok, gstride)


def scatter(arr, gstride):
    """[ntok*16, 256] f32 -> bytes laid out as groups of 4 tokens spaced gstride bytes apart"""
    ntok = arr.shape[0] // 16
    ng = (ntok + 3) // 4
    buf = np.zeros(ng * gstride, np.uint8)
    for t in range(ntok):
        o = (t >> 2) * gstride + (t & 3) * 16384
        buf[o:o + 16384] = arr[t * 16:(t + 1) * 16].reshape(-1).view(np.uint8)
    return buf


def gather(raw, gstride, ntok):
    out = np.zeros((ntok * 16, 256), np.float32)
    for t in range(ntok):
        o = (t >> 2) * gstride + (t & 3) * 16384
        out[t * 16:(t + 1) * 16] = raw[o:o + 16384].view(np.float32).reshape(16, 256)
    return out


def out_stride_of(cases):
    return max(OUT_STRIDE, max(((nt + 3) // 4) * (3 * 65536) for _, nt in cases))


def gen(bench=False):
    cases = BENCH if bench else CASES
    max_seq = max(sl + nt for sl, nt in cases) + 64
    rng, K, V = make_kv(max_seq=max_seq)
    os.makedirs(BUILD, exist_ok=True)
    img, relocs, disp = bytearray(), [], []

    def alloc(nbytes, align=4096):
        off = (len(img) + align - 1) // align * align
        img.extend(bytes(off + nbytes - len(img)))
        return off

    def put(off, arr):
        b = arr.tobytes()
        img[off:off + len(b)] = b

    stride = out_stride_of(cases)
    out_base = alloc(stride * len(cases))
    k_off, v_off = alloc(K.nbytes), alloc(V.nbytes)
    put(k_off, K)
    put(v_off, V)
    for ci, (seq_len, ntok) in enumerate(cases):
        Q, G = case_inputs(rng, ntok)
        gs = gstride_of(ci) if not bench else 65536
        qb, gb = scatter(Q, gs), scatter(G, gs)
        q_off, g_off = alloc(len(qb)), alloc(len(gb))
        img[q_off:q_off + len(qb)] = qb.tobytes()
        img[g_off:g_off + len(gb)] = gb.tobytes()
        ka = alloc(128, 128)
        img[ka:ka + 56] = kernarg(out_base + ci * stride, q_off, k_off, v_off, g_off, seq_len, ntok, gs)[:56]
        for o in (0x00, 0x08, 0x10, 0x18, 0x20):
            relocs.append(ka + o)
        nwg = ((ntok + 15) // 16) * 4                 # (token tile) x (4 groups of 4 heads)
        for _ in range(BENCH_REPEATS if bench else 1):
            disp.append((KIDX, nwg * 128, 128, LDS_BYTES, ka))
    ndisp, nreloc = len(disp), len(relocs)
    tab = b"".join(struct.pack("<IIIIQQ", k, g, b, l, ka, 0) for k, g, b, l, ka in disp)
    tab += b"".join(struct.pack("<Q", r) for r in relocs)
    img_start = (0x40 + len(tab) + 4095) // 4096 * 4096
    total = img_start + len(img)
    hdr = struct.pack("<IIQQQQ", ndisp, nreloc, total, out_base, stride * len(cases), img_start).ljust(0x40, b"\0")
    with open(JOB, "wb") as f:
        f.write(hdr + tab + bytes(img_start - 0x40 - len(tab)) + bytes(img))
    with open(os.path.join(BUILD, "attn_cases.txt"), "w") as f:
        f.write("bench\n" if bench else "check\n")
    print(f"wrote {JOB}: {len(cases)} cases, {ndisp} dispatches, {total / 1e6:.1f} MB")
    return 0


def check(only=None):
    mode = open(os.path.join(BUILD, "attn_cases.txt")).read().split()[0]
    if mode == "bench":
        print("bench job: no numerical check; use the 'elapsed' lines of test_attn")
        return 0
    cases = CASES
    max_seq = max(sl + nt for sl, nt in cases) + 64
    rng, K, V = make_kv(max_seq=max_seq)
    raw = np.fromfile(OUT, dtype=np.uint8)
    stride = out_stride_of(cases)
    ok = True
    for ci, (seq_len, ntok) in enumerate(cases):
        Q, G = case_inputs(rng, ntok)                 # the rng stream must advance for every case
        if only is not None and ci not in only:
            continue
        got = gather(raw[ci * stride: (ci + 1) * stride], gstride_of(ci), ntok)
        ok &= tolerance_ok(got, reference(Q, G, K, V, seq_len, ntok), f"case {ci}: seq_len={seq_len:5d} ntok={ntok:3d}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--gen", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--bench", action="store_true", help="--gen: large timing cases instead of the correctness cases")
    ap.add_argument("--only", default="", help="--check: comma separated case indices (after a partial emulator run)")
    a = ap.parse_args()
    only = set(int(x) for x in a.only.split(",")) if a.only else None
    sys.exit(selftest() if a.selftest else gen(a.bench) if a.gen else check(only))
