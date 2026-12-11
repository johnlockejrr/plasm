#!/usr/bin/env python3
"""verify_topk.py - oracle for k_topk_s1 + k_topk_s2 (test_topk.asm).

  python3 verify_topk.py --gen     # writes build/topk_in.bin
  ./build/test_topk                # runs both stages on the GPU
  python3 verify_topk.py --check   # compares build/topk_out.bin

Three positions, K = 20 / 64 / 1:
  0: random normal logits
  1: heavy ties across the K boundary (40 x 9.0, 40 x 8.0) - any tied index is acceptable
  2: K = 1 with the maximum at the very last vocab index
A position passes when the returned values equal the K largest values exactly,
are in descending order, and every returned index is unique, in range, and
really holds the returned value.
"""
import argparse
import random
import struct
import sys
from pathlib import Path

V = 248320
KS = [20, 64, 1]
OUT_STRIDE = 0x400


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def build():
    rng = random.Random(20260211)
    pos = []
    # 0: random
    pos.append([f32(rng.gauss(0.0, 3.0)) for _ in range(V)])
    # 1: ties
    p1 = [f32(rng.gauss(0.0, 1.0)) for _ in range(V)]
    ids = rng.sample(range(V), 80)
    for i in ids[:40]:
        p1[i] = 9.0
    for i in ids[40:]:
        p1[i] = 8.0
    pos.append(p1)
    # 2: max at the last index
    p2 = [f32(rng.gauss(0.0, 3.0)) for _ in range(V)]
    p2[V - 1] = 100.0
    pos.append(p2)
    return pos


NEG = -2.0 ** 99


def tree_best(vals, ids):
    """The kernels' reduction tree: strict greater-than, lower thread id wins ties."""
    v = list(vals)
    i = list(ids)
    stride = 128
    while stride:
        for t in range(stride):
            if v[t + stride] > v[t]:
                v[t], i[t] = v[t + stride], i[t + stride]
        stride >>= 1
    return v[0], i[0]


def model_topk(logits, k):
    """Python model of k_topk_s1 + k_topk_s2 (algorithm only, not the ISA)."""
    lists_v, lists_i = [], []
    for wg in range(256):
        slot_i = [[wg * 256 + t + j * 65536 for j in range(4)] for t in range(256)]
        slot_v = [[logits[x] if x < V else NEG for x in row] for row in slot_i]
        wv, wi = [], []
        for _ in range(k):
            bv, bi = [], []
            for t in range(256):
                best_v, best_i = slot_v[t][0], slot_i[t][0]
                for j in range(1, 4):
                    if slot_v[t][j] > best_v:
                        best_v, best_i = slot_v[t][j], slot_i[t][j]
                bv.append(best_v)
                bi.append(best_i)
            v, i = tree_best(bv, bi)
            wv.append(v)
            wi.append(i)
            for t in range(256):
                for j in range(4):
                    if slot_i[t][j] == i:
                        slot_v[t][j] = NEG
        lists_v.append(wv)
        lists_i.append(wi)
    ptr = [0] * 256
    out_v, out_i = [], []
    for _ in range(k):
        heads = [lists_v[t][ptr[t]] if ptr[t] < k else NEG for t in range(256)]
        v, w = tree_best(heads, list(range(256)))
        out_v.append(v)
        out_i.append(lists_i[w][ptr[w]])
        ptr[w] += 1
    return out_v, out_i


def check_one(logits, k, val, idx):
    errs = []
    ref = sorted(logits, reverse=True)[:k]
    if val != ref:
        errs.append(f"values differ (got[:4]={val[:4]} ref[:4]={ref[:4]})")
    if any(val[i] < val[i + 1] for i in range(k - 1)):
        errs.append("not in descending order")
    if len(set(idx)) != k:
        errs.append("duplicate indices")
    bad = [i for i in idx if i >= V]
    if bad:
        errs.append(f"index out of range: {bad[:4]}")
    else:
        wrong = [(i, v) for i, v in zip(idx, val) if logits[i] != v]
        if wrong:
            errs.append(f"index/value mismatch, e.g. {wrong[:3]}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--model", action="store_true", help="check the algorithm with a Python model (no GPU)")
    args = ap.parse_args()
    pos = build()
    if args.model:
        ok = True
        for p, (logits, k) in enumerate(zip(pos, KS)):
            val, idx = model_topk(logits, k)
            errs = check_one(logits, k, val, idx)
            ok &= not errs
            print(f"model position {p} K={k:<3} {'PASS' if not errs else 'FAIL'} {errs}")
        sys.exit(0 if ok else 1)
    Path("build").mkdir(exist_ok=True)
    if args.gen:
        with open("build/topk_in.bin", "wb") as f:
            for p in pos:
                f.write(struct.pack(f"<{V}f", *p))
        print("wrote build/topk_in.bin")
    if args.check:
        ob = Path("build/topk_out.bin").read_bytes()
        ok_all = True
        for p, (logits, k) in enumerate(zip(pos, KS)):
            base = p * OUT_STRIDE
            val = list(struct.unpack_from(f"<{k}f", ob, base))
            idx = list(struct.unpack_from(f"<{k}I", ob, base + 0x100))
            errs = check_one(logits, k, val, idx)
            tag = "PASS" if not errs else "FAIL"
            ok_all &= not errs
            print(f"position {p} K={k:<3} {tag}  top idx={idx[:3]} val={[round(x, 4) for x in val[:3]]}")
            for e in errs:
                print("   ", e)
        print("VERIFIED PASS" if ok_all else "VERIFIED FAIL")
        sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
