"""Bandwidth roofline for one qwen4 decode step, computed from the GGUF tensor table.

    python3 -m plasm_serve.roofline FIRST.gguf [--bw 215] [--step-ms 27.6] [--tokens-per-step 2.4,3.43]

Per engine step the verify pass reads every dense trunk tensor and the LM head once, plus the experts that the B tokens
of the batch touch (expected number of distinct experts for B independent top-k routings; real routing overlaps more,
so this is an upper bound), and each of the K draft steps reads the MTP layer (dense tensors plus 8 experts) and the
compact draft head.  Dividing by the achievable memory bandwidth gives the step time no kernel can beat; comparing it
with the measured step time shows how much headroom kernel efficiency has and how much is structural."""
import argparse
import glob
import os
import re
import sys

from .gguf import read_tensor_infos

# ggml type id -> (elements per block, bytes per block)
TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
         11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66),
         17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
         24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2)}


# The qwen4 engine repacks these Q8_0 trunk tensors (and output.weight) to Q4_0 at load time and converts the F32 routers to
# BF16 (gguf_qwen4.asm step 6b / 7); the hc_* tensors stay Q8_0.  Only blk.0 .. blk.39 are repacked, not the MTP layer.
REPACK_Q4_SUFFIXES = ("attn_qkv_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
                      "attn_output.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")
Q8_0, F32, BF16 = 8, 0, 30


def engine_type(name, t, layer, n_trunk):
    """ggml type the engine actually streams for this tensor (after the load-time repack), plus a byte scale for F32 -> BF16."""
    if t == Q8_0 and (name == "output.weight" or (layer is not None and layer < n_trunk and name.endswith(REPACK_Q4_SUFFIXES))):
        return 2  # Q4_0
    return t


def tensor_bytes(dims, t):
    if t not in TYPES:
        raise ValueError("unknown ggml type %d" % t)
    n = 1
    for d in dims:
        n *= d
    el, by = TYPES[t]
    return n // el * by


def shards(path):
    m = re.match(r"(.*)-(\d+)-of-(\d+)\.gguf$", path)
    if not m:
        return [path]
    found = sorted(glob.glob("%s-*-of-%s.gguf" % (m.group(1), m.group(3))))
    return found or [path]


TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
              13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
              21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16"}
Q4_BYTES_PER_ELEM = 18 / 32.0   # Q4_0 (Q4_K is 144/256 = the same 0.5625)


def breakdown(tensors, n_trunk=40, mtp_layer=40, n_used=8, repack=True):
    """Bytes read per token for every tensor group (layer index removed) and ggml type: {(scope, group, type): [bytes, elements, count]}.
    Experts are scaled to the n_used experts a single token reads."""
    g = {}
    for name, dims, t in tensors:
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if repack:
            t = engine_type(m.group(2) if m else name, t, int(m.group(1)) if m else None, n_trunk)
            if m and m.group(2) == "ffn_gate_inp.weight" and t == F32:
                t = BF16
        if name == "output.weight":
            scope, grp = "head", "output.weight"
        elif m and int(m.group(1)) == mtp_layer:
            scope, grp = "mtp", m.group(2)
        elif m and int(m.group(1)) < n_trunk:
            scope, grp = "trunk", m.group(2)
        else:
            continue
        n = 1
        for d in dims:
            n *= d
        b = tensor_bytes(dims, t)
        if "_exps" in grp:
            f = n_used / float(dims[-1])
            b, n = b * f, n * f
        e = g.setdefault((scope, grp, TYPE_NAMES.get(t, str(t))), [0.0, 0.0, 0])
        e[0] += b
        e[1] += n
        e[2] += 1
    return g


def print_breakdown(g, out=sys.stdout, top=22):
    w = out.write
    rows = sorted(g.items(), key=lambda kv: -kv[1][0])
    tot = sum(v[0] for v in g.values())
    w("\nbytes read per token by tensor group (experts: the 8 a token uses); trunk + MTP layer + LM head\n")
    w("%-6s %-30s %-8s %5s %9s %6s %12s\n" % ("scope", "tensor", "type", "n", "MB/token", "%", "MB if 4.5bit"))
    for (scope, grp, ty), (b, n, c) in rows[:top]:
        w("%-6s %-30s %-8s %5d %9.1f %5.1f%% %12.1f\n" % (scope, grp, ty, c, b / 1e6, 100 * b / tot, min(b, n * Q4_BYTES_PER_ELEM) / 1e6))
    dense = sum(v[0] for k, v in g.items() if "_exps" not in k[1])
    dense_q4 = sum(min(v[0], v[1] * Q4_BYTES_PER_ELEM) for k, v in g.items() if "_exps" not in k[1])
    exps = sum(v[0] for k, v in g.items() if "_exps" in k[1])
    w("\ntotal per token: %.0f MB  (dense %.0f MB, experts %.0f MB)\n" % (tot / 1e6, dense / 1e6, exps / 1e6))
    w("if every dense tensor above 4.5 bit were Q4_0/Q4_K-sized: dense %.0f MB (saves %.0f MB per token, %.0f%% of all bytes)\n" % (
        dense_q4 / 1e6, (dense - dense_q4) / 1e6, 100 * (dense - dense_q4) / tot))


def analyse(tensors, n_trunk=40, n_used=8, mtp_layer=40, draft_head_mb=75.5, repack=True):
    """tensors: list of (name, dims, type).  Returns dict of byte counts."""
    a = {"trunk_dense": 0, "trunk_exp": 0, "n_expert": 0, "lm_head": 0, "mtp_dense": 0, "mtp_exp": 0, "skipped": 0}
    for name, dims, t in tensors:
        m = re.match(r"blk\.(\d+)\.(.*)", name)
        if repack:
            t = engine_type(m.group(2) if m else name, t, int(m.group(1)) if m else None, n_trunk)
            if m and m.group(2) == "ffn_gate_inp.weight" and t == F32:
                t = BF16
        b = tensor_bytes(dims, t)
        if name == "output.weight":
            a["lm_head"] += b
        elif m:
            layer, rest = int(m.group(1)), m.group(2)
            exp = "_exps" in rest
            if exp:
                a["n_expert"] = max(a["n_expert"], dims[-1])
            if layer == mtp_layer:
                a["mtp_exp" if exp else "mtp_dense"] += b
            elif layer < n_trunk:
                a["trunk_exp" if exp else "trunk_dense"] += b
            else:
                a["skipped"] += b
        else:
            a["skipped"] += b  # token_embd (row lookups only), output_norm, rope tables, ...
    a["draft_head"] = int(draft_head_mb * 1e6)
    a["n_used"] = n_used
    return a


def distinct(n_expert, n_used, b):
    return n_expert * (1.0 - (1.0 - n_used / n_expert) ** b)


def step_bytes(a, batch=4, drafts=3):
    ne = a["n_expert"] or 256
    per_trunk = a["trunk_exp"] / ne
    per_mtp = a["mtp_exp"] / ne
    verify_dense = a["trunk_dense"] + a["lm_head"]
    verify_exp = per_trunk * distinct(ne, a["n_used"], batch)
    draft_each = a["mtp_dense"] + per_mtp * a["n_used"] + a["draft_head"]
    return {"verify dense + LM head": verify_dense, "verify experts (%.1f distinct of %d)" % (distinct(ne, a["n_used"], batch), ne): verify_exp,
            "%d draft steps (MTP layer + draft head)" % drafts: drafts * draft_each}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--bw", type=float, default=215.0, help="achievable memory bandwidth, GB/s (Strix Halo LPDDR5X-8000 peak is 256)")
    ap.add_argument("--step-ms", type=float, default=27.6, help="measured wall time of one engine step")
    ap.add_argument("--tokens-per-step", default="2.4,3.43")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--drafts", type=int, default=3)
    ap.add_argument("--mtp-layer", type=int, default=40)
    ap.add_argument("--n-used", type=int, default=8)
    ap.add_argument("--as-stored", action="store_true", help="count the tensors as stored in the GGUF (no engine load-time repack)")
    ap.add_argument("--breakdown", action="store_true", help="also list the bytes per tensor group and type")
    a = ap.parse_args(argv)
    tensors = []
    for p in shards(a.gguf):
        tensors += read_tensor_infos(p)
    an = analyse(tensors, n_trunk=a.mtp_layer, n_used=a.n_used, mtp_layer=a.mtp_layer, repack=not a.as_stored)
    parts = step_bytes(an, a.batch, a.drafts)
    total = sum(parts.values())
    w = sys.stdout.write
    w("bytes as the engine reads them (%s)\n" % ("as stored in the GGUF" if a.as_stored else "after the load-time Q8_0 -> Q4_0 repack and F32 -> BF16 routers"))
    w("%d tensors from %d file(s); %d experts per layer, %d used per token\n\n" % (len(tensors), len(shards(a.gguf)), an["n_expert"], an["n_used"]))
    w("%-46s %10s %10s\n" % ("read per engine step (B=%d, K=%d)" % (a.batch, a.drafts), "MB", "ms @%.0f GB/s" % a.bw))
    for k, v in parts.items():
        w("%-46s %10.0f %10.2f\n" % (k, v / 1e6, v / (a.bw * 1e6)))
    ideal = total / (a.bw * 1e6)
    w("%-46s %10.0f %10.2f\n\n" % ("total", total / 1e6, ideal))
    w("measured step %.1f ms  ->  %.0f%% of the bandwidth roofline (ideal %.1f ms)\n" % (a.step_ms, 100 * ideal / a.step_ms, ideal))
    one = an["trunk_dense"] + an["lm_head"] + (an["trunk_exp"] / (an["n_expert"] or 256)) * an["n_used"]
    w("plain decode without speculation (1 token/step): %.0f MB -> ceiling %.0f tok/s\n\n" % (one / 1e6, 1e3 / (one / (a.bw * 1e6))))
    w("%-16s %12s %12s\n" % ("tokens/step", "roofline", "at measured"))
    for tps in [float(x) for x in a.tokens_per_step.split(",")]:
        w("%-16.2f %9.0f t/s %9.0f t/s\n" % (tps, tps * 1e3 / ideal, tps * 1e3 / a.step_ms))
    if a.breakdown:
        print_breakdown(breakdown(tensors, a.mtp_layer, a.mtp_layer, a.n_used, repack=not a.as_stored))


if __name__ == "__main__":
    main()
