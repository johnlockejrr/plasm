"""Turn the engine log of a -DPLASM_PROFILE build into a per-kernel table for the prefill phase.

    python3 -m plasm_serve.profreport /tmp/engine.log [--block N] [--consts PATH]

Every dispatch in a profile build is followed by a sync, so each row is enqueue + GPU execution + sync latency.
The smallest average over frequently called kernels is taken as the fixed per-dispatch cost and is shown separately,
so the 'GPU est.' column is closer to real kernel time.  'host/other' is wall time not covered by any dispatch
(token embedding, PLE lookup, readbacks, CPU work between kernels)."""
import argparse
import os
import re
import sys

CATS = (("MoE experts/router", ("MOE_", "RTR_", "ROUTER", "TOPK", "DEDUP")),
        ("linear (GEMV/LM head)", ("GEMV_", "LMHEAD", "QUANT_")),
        ("GDN (conv/delta)", ("DELTA", "CONV4", "GDN_")),
        ("attention", ("GQA", "QK_NORM")),
        ("hyper-connections", ("HC_", "INIT_HC")),
        ("copy/zero/other", ()))


def load_names(path):
    names = {}
    for line in open(path):
        m = re.match(r"\s*%define\s+KSLOT_(\w+)\s+(0x[0-9A-Fa-f]+)", line)
        if m and not m.group(1).startswith(("HOST_", "KERNARG", "CODE_SIZE", "ARENA")):
            names.setdefault(int(m.group(2), 16), m.group(1))
    return names


def parse(text):
    blocks, cur = [], None
    for line in text.splitlines():
        if line.startswith("PROFBEGIN"):
            cur = {"rows": [], "wall": 0, "tokens": 0}
        elif cur is not None and line.startswith("PROF slot="):
            m = re.match(r"PROF slot=([0-9a-f]+) n=([0-9a-f]+) ns=([0-9a-f]+)", line)
            if m:
                cur["rows"].append(tuple(int(g, 16) for g in m.groups()))
        elif cur is not None and line.startswith("PROFWALL"):
            m = re.match(r"PROFWALL ns=([0-9a-f]+) tokens=([0-9a-f]+)", line)
            if m:
                cur["wall"], cur["tokens"] = int(m.group(1), 16), int(m.group(2), 16)
        elif cur is not None and line.startswith("PROFEND"):
            blocks.append(cur)
            cur = None
    return blocks


def name_of(names, slot):
    if slot in names:
        return names[slot]
    lower = [s for s in names if s <= slot]
    return "%s+0x%x" % (names[max(lower)], slot - max(lower)) if lower else "slot_0x%x" % slot


def category(name):
    for cat, keys in CATS[:-1]:
        if any(k in name for k in keys):
            return cat
    return CATS[-1][0]


def report(block, names, out=sys.stdout):
    rows = [(name_of(names, s), n, ns) for s, n, ns in block["rows"]]
    wall, toks = block["wall"], block["tokens"]
    total = sum(ns for _, _, ns in rows)
    calls = sum(n for _, n, _ in rows)
    freq = [ns / n for _, n, ns in rows if n >= 10]
    floor = min(freq) if freq else 0.0
    est = max(total - calls * floor, 0.0)
    w = out.write
    w("prefill: %d tokens, wall %.1f ms  ->  %.0f tok/s\n" % (toks, wall / 1e6, toks / (wall / 1e9) if wall else 0))
    w("dispatches: %d, summed %.1f ms (%.0f%% of wall); fixed per-dispatch cost ~%.0f us => GPU est. %.1f ms\n" % (
        calls, total / 1e6, 100.0 * total / wall if wall else 0, floor / 1e3, est / 1e6))
    w("host/other (wall not inside any dispatch): %.1f ms\n\n" % (max(wall - total, 0) / 1e6))
    w("%-26s %8s %10s %9s %8s %9s\n" % ("kernel", "calls", "total ms", "avg us", "% wall", "GPU est ms"))
    for name, n, ns in sorted(rows, key=lambda r: -r[2]):
        w("%-26s %8d %10.1f %9.1f %7.1f%% %10.1f\n" % (name, n, ns / 1e6, ns / n / 1e3, 100.0 * ns / wall if wall else 0,
                                                       max(ns - n * floor, 0) / 1e6))
    w("\n%-26s %8s %10s %8s\n" % ("category", "calls", "total ms", "% wall"))
    agg = {}
    for name, n, ns in rows:
        c = agg.setdefault(category(name), [0, 0])
        c[0] += n
        c[1] += ns
    for cat, (n, ns) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
        w("%-26s %8d %10.1f %7.1f%%\n" % (cat, n, ns / 1e6, 100.0 * ns / wall if wall else 0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--block", type=int, default=-1, help="which PROFBEGIN block (default: the one that prefilled the most tokens)")
    ap.add_argument("--consts")
    a = ap.parse_args(argv)
    here = os.path.dirname(os.path.abspath(__file__))
    consts = a.consts
    if not consts:
        for arch in ("gfx1151", "gfx1201"):
            c = os.path.join(here, "..", "..", "kernels", arch, "qwen4", "qwen4_consts.inc")
            if os.path.exists(c):
                consts = c
                break
    blocks = parse(open(a.log, errors="replace").read())
    if not blocks:
        sys.exit("no PROFBEGIN/PROFEND block in %s (was the engine built with NASM_EXTRA=-DPLASM_PROFILE?)" % a.log)
    block = blocks[a.block] if a.block >= 0 else max(blocks, key=lambda b: b["tokens"])
    report(block, load_names(consts))


if __name__ == "__main__":
    main()
