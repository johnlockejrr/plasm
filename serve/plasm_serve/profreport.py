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
            parts = line.split()
            cur = {"rows": [], "wall": 0, "tokens": 0, "kind": parts[1] if len(parts) > 1 else "prefill"}
        elif cur is not None and line.startswith("PROF slot="):
            m = re.match(r"PROF slot=([0-9a-f]+)(?: ph=([0-9a-f]+))? n=([0-9a-f]+) ns=([0-9a-f]+)", line)
            if m:
                slot, ph, n, ns = m.groups()
                cur["rows"].append((int(slot, 16), int(n, 16), int(ns, 16), int(ph, 16) if ph else 0))
        elif cur is not None and line.startswith("PROFWALL"):
            m = re.match(r"PROFWALL ns=([0-9a-f]+) tokens=([0-9a-f]+)(?: steps=([0-9a-f]+))?", line)
            if m:
                cur["wall"], cur["tokens"] = int(m.group(1), 16), int(m.group(2), 16)
                cur["steps"] = int(m.group(3), 16) if m.group(3) else 0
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
    name = name.replace("draft:", "")
    for cat, keys in CATS[:-1]:
        if any(k in name for k in keys):
            return cat
    return CATS[-1][0]


def report(block, names, out=sys.stdout):
    rows = [(("draft:" if ph else "") + name_of(names, s), n, ns) for s, n, ns, ph in block["rows"]]
    wall, toks = block["wall"], block["tokens"]
    total = sum(ns for _, _, ns in rows)
    calls = sum(n for _, n, _ in rows)
    freq = [ns / n for _, n, ns in rows if n >= 10]
    floor = min(freq) if freq else 0.0
    est = max(total - calls * floor, 0.0)
    w = out.write
    w("%s: %d tokens, wall %.1f ms  ->  %.0f tok/s\n" % (block.get("kind", "prefill"), toks, wall / 1e6, toks / (wall / 1e9) if wall else 0))
    w("dispatches: %d, summed %.1f ms (%.0f%% of wall); fixed per-dispatch cost ~%.0f us => GPU est. %.1f ms\n" % (
        calls, total / 1e6, 100.0 * total / wall if wall else 0, floor / 1e3, est / 1e6))
    w("host/other (wall not inside any dispatch): %.1f ms\n" % (max(wall - total, 0) / 1e6))
    steps = block.get("steps", 0)
    if block.get("kind") == "decode" and steps:
        w("engine steps: %d -> %.2f tokens/step, %.1f ms/step wall, %.0f dispatches/step, %.2f ms/step outside dispatches (host + frontend round trip)\n" % (
            steps, toks / steps, wall / steps / 1e6, calls / steps, max(wall - total, 0) / steps / 1e6))
    dr = sum(ns for nm, _, ns in rows if nm.startswith("draft:"))
    dn = sum(n for nm, n, _ in rows if nm.startswith("draft:"))
    if dr:
        w("draft steps (qwen4_mtp_step): %d dispatches, %.1f ms (%.0f%% of wall)%s\n" % (
            dn, dr / 1e6, 100.0 * dr / wall if wall else 0,
            "; %.1f ms/step" % (dr / block["steps"] / 1e6) if block.get("steps") else ""))
    w("\n")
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
    ap.add_argument("--kind", default="prefill", choices=("prefill", "decode"), help="which window to report (default prefill)")
    ap.add_argument("--block", type=int, default=-1, help="index among the blocks of that kind (default: the one with the most tokens)")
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
    blocks = [b for b in blocks if b["kind"] == a.kind]
    if not blocks:
        sys.exit("no %s block in %s" % (a.kind, a.log))
    block = blocks[a.block] if a.block >= 0 else max(blocks, key=lambda b: b["tokens"])
    report(block, load_names(consts))


if __name__ == "__main__":
    main()
