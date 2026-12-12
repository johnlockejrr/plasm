"""Diagnostic: does restoring a prefix-cache snapshot give the same logits as a cold prefill?

Runs one prompt cold, then warm from snapshots at the end of the prompt and at a block-aligned / unaligned
position inside it, and compares the candidate logits the engine returns at decode step 1 and step 2.
Cold vs cold must be 0.  Warm from a block-aligned snapshot should be 0 too (same batching); the unaligned one
regroups the remaining tokens and may differ by the usual batching noise (a few tenths)."""
import argparse
import json

from .engine import Engine
from .sampler import SamplingParams
from .tokenizer import Tokenizer, render_chat


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--repeat", type=int, default=100, help="prompt length knob (sentences)")
    ap.add_argument("--save", help="write the cold logits (A, E) to this json file")
    ap.add_argument("--ref", help="compare this run's cold logits (A, E) with a json file written by --save (e.g. from a -DPLASM_NO_BATCH_PREFILL build)")
    ap.add_argument("--engine-log", default="/tmp/engine.log")
    a = ap.parse_args(argv)
    tok = Tokenizer.from_gguf(a.gguf)
    text = "The quick brown fox jumps over the lazy dog. " * a.repeat + "What is 17 * 23? Answer briefly."
    ids = tok.encode(render_chat(tok.chat_template, [{"role": "user", "content": text}], True, enable_thinking=True))
    other = tok.encode(render_chat(tok.chat_template, [{"role": "user", "content": "Hello?"}], True, enable_thinking=True))
    n = len(ids)
    aligned = (n // 2) // 4 * 4
    unaligned = aligned + 1
    eng = Engine([a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else []), log=open(a.engine_log, "wb"))
    p = SamplingParams(temperature=0.0, repetition_penalty=1.0001)

    def run(label, positions, prompt=ids):
        steps, st = [], {}

        def trace(drafts, cands):
            steps.append([(list(i), list(l)) for i, l in cands])

        out = list(eng.generate(prompt, p, 3, trace=trace, stats=st, snap_positions=positions))
        print("%-34s cached=%-5s out=%s" % (label, st.get("cached_tokens"), out))
        return steps

    def diff(x, y, k):
        if len(x) <= k or len(y) <= k:
            return "n/a"
        worst = 0.0
        same_top = True
        for (xi, xl), (yi, yl) in zip(x[k], y[k]):
            m = dict(zip(xi, xl))
            worst = max([worst] + [abs(m[t] - l) for t, l in zip(yi, yl) if t in m])
            same_top &= xi[0] == yi[0]
        return "max|dlogit| %.4f  top1 %s" % (worst, "same" if same_top else "DIFFERENT")

    print("prompt %d tokens; snapshots at %d (aligned), %d (unaligned), %d (end)" % (n, aligned, unaligned, n - 1))
    run("flush (other prompt)", [], other)
    cold = run("A cold, snap end+aligned", [aligned, n - 1])
    warm_end = run("B warm from end", [n - 1])
    run("flush (other prompt)", [], other)
    cold2 = run("C cold, snap aligned only", [aligned])
    warm_al = run("D warm from aligned", [])
    run("flush (other prompt)", [], other)
    cold_un = run("E cold, snap unaligned only", [unaligned])
    warm_un = run("F warm from unaligned", [])
    eng.close()
    print()
    for name, x, y in (("A vs C  (cold, cold)", cold, cold2), ("A vs B  (warm from end)", cold, warm_end),
                       ("A vs D  (warm, aligned)", cold, warm_al), ("A vs F  (warm, unaligned)", cold, warm_un),
                       ("A vs E  (cold, split at unaligned)", cold, cold_un), ("E vs F  (cold vs warm, same split)", cold_un, warm_un)):
        print("%-36s step1: %s | step2: %s" % (name, diff(x, y, 0), diff(x, y, 1)))
    if a.save:
        json.dump({"A": cold, "E": cold_un}, open(a.save, "w"))
        print("saved", a.save)
    if a.ref:
        r = json.load(open(a.ref))
        print()
        for name, x, y in (("this A vs ref A", cold, r["A"]), ("this E vs ref A", cold_un, r["A"]),
                           ("this E vs ref E", cold_un, r["E"])):
            print("%-36s step1: %s | step2: %s" % (name, diff(x, y, 0), diff(x, y, 1)))


if __name__ == "__main__":
    main()
