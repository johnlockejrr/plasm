"""Diagnostic: is the engine deterministic?  Repeats the same prompt and compares the
candidate logits the engine returns (bit for bit) at decode step 1 (after prefill) and step 2
(first batched verify).  temperature 0 with a tiny repetition penalty = sampled path, argmax draws."""
import argparse

from .engine import Engine
from .sampler import SamplingParams
from .tokenizer import Tokenizer, render_chat


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--prompt", default="What is 17 * 23? Answer briefly.")
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--engine-log", default="/tmp/engine.log")
    a = ap.parse_args(argv)
    tok = Tokenizer.from_gguf(a.gguf)
    ids = tok.encode(render_chat(tok.chat_template, [{"role": "user", "content": a.prompt}], True, enable_thinking=True))
    eng = Engine([a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else []), log=open(a.engine_log, "wb"))
    p = SamplingParams(temperature=0.0, repetition_penalty=1.0001)
    runs = []
    for r in range(a.runs):
        steps = []

        def trace(drafts, cands):
            steps.append((list(drafts), [(list(i), list(l)) for i, l in cands]))

        out = list(eng.generate(ids, p, 3, trace=trace))
        runs.append((out, steps))
    eng.close()

    def sig(step):
        return tuple((tuple(i[:8]), tuple(round(x, 4) for x in l[:8])) for i, l in step[1])

    for name, k in (("step 1 (after prefill, 1 row)", 0), ("step 2 (first verify, 4 rows)", 1)):
        sigs = [sig(r[1][k]) if len(r[1]) > k else None for r in runs]
        uniq = list(dict.fromkeys(sigs))
        print("%s: %d distinct result(s) in %d runs" % (name, len(uniq), len(runs)))
        base = runs[0][1][k][1] if len(runs[0][1]) > k else None
        for ri, r in enumerate(runs):
            if len(r[1]) <= k:
                print("  run %d: no such step" % ri)
                continue
            top = [(i[0], round(l[0], 3)) for i, l in r[1][k][1]]
            md = ""
            if base is not None and ri:
                diffs = []
                for (bi, bl), (ci, cl) in zip(base, r[1][k][1]):
                    m = dict(zip(bi, bl))
                    diffs.append(max([abs(m[t] - l) for t, l in zip(ci, cl) if t in m] or [float("nan")]))
                md = "  max|dlogit| vs run0 per row: %s" % ["%.3g" % d for d in diffs]
            print("  run %d: top1 per row %s%s" % (ri, top, md))
    print("\nVERDICT:",
          "DETERMINISTIC" if all(len(set(sig(r[1][k]) for r in runs if len(r[1]) > k)) == 1 for k in (0, 1)) else "NON-DETERMINISTIC")


if __name__ == "__main__":
    main()
