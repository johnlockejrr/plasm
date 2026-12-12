"""Diagnostic: how far does batched prefill drift from single-token prefill, as a function of prompt length?

Run once against an engine built with -DPLASM_NO_BATCH_PREFILL (--save FILE), then against the normal build
(--ref FILE).  For each prompt length it runs the prompt cold (no snapshots) and records the candidate logits of the
first decode steps; --ref prints max|dlogit| and whether the top-1 token agrees.  A smooth growth with length is
accumulated rounding; a jump at some length points at a position-dependent defect."""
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
    ap.add_argument("--repeats", default="0,1,2,3,5,8,12,18,25,40,60,100",
                    help="comma list of prompt sizes (sentences of filler); 0 = just the question")
    ap.add_argument("--extra", default="0,1,2,3", help="extra filler words appended (shifts length mod 4)")
    ap.add_argument("--save")
    ap.add_argument("--ref")
    ap.add_argument("--engine-log", default="/tmp/engine.log")
    a = ap.parse_args(argv)
    tok = Tokenizer.from_gguf(a.gguf)
    eng = Engine([a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else []), log=open(a.engine_log, "wb"))
    p = SamplingParams(temperature=0.0, repetition_penalty=1.0001)
    ref = json.load(open(a.ref)) if a.ref else None
    res = {}

    def run(ids):
        steps = []

        def trace(drafts, cands):
            steps.append([(list(i), list(l)) for i, l in cands])

        list(eng.generate(ids, p, 3, trace=trace, snap_positions=()))
        return steps

    def diff(x, y, k):
        if len(x) <= k or len(y) <= k:
            return 0.0, True
        worst, same = 0.0, True
        for (xi, xl), (yi, yl) in zip(x[k], y[k]):
            m = dict(zip(xi, xl))
            worst = max([worst] + [abs(m[t] - l) for t, l in zip(yi, yl) if t in m])
            same &= xi[0] == yi[0]
        return worst, same

    print("%6s %6s | %s" % ("tokens", "n%4", "step1 max|d|  step2 max|d|  top1"))
    for r in [int(x) for x in a.repeats.split(",")]:
        for e in [int(x) for x in a.extra.split(",")]:
            text = "The quick brown fox jumps over the lazy dog. " * r + "word " * e + "What is 17 * 23? Answer briefly."
            ids = tok.encode(render_chat(tok.chat_template, [{"role": "user", "content": text}], True, enable_thinking=True))
            steps = run(ids)
            key = "%d_%d" % (r, e)
            res[key] = steps
            if ref is not None and key in ref:
                d1, s1 = diff(steps, ref[key], 0)
                d2, s2 = diff(steps, ref[key], 1)
                print("%6d %6d | %9.4f %12.4f  %s" % (len(ids), len(ids) % 4, d1, d2, "same" if s1 and s2 else "DIFFERENT"))
            else:
                print("%6d %6d | recorded" % (len(ids), len(ids) % 4))
    eng.close()
    if a.save:
        json.dump(res, open(a.save, "w"))
        print("saved", a.save)


if __name__ == "__main__":
    main()
