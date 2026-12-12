"""Diagnostic: how far does batched prefill drift from single-token prefill, as a function of prompt length?

Run once against an engine built with -DPLASM_NO_BATCH_PREFILL (--save FILE), then against the normal build
(--ref FILE).  For each prompt length it runs the prompt cold (no snapshots) and records the candidate logits of the
first decode steps; --ref prints max|dlogit| and whether the top-1 token agrees.  Only row 0 of decode step 1 is compared (it does not depend on the drafted tokens); the drafts are reported separately.
To get a noise floor, also compare a -DPLASM_NO_BATCH_PREFILL build with KV_TYPE=f32 against one with KV_TYPE=f16."""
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
            steps.append({"drafts": list(drafts), "cands": [(list(i), list(l)) for i, l in cands]})

        list(eng.generate(ids, p, 3, trace=trace, snap_positions=()))
        return steps

    def row0(x, y, top=16):
        """Step 1, row 0 (logits after the last prompt token: independent of the drafts).
        Returns (max|dlogit| over the top candidates of x, max over all shared candidates, same top-1)."""
        if not x or not y:
            return 0.0, 0.0, True
        (xi, xl), (yi, yl) = x[0]["cands"][0], y[0]["cands"][0]
        mx, my = dict(zip(xi, xl)), dict(zip(yi, yl))
        top_d = max([abs(mx[t] - my[t]) for t in xi[:top] if t in my] + [0.0])
        all_d = max([abs(mx[t] - my[t]) for t in mx if t in my] + [0.0])
        return top_d, all_d, xi[0] == yi[0]

    print("%6s %6s | %s" % ("tokens", "n%4", "row0 top16 max|d|  row0 all max|d|  top1  drafts"))
    for r in [int(x) for x in a.repeats.split(",")]:
        for e in [int(x) for x in a.extra.split(",")]:
            text = "The quick brown fox jumps over the lazy dog. " * r + "word " * e + "What is 17 * 23? Answer briefly."
            ids = tok.encode(render_chat(tok.chat_template, [{"role": "user", "content": text}], True, enable_thinking=True))
            steps = run(ids)
            key = "%d_%d" % (r, e)
            res[key] = steps
            if ref is not None and key in ref:
                d1, d2, s1 = row0(steps, ref[key])
                sd = steps and ref[key] and steps[0]["drafts"] == ref[key][0]["drafts"]
                print("%6d %6d | %12.4f %16.4f  %s  %s" % (len(ids), len(ids) % 4, d1, d2, "same" if s1 else "DIFF", "same" if sd else "differ"))
            else:
                print("%6d %6d | recorded" % (len(ids), len(ids) % 4))
    eng.close()
    if a.save:
        json.dump(res, open(a.save, "w"))
        print("saved", a.save)


if __name__ == "__main__":
    main()
