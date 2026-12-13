"""Diagnostic: how far does batched prefill drift from single-token prefill, as a function of prompt length?

Run once against an engine built with -DPLASM_NO_BATCH_PREFILL (--save FILE), then against the normal build
(--ref FILE).  For each prompt length it runs the prompt cold (no snapshots) and records the candidate logits of the
first decode steps; --ref prints max|dlogit| and whether the top-1 token agrees.  Only row 0 of decode step 1 is compared (it does not depend on the drafted tokens); the drafts are reported separately.
To get a noise floor, also compare a -DPLASM_NO_BATCH_PREFILL build with KV_TYPE=f32 against one with KV_TYPE=f16."""
import argparse
import json
import time

from .engine import Engine
from .sampler import SamplingParams
from .tokenizer import Tokenizer, render_chat


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--corpus", default=None,
                    help="text file used as filler instead of one repeated sentence (repeated filler makes the MoE router pick the same few experts, "
                         "which makes prefill look far faster than on real text): prompt = first REPEATS*8 words of the file (about 10 tokens per repeat)")
    ap.add_argument("--offset", type=int, default=0, help="with --corpus: first word of the filler (the server benchmark picks random starts)")
    ap.add_argument("--repeats", default="0,1,2,3,5,8,12,18,25,40,60,100",
                    help="comma list of prompt sizes (sentences of filler); 0 = just the question")
    ap.add_argument("--extra", default="0,1,2,3", help="extra filler words appended (shifts length mod 4)")
    ap.add_argument("--decode", type=int, default=0, help="after the sweep, generate this many tokens from the longest prompt and report decode tok/s and tokens per step")
    ap.add_argument("--save")
    ap.add_argument("--ref")
    ap.add_argument("--engine-log", default="/tmp/engine.log")
    a = ap.parse_args(argv)
    tok = Tokenizer.from_gguf(a.gguf)
    eng = Engine([a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else []), log=open(a.engine_log, "wb"))
    p = SamplingParams(temperature=0.0, repetition_penalty=1.0001)
    ref = json.load(open(a.ref)) if a.ref else None
    res = {}

    ttft = []

    def run(ids):
        steps = []
        del ttft[:]

        def trace(drafts, cands):
            steps.append({"drafts": list(drafts), "cands": [(list(i), list(l)) for i, l in cands]})

        t0 = time.time()
        for _ in eng.generate(ids, p, 3, trace=trace, snap_positions=()):
            if not ttft:
                ttft.append(time.time() - t0)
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

    def steps_diff(x, y):
        """Max |dlogit| over all rows of the first 3 decode steps, counting only steps whose drafted tokens agree."""
        worst, used = 0.0, 0
        for a_, b_ in zip(x[:3], y[:3]):
            if a_["drafts"] != b_["drafts"]:
                break
            used += 1
            for (xi, xl), (yi, yl) in zip(a_["cands"], b_["cands"]):
                m = dict(zip(xi, xl))
                worst = max([worst] + [abs(m[t] - l) for t, l in zip(yi, yl) if t in m])
        return worst, used

    print("%6s %6s | %s" % ("tokens", "n%4", "row0 top16 max|d|  row0 all max|d|  top1  drafts  steps<=3 max|d| (n)  ttft ms   prefill tok/s"))
    for r in [int(x) for x in a.repeats.split(",")]:
        for e in [int(x) for x in a.extra.split(",")]:
            if a.corpus:
                cw = open(a.corpus, errors="replace").read().split()
                filler = " ".join(cw[(a.offset + i) % len(cw)] for i in range(r * 8)) + " " if r else ""
            else:
                filler = "The quick brown fox jumps over the lazy dog. " * r
            text = filler + "word " * e + "What is 17 * 23? Answer briefly."
            ids = tok.encode(render_chat(tok.chat_template, [{"role": "user", "content": text}], True, enable_thinking=True))
            steps = run(ids)
            key = "%d_%d" % (r, e)
            res[key] = steps
            if ref is not None and key in ref:
                d1, d2, s1 = row0(steps, ref[key])
                sd = steps and ref[key] and steps[0]["drafts"] == ref[key][0]["drafts"]
                sw, su = steps_diff(steps, ref[key])
                print("%6d %6d | %12.4f %16.4f  %s  %s  %10.4f (%d)" % (len(ids), len(ids) % 4, d1, d2, "same" if s1 else "DIFF",
                                                                     "same" if sd else "differ", sw, su), end="")
                print("  %8.0f  %8.0f" % (ttft[0] * 1000, len(ids) / ttft[0]))
            else:
                print("%6d %6d | recorded   ttft %.0f ms  (%.0f tok/s)" % (len(ids), len(ids) % 4, ttft[0] * 1000, len(ids) / ttft[0]))
    if a.decode:
        st = {}
        text = "The quick brown fox jumps over the lazy dog. " * 100 + "Write a long, detailed story about a lighthouse keeper."
        ids = tok.encode(render_chat(tok.chat_template, [{"role": "user", "content": text}], True, enable_thinking=True))
        t_first = [None]
        n = 0
        t0 = time.time()
        for _ in eng.generate(ids, SamplingParams(temperature=0.0, repetition_penalty=1.0001), a.decode, stats=st):
            n += 1
            if t_first[0] is None:
                t_first[0] = time.time()
        t1 = time.time()
        steps_n = st.get("mtp_steps") or 0
        print("decode: %d tokens, ttft %.0f ms, %.1f tok/s, %.3f tokens/step (prompt %d tokens)" % (
            n, (t_first[0] - t0) * 1000, (n - 1) / (t1 - t_first[0]) if n > 1 else 0,
            st.get("n_decoded", n) / steps_n if steps_n else 0, len(ids)))
    eng.close()
    if a.save:
        json.dump(res, open(a.save, "w"))
        print("saved", a.save)


if __name__ == "__main__":
    main()
