"""Diagnostic: compare the engine's own greedy decoding with the sampled (candidate) path at
temperature 0.  Both must produce the same tokens.  Usage as cli.py, plus --n."""
import argparse
import sys

from .engine import Engine
from .sampler import SamplingParams
from .tokenizer import Tokenizer, render_chat


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--prompt", default="What is 17 * 23? Answer briefly.")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--engine-log", default="/tmp/engine.log")
    a = ap.parse_args(argv)
    tok = Tokenizer.from_gguf(a.gguf)
    text = render_chat(tok.chat_template, [{"role": "user", "content": a.prompt}], True, enable_thinking=not a.no_think)
    ids = tok.encode(text)
    print("rendered prompt (%d tokens):\n%s\n---" % (len(ids), text))
    print("ids:", ids)
    eng = Engine([a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else []), log=open(a.engine_log, "wb"))
    def run(label, params, trace=None):
        out = list(eng.generate(ids, params, a.n, trace=trace))
        print("%-14s: %s" % (label, out))
        print("%-14s  %r" % ("", tok.decode(out)))
        return out

    g = SamplingParams(temperature=0.0)
    s_ = SamplingParams(temperature=0.0, repetition_penalty=1.0001)
    greedy = run("greedy #1", g)
    greedy2 = run("greedy #2", g)
    first = []

    def trace(drafts, cands):
        if len(first) < 2:
            first.append(1)
            print("  cands step %d: drafts=%s" % (len(first), drafts))
            for i, (ids_, lg) in enumerate(cands):
                print("    pos %d top5: %s" % (i, [(int(t), round(float(l), 2), tok.decode([int(t)])) for t, l in list(zip(ids_, lg))[:5]]))

    samp = run("sampled #1", s_, trace)
    samp2 = run("sampled #2", s_)
    print()
    for name, x in (("greedy #2", greedy2), ("sampled #1", samp), ("sampled #2", samp2)):
        d = next((i for i in range(min(len(greedy), len(x))) if greedy[i] != x[i]), None)
        print("%-10s vs greedy #1: %s" % (name, "IDENTICAL" if d is None and len(x) == len(greedy) else "first difference at index %s" % d))
    eng.close()


if __name__ == "__main__":
    main()
