import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from plasm_serve.engine import Engine
from plasm_serve.sampler import SamplingParams, SamplerState, sample
import hashlib, struct

def logits(ctx, V=1000):
    h = int.from_bytes(hashlib.sha256(struct.pack("<%dI" % len(ctx), *ctx)).digest()[:8], "little")
    return np.random.default_rng(h).normal(0, 2, V).astype(np.float32)

def sequential(prompt, params, n, K=64, stop=()):
    st = SamplerState(params, prompt); ctx = list(prompt); out = []
    for _ in range(n):
        lg = logits(ctx); idx = np.argsort(-lg, kind="stable")[:K]
        t = sample(idx, lg[idx], st).token
        if t in stop: break
        ctx.append(t); out.append(t)
    return out

def main():
    eng = Engine([sys.executable, "-I", os.path.join(HERE, "fake_engine.py")])
    assert eng.vocab == 1000 and eng.max_k == 64
    prompt = [5, 6, 7, 8]
    # sampled, speculative path == plain sequential sampling for the same seed
    for kw in (dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, seed=3),
               dict(temperature=1.0, top_p=0.95, top_k=20, seed=4),
               dict(temperature=0.0, repetition_penalty=1.3, seed=1)):
        p = SamplingParams(**kw); st = {}
        got = list(eng.generate(prompt, p, 40, stats=st))
        assert got == sequential(prompt, SamplingParams(**kw), 40), kw
        assert len(got) == 40 and st["reason"] in ("length", "cancel"), st
    # greedy free-run
    got = list(eng.generate(prompt, SamplingParams(temperature=0.0), 25))
    assert got == sequential(prompt, SamplingParams(temperature=0.0), 25) and len(got) == 25
    # stop token ends generation and is not emitted
    ref = sequential(prompt, SamplingParams(temperature=0.7, seed=9), 30)
    stop = ref[11]; first = ref.index(stop)
    st = {}
    got = list(eng.generate(prompt, SamplingParams(temperature=0.7, seed=9), 30, stop_ids=[stop], stats=st))
    assert got == ref[:first] and st["reason"] == "stop", (got, ref[:first], st)
    # consumer abandons mid-stream; next request must still work (protocol resynchronised)
    g = eng.generate(prompt, SamplingParams(temperature=0.7, seed=2), 200)
    for _ in range(7): next(g)
    g.close()
    got = list(eng.generate(prompt, SamplingParams(temperature=0.7, seed=2), 10))
    assert got == sequential(prompt, SamplingParams(temperature=0.7, seed=2), 10)
    g = eng.generate(prompt, SamplingParams(temperature=0.0), 200)
    for _ in range(3): next(g)
    g.close()
    assert len(list(eng.generate(prompt, SamplingParams(temperature=0.0), 5))) == 5
    # context limit error
    try: list(eng.generate([1] * 4000, SamplingParams(), 200)); raise SystemExit("no error")
    except ValueError as e: assert "context length exceeded" in str(e)
    eng.close()
    print("engine client tests OK")

main()
