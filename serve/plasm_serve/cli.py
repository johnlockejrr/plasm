"""Minimal command-line client: keeps the engine resident and answers prompts interactively.

  python3 -m plasm_serve.cli --engine kernels/gfx1151/qwen4/build/qwen4_kfd \
      --model-dir /path/to/model-dir --gguf /path/to/model.gguf [--think|--no-think] [--temp T ...]
Type a message per line; /quit exits.  With --prompt it answers once and exits.
"""
import argparse
import sys
import time

from .engine import Engine
from .profiles import resolve
from .tokenizer import StreamDecoder, Tokenizer, render_chat


def main(argv=None):
    ap = argparse.ArgumentParser(prog="plasm_serve.cli")
    ap.add_argument("--engine", required=True, help="path to qwen4_kfd")
    ap.add_argument("--model-dir")
    ap.add_argument("--gguf", required=True, help="GGUF used for vocabulary and chat template")
    ap.add_argument("--model-name", default="qwen4-35b-a3b", help="selects the sampling profile")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--think", dest="thinking", action="store_true", default=None)
    g.add_argument("--no-think", dest="thinking", action="store_false")
    for f, t in (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float),
                 ("presence_penalty", float), ("frequency_penalty", float), ("repetition_penalty", float), ("seed", int)):
        ap.add_argument("--" + f.replace("_", "-").replace("temperature", "temp"), dest=f, type=t)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--prompt")
    ap.add_argument("--engine-log", help="file for the engine's own console output (default: discard)")
    a = ap.parse_args(argv)

    tok = Tokenizer.from_gguf(a.gguf)
    ov = {k: getattr(a, k) for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty",
                                      "frequency_penalty", "repetition_penalty", "seed")}
    params, prof, mode = resolve(a.model_name, a.thinking, ov)
    print("profile %s / %s: %s" % (prof, mode, params), file=sys.stderr)
    cmd = [a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else [])
    log = open(a.engine_log, "wb") if a.engine_log else open("/dev/null", "wb")
    t0 = time.time()
    eng = Engine(cmd, log=log)
    print("engine ready in %.1fs, context %d tokens" % (time.time() - t0, eng.max_ctx - 8), file=sys.stderr)
    history = []
    try:
        while True:
            if a.prompt is not None:
                line = a.prompt
            else:
                try:
                    line = input("> ")
                except EOFError:
                    break
                if line.strip() == "/quit":
                    break
                if not line.strip():
                    continue
            history.append({"role": "user", "content": line})
            kw = {} if a.thinking is None else {"enable_thinking": a.thinking}
            text = render_chat(tok.chat_template, history, True, **kw)
            ids = tok.encode(text)
            sd, reply, st, t1, n = StreamDecoder(tok), "", {}, time.time(), 0
            try:
                for t in eng.generate(ids, params, min(a.max_new, eng.max_ctx - 8 - len(ids)), stop_ids=tok.eos_ids, stats=st):
                    s = sd.push(t)
                    n += 1
                    reply += s
                    sys.stdout.write(s)
                    sys.stdout.flush()
            except KeyboardInterrupt:
                pass
            reply += sd.flush()
            dt = time.time() - t1
            print("\n[%d prompt + %d new tokens, %.1fs, %s]" % (len(ids), n, dt, st.get("reason", "?")), file=sys.stderr)
            history.append({"role": "assistant", "content": reply})
            if a.prompt is not None:
                break
    finally:
        eng.close()


if __name__ == "__main__":
    main()
