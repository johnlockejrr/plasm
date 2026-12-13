#!/usr/bin/env python3
"""api_bench.py - same-machine prefill / decode benchmark of any OpenAI-compatible server (plasm serve, loom-serve, llama-server, ...).

  python3 tools/api_bench.py --url http://127.0.0.1:8000 --model qwen4-35b-a3b            # plasm
  python3 tools/api_bench.py --url http://127.0.0.1:8080 --model loom-fun-Qwen4-35B-A3B-UD-Q4_K_XL-loom   # loom

Prefill: POST /v1/chat/completions (--api completions for raw /v1/completions) with a prompt of about --sizes tokens (unique per run: a random
salt first, so no prefix cache can hit), max_tokens=1, stream.  prompt tokens come from the server's own usage, prefill tok/s = prompt tokens / time
to the first streamed token (includes the server's tokenisation and the first token).
Decode: a short prompt, max_tokens=--decode-tokens, temperature 0, stream; decode tok/s = (generated tokens - 1) / (last chunk - first chunk), and
the same on a repetitive prompt (where speculative decoding helps most) next to a natural-text one.
Stdlib only.  Never kill a GPU benchmark with SIGKILL; Ctrl-C only.
"""
import argparse, http.client, json, random, statistics, string, sys, time
from urllib.parse import urlparse

WORDS = ("the quick river carries small stones past old wooden bridges while distant bells ring over quiet fields and travelers count "
         "their steps along winding roads toward harbors where ships unload grain spices and timber for the long winter ahead").split()


API = "chat"      # "chat": /v1/chat/completions (loom-serve has no /v1/completions), "completions": /v1/completions


def post_stream(base, model, body, timeout=900):
    u = urlparse(base)
    body = dict(body)
    if API == "chat":
        body["messages"] = [{"role": "user", "content": body.pop("prompt")}]
        body.pop("ignore_eos", None)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    body = dict(body, model=model, stream=True, stream_options={"include_usage": True})
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions" if API == "chat" else "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    if r.status != 200:
        raise RuntimeError("HTTP %d: %s" % (r.status, r.read()[:300]))
    t_first = t_last = None
    n_chunks = 0
    usage = None
    buf = b""
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        j = json.loads(data)
        if j.get("usage"):
            usage = j["usage"]
        ch = j.get("choices") or []
        d = ch[0].get("delta", {}) if ch else {}
        if ch and (ch[0].get("text") or d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
            now = time.perf_counter()
            if t_first is None:
                t_first = now
            t_last = now
            n_chunks += 1
    conn.close()
    return t0, t_first, t_last, n_chunks, usage


CORPUS = None     # list of words of --corpus (real text: the MoE router then uses all experts, like in practice)


def make_prompt(n_words, rng, repetitive=False):
    salt = "".join(rng.choice(string.ascii_lowercase) for _ in range(12))
    if CORPUS and not repetitive:
        start = rng.randrange(len(CORPUS))
        body = " ".join(CORPUS[(start + i) % len(CORPUS)] for i in range(n_words))
    elif repetitive:
        body = " ".join(["one two three four five six seven eight nine ten"] * max(1, n_words // 10))
    else:
        body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return "[%s] %s\n" % (salt, body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", default="1000,4000,8000", help="approximate prompt tokens for the prefill runs")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--corpus", default=None, help="text file to cut prompts from (random start, cyclic); e.g. cat docs/*.md > /tmp/corpus.txt")
    ap.add_argument("--api", choices=("chat", "completions"), default="chat",
                    help="chat (default, works on plasm serve and loom-serve; prompts get the chat template, thinking models may stream reasoning first) or raw completions")
    a = ap.parse_args()
    global API, CORPUS
    API = a.api
    if a.corpus:
        CORPUS = open(a.corpus, errors="replace").read().split()
        print("corpus: %d words" % len(CORPUS))
    rng = random.Random()
    # calibrate words -> tokens once (usage of a probe request)
    probe = make_prompt(400, rng)
    _, _, _, _, u = post_stream(a.url, a.model, {"prompt": probe, "max_tokens": 1, "temperature": 0})
    tpw = (u["prompt_tokens"] / 400.0) if u else 1.3
    print("calibration: %.2f tokens / word" % tpw)
    for _ in range(a.warmup):
        post_stream(a.url, a.model, {"prompt": make_prompt(300, rng), "max_tokens": 8, "temperature": 0})
    print("\nprefill (unique prompts, max_tokens=1)")
    print("  want   prompt_tok   ttft_ms   prefill tok/s   (median of %d)" % a.repeats)
    for want in [int(x) for x in a.sizes.split(",")]:
        rows = []
        for _ in range(a.repeats):
            p = make_prompt(int(want / tpw), rng)
            t0, tf, tl, nc, us = post_stream(a.url, a.model, {"prompt": p, "max_tokens": 1, "temperature": 0})
            if tf is None or not us:
                print("  %5d  no streamed token / usage" % want)
                break
            rows.append((us["prompt_tokens"], (tf - t0) * 1e3))
        if rows:
            pt = statistics.median(r[0] for r in rows)
            ms = statistics.median(r[1] for r in rows)
            print("  %5d  %9d  %8.0f  %12.0f" % (want, pt, ms, pt / (ms / 1e3)))
    print("\ndecode (temperature 0, max_tokens=%d)" % a.decode_tokens)
    print("  prompt            gen_tok   decode tok/s   (median of %d)" % a.repeats)
    for label, rep in (("natural text", False), ("repetitive", True)):
        rows = []
        for _ in range(a.repeats):
            p = make_prompt(60, rng, repetitive=rep) + ("Continue the text:" if not rep else "Continue the counting:")
            t0, tf, tl, nc, us = post_stream(a.url, a.model, {"prompt": p, "max_tokens": a.decode_tokens, "temperature": 0, "ignore_eos": True})
            if tf is None or not us or tl == tf:
                print("  %-16s no streamed tokens" % label)
                break
            gen = us.get("completion_tokens", nc)
            rows.append((gen, (gen - 1) / (tl - tf)))
        if rows:
            print("  %-16s %7d  %12.1f" % (label, statistics.median(r[0] for r in rows), statistics.median(r[1] for r in rows)))
    print("\nNote: servers that batch several tokens per stream chunk are still timed correctly (generated tokens come from usage).")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
