import asyncio, json, logging, os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import test_tokenizer
from aiohttp.test_utils import TestClient, TestServer
from plasm_serve.server import Service, make_app
from plasm_serve.tokenizer import Tokenizer


class Stub:
    max_ctx, vocab, max_k = 4000, 1000, 64
    def __init__(self, tok): self.tok, self.reply, self.delay = tok, "hello there", 0
    def generate(self, ids, params, max_new, stop_ids=(), stats=None, **kw):
        for t in self.tok.encode(self.reply, parse_special=False)[:max_new]:
            if self.delay: time.sleep(self.delay)
            yield t
        if stats is not None: stats.update(reason="stop", n_decoded=11, mtp_steps=5)


class Capture(logging.Handler):
    def __init__(self): super().__init__(); self.lines = []
    def emit(self, r): self.lines.append(r.getMessage())


async def main():
    EXP = None
    d = tempfile.mkdtemp(); g = os.path.join(d, "t.gguf"); test_tokenizer.make_gguf(g)
    tok = Tokenizer.from_gguf(g); eng = Stub(tok)
    EXP = len(tok.encode("hello there", parse_special=False))
    cap = Capture(); lg = logging.getLogger("plasm.access"); lg.addHandler(cap); lg.setLevel(logging.INFO)
    svc = Service(eng, tok, "qwen4-35b-a3b", max_queue=1)
    msgs = [{"role": "user", "content": "hi"}]
    async with TestClient(TestServer(make_app(svc))) as c:
        r = await c.post("/v1/chat/completions", json={"messages": msgs}, headers={"x-request-id": "abc123"})
        assert r.headers["x-request-id"] == "abc123" and (await r.json())["usage"]["completion_tokens"] == EXP
        r2 = await c.get("/v1/models"); assert len(r2.headers["x-request-id"]) >= 8
        m = await (await c.get("/metrics")).text()
        for needle in ('plasm_requests_total{endpoint="/v1/chat/completions",status="200"} 1', "plasm_completion_tokens_total %d" % EXP,
                       'plasm_generations_total{finish="stop"} 1', "plasm_tokens_per_engine_step_count 1", "plasm_queue_depth 0",
                       "plasm_ttft_seconds_count 1", "plasm_context_window_tokens 3992"):
            assert needle in m, (needle, m)
        gen = [json.loads(x) for x in cap.lines if '"generation"' in x]
        assert gen and gen[0]["id"] == "abc123" and gen[0]["completion_tokens"] == EXP and gen[0]["tokens_per_step"] == 2.2, gen
        p = await (await c.get("/props")).json()
        assert p["model"] == "qwen4-35b-a3b" and p["context_window"] == 3992 and p["engine"]["max_candidates"] == 64 and p["sampling_profiles"], p
        t = await (await c.post("/tokenize", json={"prompt": "hello"})).json()
        assert t["count"] == len(t["tokens"]) and (await (await c.post("/detokenize", json={"tokens": t["tokens"]})).json())["prompt"] == "hello"
        t2 = await (await c.post("/tokenize", json={"messages": msgs})).json(); assert t2["count"] > 2
        assert (await c.post("/detokenize", json={"tokens": "x"})).status == 400

        # queue limit: one running + one waiting is allowed (max_queue=1), the third gets 429
        eng.delay = 0.05; eng.reply = "x" * 40
        t1 = asyncio.ensure_future(c.post("/v1/chat/completions", json={"messages": msgs}))
        await asyncio.sleep(0.2)
        t2_ = asyncio.ensure_future(c.post("/v1/chat/completions", json={"messages": msgs}))
        await asyncio.sleep(0.2)
        r3 = await c.post("/v1/chat/completions", json={"messages": msgs})
        j = await r3.json(); assert r3.status == 429 and j["error"]["code"] == "rate_limit_exceeded" and r3.headers["Retry-After"] == "1", j
        r4 = await c.post("/v1/messages", json={"max_tokens": 5, "messages": msgs}); assert r4.status == 429 and (await r4.json())["error"]["type"] == "rate_limit_error"
        a, b = await t1, await t2_
        assert a.status == 200 and b.status == 200
        assert (await b.json())["usage"]["completion_tokens"] == 40
        m = await (await c.get("/metrics")).text()
        assert 'finish="rejected"} 2' in m and "plasm_queue_wait_seconds_count 3" in m, m
    print("ops tests OK")

asyncio.run(main())


def test_snap_positions():
    from types import SimpleNamespace
    from plasm_serve.server import Service
    me = SimpleNamespace(prefix_cache=True, im_start=7)
    # system message, user message, assistant history, user turn, generation prompt
    ids = [7, 1, 2, 3, 7, 1, 2, 7, 1, 2, 3, 7, 1, 2, 7, 5]
    assert Service.snap_positions(me, ids) == [4, 14, 15]
    assert Service.snap_positions(me, [7, 1, 2]) == [2]                 # single message: only the end
    assert Service.snap_positions(SimpleNamespace(prefix_cache=False, im_start=7), ids) == ()
    assert Service.snap_positions(SimpleNamespace(prefix_cache=True, im_start=None), ids) == ()
    print("snap positions OK")


if __name__ == "__main__":
    test_snap_positions()
