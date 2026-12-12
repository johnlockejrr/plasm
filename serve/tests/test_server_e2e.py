import asyncio, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import test_tokenizer
from aiohttp.test_utils import TestClient, TestServer
from plasm_serve.engine import Engine
from plasm_serve.server import Service, make_app
from plasm_serve.tokenizer import Tokenizer


async def main():
    d = tempfile.mkdtemp(); g = os.path.join(d, "t.gguf"); test_tokenizer.make_gguf(g)
    tok = Tokenizer.from_gguf(g)
    eng = Engine([sys.executable, "-I", os.path.join(HERE, "fake_engine.py")])
    svc = Service(eng, tok, "qwen4-35b-a3b")
    msgs = [{"role": "user", "content": "hello"}]
    async with TestClient(TestServer(make_app(svc))) as c:
        for kw in ({"temperature": 0.7, "seed": 1}, {"temperature": 0}):       # sampled (speculative) and greedy engine paths
            r = await (await c.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 30, **kw})).json()
            assert r["usage"]["completion_tokens"] == 30, r
        # seeded sampling is reproducible through the whole stack
        a = await (await c.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 20, "temperature": 0.9, "seed": 5})).json()
        b = await (await c.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 20, "temperature": 0.9, "seed": 5})).json()
        assert a["choices"][0]["message"] == b["choices"][0]["message"]
        # abandon a stream, then the engine must still serve the next request
        for kw in ({"temperature": 0.7}, {"temperature": 0}):
            resp = await c.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 3000, "stream": True, **kw})
            await resp.content.readany(); resp.close()
            await asyncio.sleep(0.3)
            r = await (await c.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 10, **kw})).json()
            assert r["usage"]["completion_tokens"] == 10, r
    eng.close()
    print("server e2e OK")

asyncio.run(main())
