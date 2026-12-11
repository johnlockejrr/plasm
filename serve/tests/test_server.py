import asyncio, json, os, sys, tempfile, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import test_tokenizer
from aiohttp.test_utils import TestClient, TestServer
from plasm_serve.server import Service, make_app
from plasm_serve.tokenizer import Tokenizer

THINK_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                  "{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}")


class StubEngine:
    max_ctx = 200
    def __init__(self, tok):
        self.tok, self.reply, self.calls, self.closed, self.delay = tok, "", [], threading.Event(), 0
    def generate(self, ids, params, max_new, stop_ids=(), stats=None, **kw):
        self.calls.append((list(ids), params, max_new))
        toks = self.tok.encode(self.reply, parse_special=False)
        try:
            for i, t in enumerate(toks):
                if i >= max_new:
                    if stats is not None: stats["reason"] = "cancel"
                    return
                if self.delay: time.sleep(self.delay)
                yield t
            if stats is not None: stats["reason"] = "stop"
        finally:
            if len(toks) > max_new or self.delay: self.closed.set()


def sse(text):
    return [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]


async def main():
    d = tempfile.mkdtemp(); g = os.path.join(d, "t.gguf"); test_tokenizer.make_gguf(g)
    tok = Tokenizer.from_gguf(g); tok.chat_template = THINK_TEMPLATE
    eng = StubEngine(tok); svc = Service(eng, tok, "qwen4-35b-a3b")
    async with TestClient(TestServer(make_app(svc))) as c:
        r = await (await c.get("/v1/models")).json()
        assert r["data"][0]["id"] == "qwen4-35b-a3b" and r["data"][0]["max_model_len"] == 192, r

        # chat, non-stream, thinking default: reasoning split, usage, finish
        eng.reply = "let me think</think>\n\nThe answer is 391"
        r = await (await c.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})).json()
        m = r["choices"][0]["message"]
        assert m["reasoning_content"] == "let me think" and m["content"] == "The answer is 391", m
        assert r["choices"][0]["finish_reason"] == "stop" and r["usage"]["completion_tokens"] > 0, r
        ids, params, mx = eng.calls[-1]
        assert params.temperature == 1.0 and params.top_p == 0.95 and params.top_k == 20, params   # thinking profile
        assert mx == 192 - len(ids)

        # non-thinking via chat_template_kwargs -> profile + empty think block, content only
        eng.reply = "plain answer"
        r = await (await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}],
                                                              "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.3})).json()
        assert r["choices"][0]["message"] == {"role": "assistant", "content": "plain answer"}, r
        params = eng.calls[-1][1]
        assert params.temperature == 0.3 and params.top_p == 0.8 and params.presence_penalty == 1.5, params   # override + non-thinking profile

        # length finish
        eng.reply = "x" * 50
        r = await (await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 5,
                                                              "chat_template_kwargs": {"enable_thinking": False}})).json()
        assert r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 5, r

        # streaming
        eng.reply = "abc</think>\n\nhello world"
        resp = await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True,
                                                          "stream_options": {"include_usage": True}})
        raw = await resp.text(); ch = sse(raw)
        assert raw.rstrip().endswith("data: [DONE]")
        assert ch[0]["choices"][0]["delta"]["role"] == "assistant"
        rc = "".join(x["choices"][0]["delta"].get("reasoning_content", "") for x in ch if x["choices"])
        ct = "".join(x["choices"][0]["delta"].get("content", "") for x in ch if x["choices"])
        assert rc == "abc" and ct == "hello world", (rc, ct)
        fin = [x for x in ch if x["choices"] and x["choices"][0]["finish_reason"]]
        assert fin[0]["choices"][0]["finish_reason"] == "stop" and ch[-1]["usage"]["completion_tokens"] > 0

        # stop strings (cut, not emitted), also across chunk boundaries
        eng.reply = "one two STOP three"
        r = await (await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stop": ["STOP"],
                                                              "chat_template_kwargs": {"enable_thinking": False}})).json()
        assert r["choices"][0]["message"]["content"] == "one two " and r["choices"][0]["finish_reason"] == "stop", r

        # completions
        eng.reply = " world"
        r = await (await c.post("/v1/completions", json={"prompt": "hello", "max_tokens": 10})).json()
        assert r["choices"][0]["text"] == " world" and r["object"] == "text_completion"

        # context length errors
        r = await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x" * 300}]})
        j = await r.json(); assert r.status == 400 and j["error"]["code"] == "context_length_exceeded", j
        r = await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x" * 100}], "max_tokens": 500})
        assert r.status == 400 and (await r.json())["error"]["code"] == "context_length_exceeded"
        r = await c.post("/v1/chat/completions", json={"messages": []}); assert r.status == 400
        r = await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "tools": [{}]}); assert r.status == 400
        r = await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}], "top_p": 5}); assert r.status == 400

        # anthropic non-stream
        eng.reply = "think</think>\n\nanswer"
        r = await (await c.post("/v1/messages", json={"model": "m", "max_tokens": 1000, "system": "be brief",
                                                      "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                                                      "thinking": {"type": "enabled", "budget_tokens": 100}})).json()
        assert r["type"] == "message" and r["stop_reason"] == "end_turn", r
        assert [b["type"] for b in r["content"]] == ["thinking", "text"] and r["content"][1]["text"] == "answer", r
        assert "be brief" in tok.decode(eng.calls[-1][0]) and eng.calls[-1][2] <= 192   # huge max_tokens is clamped for Anthropic
        # anthropic stream event order
        resp = await c.post("/v1/messages", json={"max_tokens": 50, "messages": [{"role": "user", "content": "hi"}], "stream": True,
                                                  "thinking": {"type": "disabled"}})
        evs = [l[7:] for l in (await resp.text()).splitlines() if l.startswith("event: ")]
        assert evs[0] == "message_start" and evs[-2:] == ["message_delta", "message_stop"] and "content_block_delta" in evs, evs
        assert evs.count("content_block_start") == evs.count("content_block_stop") == 1, evs
        r = await c.post("/v1/messages", json={"messages": [{"role": "user", "content": "hi"}]})   # missing max_tokens
        j = await r.json(); assert r.status == 400 and j["type"] == "error", j
        r = await (await c.post("/v1/messages/count_tokens", json={"messages": [{"role": "user", "content": "hi"}]})).json()
        assert r["input_tokens"] == len(tok.encode(THINK_TEMPLATE and __import__("plasm_serve.tokenizer", fromlist=["x"]).render_chat(THINK_TEMPLATE, [{"role": "user", "content": "hi"}], True))), r

        # client disconnect cancels generation
        eng.reply = "y" * 150; eng.delay = 0.02; eng.closed.clear()
        resp = await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True,
                                                          "chat_template_kwargs": {"enable_thinking": False}})
        await resp.content.readany(); resp.close()
        for _ in range(100):
            if eng.closed.is_set(): break
            await asyncio.sleep(0.05)
        assert eng.closed.is_set(), "engine generation was not cancelled after disconnect"
        eng.delay = 0

    svc2 = Service(eng, tok, "qwen4-35b-a3b", api_key="sekret")
    async with TestClient(TestServer(make_app(svc2))) as c:
        assert (await c.get("/v1/models")).status == 401
        assert (await c.get("/v1/models", headers={"Authorization": "Bearer sekret"})).status == 200
        assert (await c.post("/v1/messages", json={}, headers={"x-api-key": "sekret"})).status == 400
        assert (await c.get("/health")).status == 200
    print("server tests OK")

asyncio.run(main())
