import asyncio, json, os, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import test_tokenizer
from aiohttp.test_utils import TestClient, TestServer
from plasm_serve.server import Service, make_app
from plasm_serve.tokenizer import Tokenizer

TEMPLATE = ("{%- if tools %}TOOLS:{% for t in tools %}{{ t.function.name }}({{ t.function.parameters | tojson }});{% endfor %}\n{% endif %}"
            "{% for m in messages %}[{{ m.role }}]{% if m.tool_calls %}CALLS:{% for c in m.tool_calls %}{{ c.function.name }}({{ c.function.arguments.city }}){% endfor %}{% endif %}"
            "{{ m.content }}\n{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}")
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "w",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
ATOOLS = [{"name": "get_weather", "description": "w", "input_schema": TOOLS[0]["function"]["parameters"]}]


class Stub:
    max_ctx = 4000
    def __init__(self, tok): self.tok, self.reply, self.prompts = tok, "", []
    def generate(self, ids, params, max_new, stop_ids=(), stats=None, **kw):
        self.prompts.append(self.tok.decode(ids))
        yield from self.tok.encode(self.reply, parse_special=False)[:max_new]
        if stats is not None: stats["reason"] = "stop"


def sse(text): return [json.loads(l[6:]) for l in text.splitlines() if l.startswith("data: ") and l != "data: [DONE]"]


async def main():
    d = tempfile.mkdtemp(); g = os.path.join(d, "t.gguf"); test_tokenizer.make_gguf(g)
    tok = Tokenizer.from_gguf(g); tok.chat_template = TEMPLATE
    eng = Stub(tok); svc = Service(eng, tok, "qwen4-35b-a3b")
    JSON_CALL = 'Checking.\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}\n</tool_call>'
    XML_CALL = '<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>'
    async with TestClient(TestServer(make_app(svc))) as c:
        msgs = [{"role": "user", "content": "weather in Paris?"}]
        eng.reply = JSON_CALL
        r = await (await c.post("/v1/chat/completions", json={"messages": msgs, "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": False}})).json()
        ch = r["choices"][0]; m = ch["message"]
        assert ch["finish_reason"] == "tool_calls" and m["content"] == "Checking.", r
        fn = m["tool_calls"][0]["function"]
        assert fn["name"] == "get_weather" and json.loads(fn["arguments"]) == {"city": "Paris", "days": 2} and m["tool_calls"][0]["id"].startswith("call_"), m
        assert "TOOLS:get_weather(" in eng.prompts[-1]                       # tools reach the template
        # XML style + integer coercion from the schema
        eng.reply = XML_CALL
        r = await (await c.post("/v1/chat/completions", json={"messages": msgs, "tools": TOOLS})).json()
        m = r["choices"][0]["message"]; assert m["content"] is None and json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"city": "Rome", "days": 3}, m
        # tool_choice none: no tools in prompt, text stays text
        eng.reply = "no tools"
        r = await (await c.post("/v1/chat/completions", json={"messages": msgs, "tools": TOOLS, "tool_choice": "none"})).json()
        assert "TOOLS:" not in eng.prompts[-1] and r["choices"][0]["finish_reason"] == "stop"
        # streaming
        eng.reply = JSON_CALL
        resp = await c.post("/v1/chat/completions", json={"messages": msgs, "tools": TOOLS, "stream": True, "chat_template_kwargs": {"enable_thinking": False}})
        chunks = sse(await resp.text())
        text = "".join(x["choices"][0]["delta"].get("content", "") for x in chunks if x["choices"])
        tcs = [x["choices"][0]["delta"]["tool_calls"] for x in chunks if x["choices"] and "tool_calls" in x["choices"][0]["delta"]]
        assert text == "Checking." and len(tcs) == 1 and tcs[0][0]["index"] == 0 and tcs[0][0]["function"]["name"] == "get_weather", (text, tcs)
        assert [x["choices"][0]["finish_reason"] for x in chunks if x["choices"]][-1] == "tool_calls"
        # a tool result and the assistant call go back through the template
        hist = msgs + [{"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
                       {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}]
        eng.reply = "It is sunny."
        r = await (await c.post("/v1/chat/completions", json={"messages": hist, "tools": TOOLS})).json()
        p = eng.prompts[-1]; assert "CALLS:get_weather(Paris)" in p and "[tool]sunny" in p, p
        assert r["choices"][0]["message"]["content"] == "It is sunny." and r["choices"][0]["finish_reason"] == "stop"
        # Anthropic
        eng.reply = JSON_CALL
        r = await (await c.post("/v1/messages", json={"max_tokens": 200, "messages": msgs, "tools": ATOOLS, "thinking": {"type": "disabled"}})).json()
        assert r["stop_reason"] == "tool_use" and [b["type"] for b in r["content"]] == ["text", "tool_use"], r
        tu = r["content"][1]; assert tu["name"] == "get_weather" and tu["input"] == {"city": "Paris", "days": 2} and tu["id"].startswith("toolu_")
        resp = await c.post("/v1/messages", json={"max_tokens": 200, "messages": msgs, "tools": ATOOLS, "stream": True, "thinking": {"type": "disabled"}})
        raw = await resp.text()
        evs = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ")]
        starts = [e["content_block"]["type"] for e in evs if e["type"] == "content_block_start"]
        assert starts == ["text", "tool_use"], starts
        pj = "".join(e["delta"]["partial_json"] for e in evs if e["type"] == "content_block_delta" and e["delta"]["type"] == "input_json_delta")
        assert json.loads(pj) == {"city": "Paris", "days": 2} and evs[-2]["delta"]["stop_reason"] == "tool_use", (pj, evs[-2])
        # Anthropic tool_use / tool_result round trip
        hist = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Oslo"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "snow"}]}]}]
        eng.reply = "Snowy."
        r = await (await c.post("/v1/messages", json={"max_tokens": 50, "messages": hist, "tools": ATOOLS})).json()
        p = eng.prompts[-1]; assert "CALLS:get_weather(Oslo)" in p and "[tool]snow" in p, p
        assert r["stop_reason"] == "end_turn"
        # bad tools
        r = await c.post("/v1/chat/completions", json={"messages": msgs, "tools": [{"type": "function"}]}); assert r.status == 400
    print("tool tests OK")

asyncio.run(main())
