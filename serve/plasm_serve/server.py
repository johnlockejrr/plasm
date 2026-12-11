"""OpenAI- and Anthropic-compatible HTTP server on top of a resident engine.

  python3 -m plasm_serve.server --engine .../qwen4_kfd --model-dir DIR --gguf FIRST_SHARD.gguf \
        --model-name qwen4-35b-a3b --port 8000

Endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/completions,
           POST /v1/messages, POST /v1/messages/count_tokens, GET /health
One request is processed at a time (the engine has one sequence); others wait in a queue.
"""
import argparse
import asyncio
import json
import threading
import time
import uuid

from aiohttp import web

from .profiles import resolve
from .textproc import ReasoningSplitter, StopFilter
from .tokenizer import StreamDecoder, Tokenizer, render_chat

SAMPLING_FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
                   "repetition_penalty", "seed")


class ApiError(Exception):
    def __init__(self, status, message, code="invalid_request_error", param=None):
        self.status, self.message, self.code, self.param = status, message, code, param


def _flat(content, what="content"):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                out.append(p.get("text", ""))
            elif isinstance(p, dict) and p.get("type") == "thinking":
                continue
            else:
                raise ApiError(400, "unsupported %s part %r (this server is text-only)" % (what, (p or {}).get("type") if isinstance(p, dict) else p))
        return "".join(out)
    raise ApiError(400, "invalid %s" % what)


class Service:
    def __init__(self, engine, tok, model_name, api_key=None, profiles=None):
        self.engine, self.tok, self.model_name, self.api_key, self.profiles = engine, tok, model_name, api_key, profiles
        self.created = int(time.time())
        extra = [tok.vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in tok.vocab]
        self.stop_ids = set(tok.eos_ids) | set(extra)
        self.window = engine.max_ctx - 8  # prompt + completion tokens

    # ---- request preparation -------------------------------------------------------------
    def prepare(self, kind, body):
        """Return dict(prompt_ids, params, max_new, stops, starts_in_think, n_prompt)."""
        text, thinking = self.build_text(kind, body)
        if body.get("n", 1) not in (1, None):
            raise ApiError(400, "n > 1 is not supported", param="n")
        ids = self.tok.encode(text)
        ov = {k: body.get(k) for k in SAMPLING_FIELDS}
        if kind == "anthropic":
            ov["top_k"] = body.get("top_k")
        try:
            params, _, mode = resolve(self.model_name, thinking, ov, self.profiles)
        except ValueError as e:
            raise ApiError(400, str(e))
        max_new = body.get("max_tokens") if body.get("max_tokens") is not None else body.get("max_completion_tokens")
        if max_new is None:
            max_new = 16 if kind == "completion" else max(1, self.window - len(ids))
        if not isinstance(max_new, int) or max_new < 1:
            raise ApiError(400, "max_tokens must be a positive integer", param="max_tokens")
        stops = body.get("stop_sequences") if kind == "anthropic" else body.get("stop")
        if isinstance(stops, str):
            stops = [stops]
        if stops is not None and (not isinstance(stops, list) or len(stops) > 16 or not all(isinstance(s, str) for s in stops)):
            raise ApiError(400, "stop must be a string or a list of up to 16 strings", param="stop")
        avail = self.window - len(ids)
        if avail < 1 or max_new > avail:
            if kind == "anthropic" and avail >= 1:
                max_new = avail  # Anthropic clients often send a huge max_tokens: use what fits
            else:
                raise ApiError(400, "This model's maximum context length is %d tokens. However, you requested %d tokens "
                               "(%d in the messages, %d in the completion). Please reduce the length of the messages or completion."
                               % (self.window, len(ids) + max_new, len(ids), max_new), code="context_length_exceeded")
        starts_in_think = kind != "completion" and text.rstrip().endswith("<think>")
        return dict(ids=ids, params=params, max_new=max_new, stops=stops or [], think=starts_in_think)

    def build_text(self, kind, body):
        """Rendered prompt text and the thinking flag (None = model default)."""
        if kind == "completion":
            prompt = body.get("prompt")
            if isinstance(prompt, list):
                if len(prompt) != 1 or not isinstance(prompt[0], str):
                    raise ApiError(400, "only a single string prompt is supported")
                prompt = prompt[0]
            if not isinstance(prompt, str):
                raise ApiError(400, "prompt must be a string", param="prompt")
            text, thinking = prompt, None
        else:
            msgs = self._messages(kind, body)
            thinking = self._thinking(kind, body)
            kw = {} if thinking is None else {"enable_thinking": thinking}
            if body.get("tools"):
                raise ApiError(400, "tools are not supported by this server yet", param="tools")
            try:
                text = render_chat(self.tok.chat_template, msgs, True, **kw)
            except Exception as e:  # template errors are request errors (bad role order etc.)
                raise ApiError(400, "chat template error: %s" % e)
        return text, thinking

    def _messages(self, kind, body):
        msgs = []
        if kind == "anthropic":
            sysm = body.get("system")
            if sysm:
                msgs.append({"role": "system", "content": _flat(sysm, "system")})
            raw = body.get("messages")
        else:
            raw = body.get("messages")
        if not isinstance(raw, list) or not raw:
            raise ApiError(400, "messages must be a non-empty list", param="messages")
        for m in raw:
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant", "developer"):
                raise ApiError(400, "invalid message role", param="messages")
            role = "system" if m["role"] == "developer" else m["role"]
            msgs.append({"role": role, "content": _flat(m.get("content"))})
        return msgs

    @staticmethod
    def _thinking(kind, body):
        if kind == "anthropic":
            t = body.get("thinking")
            if isinstance(t, dict):
                return t.get("type") in ("enabled", "adaptive")
            return None
        kw = body.get("chat_template_kwargs")
        if isinstance(kw, dict) and "enable_thinking" in kw:
            return bool(kw["enable_thinking"])
        if body.get("reasoning_effort") == "none":
            return False
        return None

    # ---- generation ----------------------------------------------------------------------
    async def run(self, req, cancelled):
        """Async generator of ("reasoning"|"content", text) items, then ("done", info)."""
        loop = asyncio.get_running_loop()
        q = asyncio.Queue()
        stop_flag = threading.Event()
        stats = {}

        def worker():
            try:
                gen = self.engine.generate(req["ids"], req["params"], req["max_new"], stop_ids=self.stop_ids, stats=stats)
                n = 0
                for t in gen:
                    n += 1
                    loop.call_soon_threadsafe(q.put_nowait, ("tok", t))
                    if stop_flag.is_set():
                        gen.close()
                        break
                loop.call_soon_threadsafe(q.put_nowait, ("end", n))
            except Exception as e:  # engine failure
                loop.call_soon_threadsafe(q.put_nowait, ("err", e))

        fut = loop.run_in_executor(None, worker)
        sd, sf, rs = StreamDecoder(self.tok), StopFilter(req["stops"]), ReasoningSplitter(req["think"])
        n_out, stopped_by_text, finish = 0, False, None
        try:
            while True:
                kind, val = await q.get()
                if kind == "err":
                    raise ApiError(500, "engine error: %s" % val, code="engine_error")
                if kind == "end":
                    n_out = val
                    break
                txt = sd.push(val)
                if not txt or stopped_by_text:
                    continue
                txt, hit = sf.push(txt)
                for part in self._split(rs, txt):
                    yield part
                if hit:
                    stopped_by_text = True
                    stop_flag.set()
            if not stopped_by_text:
                tail, _ = sf.push(sd.flush())
                for part in self._split(rs, tail + sf.flush()):
                    yield part
            r, c = rs.flush()
            if r:
                yield ("reasoning", r)
            if c:
                yield ("content", c)
            reason = stats.get("reason")
            finish = "stop" if (stopped_by_text or reason == "stop") else "length"
            yield ("done", dict(finish=finish, prompt_tokens=len(req["ids"]), completion_tokens=n_out))
        finally:
            stop_flag.set()
            await asyncio.shield(fut)

    @staticmethod
    def _split(rs, txt):
        if not txt:
            return []
        r, c = rs.push(txt)
        out = []
        if r:
            out.append(("reasoning", r))
        if c:
            out.append(("content", c))
        return out


# ---- HTTP layer ----------------------------------------------------------------------------
def _openai_error(e):
    return web.json_response({"error": {"message": e.message, "type": "invalid_request_error" if e.status < 500 else "server_error",
                                        "param": e.param, "code": e.code}}, status=e.status)


def _anthropic_error(e):
    typ = "invalid_request_error" if e.status < 500 else "api_error"
    return web.json_response({"type": "error", "error": {"type": typ, "message": e.message}}, status=e.status)


async def _body(request):
    try:
        b = await request.json()
    except Exception:
        raise ApiError(400, "request body is not valid JSON")
    if not isinstance(b, dict):
        raise ApiError(400, "request body must be a JSON object")
    return b


def make_app(svc: Service):
    @web.middleware
    async def auth(request, handler):
        if svc.api_key and request.path != "/health":
            tok = request.headers.get("x-api-key") or request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if tok != svc.api_key:
                if request.path.startswith("/v1/messages"):
                    return _anthropic_error(ApiError(401, "invalid x-api-key"))
                return _openai_error(ApiError(401, "Incorrect API key provided", code="invalid_api_key"))
        return await handler(request)

    app = web.Application(middlewares=[auth], client_max_size=64 * 1024 * 1024)

    async def health(_):
        return web.json_response({"status": "ok"})

    async def models(_):
        return web.json_response({"object": "list", "data": [{
            "id": svc.model_name, "object": "model", "created": svc.created, "owned_by": "plasm",
            "max_model_len": svc.window, "context_length": svc.window}]})

    async def sse_open(request):
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(request)
        return resp

    async def chat(request):
        kind = "chat"
        try:
            body = await _body(request)
            req = svc.prepare("chat", body)
        except ApiError as e:
            return _openai_error(e)
        return await _openai_respond(request, body, req, chat_mode=True)

    async def completions(request):
        try:
            body = await _body(request)
            req = svc.prepare("completion", body)
        except ApiError as e:
            return _openai_error(e)
        return await _openai_respond(request, body, req, chat_mode=False)

    async def _openai_respond(request, body, req, chat_mode):
        rid = ("chatcmpl-" if chat_mode else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        obj = "chat.completion" if chat_mode else "text_completion"

        def chunk(delta=None, text=None, finish=None, usage=None):
            c = {"id": rid, "object": obj + (".chunk" if chat_mode else ""), "created": created, "model": svc.model_name}
            if chat_mode:
                c["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}]
            else:
                c["choices"] = [{"index": 0, "text": text or "", "finish_reason": finish}]
            if usage:
                c["usage"] = usage
            return c

        if body.get("stream"):
            resp = await sse_open(request)
            send = lambda o: resp.write(b"data: " + json.dumps(o, ensure_ascii=False).encode() + b"\n\n")
            try:
                if chat_mode:
                    await send(chunk({"role": "assistant", "content": ""}))
                info = None
                async for kind, val in svc.run(req, None):
                    if kind == "done":
                        info = val
                    elif chat_mode:
                        await send(chunk({"reasoning_content" if kind == "reasoning" else "content": val}))
                    elif kind == "content":
                        await send(chunk(text=val))
                usage = {"prompt_tokens": info["prompt_tokens"], "completion_tokens": info["completion_tokens"],
                         "total_tokens": info["prompt_tokens"] + info["completion_tokens"]}
                await send(chunk(finish=info["finish"]))
                if (body.get("stream_options") or {}).get("include_usage"):
                    u = chunk(usage=usage)
                    u["choices"] = []
                    await send(u)
                await resp.write(b"data: [DONE]\n\n")
            except (ConnectionResetError, asyncio.CancelledError):
                raise
            except ApiError as e:
                await resp.write(b"data: " + json.dumps({"error": {"message": e.message, "type": "server_error", "code": e.code}}).encode() + b"\n\n")
            return resp
        reasoning, content, info = "", "", None
        try:
            async for kind, val in svc.run(req, None):
                if kind == "done":
                    info = val
                elif kind == "reasoning":
                    reasoning += val
                else:
                    content += val
        except ApiError as e:
            return _openai_error(e)
        usage = {"prompt_tokens": info["prompt_tokens"], "completion_tokens": info["completion_tokens"],
                 "total_tokens": info["prompt_tokens"] + info["completion_tokens"]}
        if chat_mode:
            msg = {"role": "assistant", "content": content}
            if reasoning:
                msg["reasoning_content"] = reasoning
            choice = {"index": 0, "message": msg, "finish_reason": info["finish"]}
        else:
            choice = {"index": 0, "text": content, "finish_reason": info["finish"]}
        return web.json_response({"id": rid, "object": obj, "created": created, "model": svc.model_name,
                                  "choices": [choice], "usage": usage})

    async def messages(request):
        try:
            body = await _body(request)
            if "max_tokens" not in body:
                raise ApiError(400, "max_tokens: Field required")
            req = svc.prepare("anthropic", body)
        except ApiError as e:
            return _anthropic_error(e)
        mid = "msg_" + uuid.uuid4().hex[:24]
        base = {"id": mid, "type": "message", "role": "assistant", "model": svc.model_name, "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(req["ids"]), "output_tokens": 0}}

        def stop_reason(info):
            return "end_turn" if info["finish"] == "stop" else "max_tokens"

        if body.get("stream"):
            resp = await sse_open(request)

            async def ev(name, data):
                await resp.write(("event: %s\ndata: %s\n\n" % (name, json.dumps(data, ensure_ascii=False))).encode())

            await ev("message_start", {"type": "message_start", "message": base})
            cur, idx = None, -1
            try:
                info = None
                async for kind, val in svc.run(req, None):
                    if kind == "done":
                        info = val
                        break
                    if kind != cur:
                        if cur is not None:
                            await ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                        idx += 1
                        cur = kind
                        blk = {"type": "thinking", "thinking": "", "signature": ""} if kind == "reasoning" else {"type": "text", "text": ""}
                        await ev("content_block_start", {"type": "content_block_start", "index": idx, "content_block": blk})
                    delta = {"type": "thinking_delta", "thinking": val} if kind == "reasoning" else {"type": "text_delta", "text": val}
                    await ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": delta})
                if cur is not None:
                    await ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                await ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason(info), "stop_sequence": None},
                                           "usage": {"output_tokens": info["completion_tokens"]}})
                await ev("message_stop", {"type": "message_stop"})
            except ApiError as e:
                await ev("error", {"type": "error", "error": {"type": "api_error", "message": e.message}})
            return resp
        think, text, info = "", "", None
        try:
            async for kind, val in svc.run(req, None):
                if kind == "done":
                    info = val
                elif kind == "reasoning":
                    think += val
                else:
                    text += val
        except ApiError as e:
            return _anthropic_error(e)
        content = []
        if think:
            content.append({"type": "thinking", "thinking": think, "signature": ""})
        content.append({"type": "text", "text": text})
        base.update(content=content, stop_reason=stop_reason(info),
                    usage={"input_tokens": info["prompt_tokens"], "output_tokens": info["completion_tokens"]})
        return web.json_response(base)

    async def count_tokens(request):
        try:
            body = await _body(request)
            text, _ = svc.build_text("anthropic", body)
        except ApiError as e:
            return _anthropic_error(e)
        return web.json_response({"input_tokens": len(svc.tok.encode(text))})

    app.add_routes([web.get("/health", health), web.get("/v1/models", models),
                    web.post("/v1/chat/completions", chat), web.post("/v1/completions", completions),
                    web.post("/v1/messages", messages), web.post("/v1/messages/count_tokens", count_tokens)])
    return app


def main(argv=None):
    from .engine import Engine
    ap = argparse.ArgumentParser(prog="plasm_serve.server")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--model-name", default="qwen4-35b-a3b")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--api-key", help="require this key (Authorization: Bearer or x-api-key)")
    ap.add_argument("--engine-log", default="/tmp/plasm-engine.log")
    a = ap.parse_args(argv)
    tok = Tokenizer.from_gguf(a.gguf)
    eng = Engine([a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else []), log=open(a.engine_log, "wb"))
    svc = Service(eng, tok, a.model_name, a.api_key)
    print("model %s ready, context %d tokens, listening on http://%s:%d" % (a.model_name, svc.window, a.host, a.port), flush=True)
    try:
        web.run_app(make_app(svc), host=a.host, port=a.port, print=None)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
