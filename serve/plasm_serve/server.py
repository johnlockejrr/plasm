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
import logging
import threading
import time
import uuid

from aiohttp import web

from .metrics import TOK_BUCKETS, Metrics
from .profiles import load_profiles, resolve
from . import toolcalls
from .textproc import ReasoningSplitter, StopFilter
from .tokenizer import StreamDecoder, Tokenizer, render_chat

log = logging.getLogger("plasm.access")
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
    def __init__(self, engine, tok, model_name, api_key=None, profiles=None, max_queue=16, prefix_cache=True):
        self.engine, self.tok, self.model_name, self.api_key, self.profiles = engine, tok, model_name, api_key, profiles
        self.max_queue = max_queue
        self.sem = asyncio.Semaphore(1)       # the engine runs one sequence at a time
        self.waiting = 0
        self.running = 0
        self.started = time.time()
        self.m = Metrics()
        m = self.m
        for n, t in (("plasm_requests_total", "HTTP requests by endpoint and status"),
                     ("plasm_generations_total", "finished generations by finish reason"),
                     ("plasm_prompt_tokens_total", "prompt tokens processed"),
                     ("plasm_prompt_cached_tokens_total", "prompt tokens served from the prefix cache"),
                     ("plasm_completion_tokens_total", "completion tokens generated"),
                     ("plasm_engine_steps_total", "speculative engine steps (one verify pass each)"),
                     ("plasm_queue_wait_seconds", "time a request waited for the engine"),
                     ("plasm_ttft_seconds", "time from engine start to first token (prefill + first sample)"),
                     ("plasm_request_seconds", "total generation time"),
                     ("plasm_decode_tokens_per_second", "decode speed per request"),
                     ("plasm_tokens_per_engine_step", "average tokens accepted per speculative step"),
                     ("plasm_queue_depth", "requests waiting for the engine"),
                     ("plasm_running_requests", "requests currently generating"),
                     ("plasm_uptime_seconds", "seconds since start"),
                     ("plasm_context_window_tokens", "prompt + completion token limit")):
            m.describe(n, t)
        m.gauge("plasm_queue_depth", lambda: self.waiting)
        m.gauge("plasm_running_requests", lambda: self.running)
        m.gauge("plasm_uptime_seconds", lambda: int(time.time() - self.started))
        m.gauge("plasm_context_window_tokens", lambda: self.window)
        self.created = int(time.time())
        extra = [tok.vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in tok.vocab]
        self.stop_ids = set(tok.eos_ids) | set(extra)
        self.prefix_cache = prefix_cache
        self.im_start = tok.vocab.get("<|im_start|>")
        self.window = engine.max_ctx - 8  # prompt + completion tokens

    def snap_positions(self, ids):
        """Where the engine should keep prefix-cache snapshots for this prompt: the end of the system message,
        the start of the last message (the next turn of a conversation shares everything before it) and the end of
        the prompt (exact repeats)."""
        if not self.prefix_cache or self.im_start is None or len(ids) < 2:
            return ()
        starts = [i for i, t in enumerate(ids) if t == self.im_start]
        pos = {len(ids) - 1}
        if len(starts) >= 2:
            pos.add(starts[1])   # end of the first (system) message
            pos.add(starts[-1])  # the generation prompt of this turn / the last message
        return sorted(p for p in pos if 0 < p < len(ids))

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
        tools = [] if kind == "completion" else self._tools(kind, body)
        return dict(ids=ids, params=params, max_new=max_new, stops=stops or [], think=starts_in_think, tools=tools)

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
            tools = self._tools(kind, body)
            msgs = self._messages(kind, body)
            thinking = self._thinking(kind, body)
            kw = {} if thinking is None else {"enable_thinking": thinking}
            try:
                text = render_chat(self.tok.chat_template, msgs, True, tools=tools or None, **kw)
            except Exception as e:  # template errors are request errors (bad role order etc.)
                raise ApiError(400, "chat template error: %s" % e)
        return text, thinking

    def _tools(self, kind, body):
        tc = body.get("tool_choice")
        if (tc == "none") or (isinstance(tc, dict) and tc.get("type") == "none"):
            return []
        try:
            return toolcalls.anthropic_tools(body.get("tools")) if kind == "anthropic" else toolcalls.openai_tools(body.get("tools"))
        except ValueError as e:
            raise ApiError(400, str(e), param="tools")

    def _messages(self, kind, body):
        raw = body.get("messages")
        if not isinstance(raw, list) or not raw or not all(isinstance(m, dict) for m in raw):
            raise ApiError(400, "messages must be a non-empty list", param="messages")
        try:
            if kind == "anthropic":
                msgs = toolcalls.normalize_anthropic_messages(raw, _flat)
                sysm = body.get("system")
                if sysm:
                    msgs.insert(0, {"role": "system", "content": _flat(sysm, "system")})
                return msgs
            return toolcalls.normalize_openai_messages(raw, _flat)
        except ValueError as e:
            raise ApiError(400, str(e), param="messages")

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

    def check_capacity(self):
        if self.sem.locked() and self.waiting >= self.max_queue:
            self.m.inc("plasm_generations_total", finish="rejected")
            raise ApiError(429, "server is busy: %d requests already waiting" % self.waiting, code="rate_limit_exceeded")

    def _record(self, req, info):
        m = self.m
        m.inc("plasm_generations_total", finish=info["finish"])
        m.inc("plasm_prompt_tokens_total", info["prompt_tokens"])
        m.inc("plasm_prompt_cached_tokens_total", info.get("cached_tokens", 0))
        m.inc("plasm_completion_tokens_total", info["completion_tokens"])
        m.observe("plasm_queue_wait_seconds", info["queue_ms"] / 1000)
        if info["ttft_ms"] is not None:
            m.observe("plasm_ttft_seconds", info["ttft_ms"] / 1000)
        m.observe("plasm_request_seconds", info["total_ms"] / 1000)
        if info.get("tok_s"):
            m.observe("plasm_decode_tokens_per_second", info["tok_s"], TOK_BUCKETS)
        if info.get("tokens_per_step"):
            m.inc("plasm_engine_steps_total", info["engine_steps"])
            m.observe("plasm_tokens_per_engine_step", info["tokens_per_step"], (1, 1.5, 2, 2.5, 3, 3.5, 4))
        log.info(json.dumps({"event": "generation", "id": req.get("rid"), "endpoint": req.get("endpoint"), "model": self.model_name, **info}))

    # ---- generation ----------------------------------------------------------------------
    async def run(self, req, cancelled):
        """Async generator of ("reasoning"|"content", text) items, then ("done", info)."""
        loop = asyncio.get_running_loop()
        q = asyncio.Queue()
        stop_flag = threading.Event()
        stats = {}
        t_arrive = time.monotonic()
        self.waiting += 1
        try:
            await self.sem.acquire()
        finally:
            self.waiting -= 1
        self.running += 1
        t_start = time.monotonic()
        t_first, t_end, n_seen = None, None, 0
        completed = False

        def worker():
            try:
                gen = self.engine.generate(req["ids"], req["params"], req["max_new"], stop_ids=self.stop_ids, stats=stats,
                                           snap_positions=self.snap_positions(req["ids"]))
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
        ts = toolcalls.ToolStreamSplitter(req["tools"])
        n_out, stopped_by_text, finish, calls = 0, False, None, []
        try:
            while True:
                kind, val = await q.get()
                if kind == "tok":
                    n_seen += 1
                    if t_first is None:
                        t_first = time.monotonic()
                if kind == "err":
                    raise ApiError(500, "engine error: %s" % val, code="engine_error")
                if kind == "end":
                    n_out = val
                    break
                txt = sd.push(val)
                if not txt or stopped_by_text:
                    continue
                txt, hit = sf.push(txt)
                for part in self._route(rs, ts, txt):
                    yield part
                if hit:
                    stopped_by_text = True
                    stop_flag.set()
            if not stopped_by_text:
                tail, _ = sf.push(sd.flush())
                for part in self._route(rs, ts, tail + sf.flush()):
                    yield part
            r, c = rs.flush()
            if r:
                yield ("reasoning", r)
            if c:
                c = ts.push(c)
                if c:
                    yield ("content", c)
            rest, calls = ts.finish()
            if rest:
                yield ("content", rest)
            if calls:
                yield ("tool_calls", calls)
            reason = stats.get("reason")
            finish = "stop" if (stopped_by_text or reason == "stop") else "length"
            if calls:
                finish = "tool_calls"
            t_end = time.monotonic()
            info = dict(finish=finish, prompt_tokens=len(req["ids"]), completion_tokens=n_out,
                        queue_ms=round((t_start - t_arrive) * 1000), total_ms=round((t_end - t_start) * 1000),
                        ttft_ms=round((t_first - t_start) * 1000) if t_first else None)
            if stats.get("cached_tokens"):
                info["cached_tokens"] = stats["cached_tokens"]
            if t_first and n_out > 1 and t_end > t_first:
                info["tok_s"] = round((n_out - 1) / (t_end - t_first), 2)
            if stats.get("mtp_steps"):
                info["engine_steps"] = stats["mtp_steps"]
                info["tokens_per_step"] = round(stats["n_decoded"] / stats["mtp_steps"], 3)
            completed = True
            self._record(req, info)
            yield ("done", info)
        finally:
            stop_flag.set()
            try:
                await asyncio.shield(fut)
            finally:
                self.running -= 1
                self.sem.release()
                if not completed:
                    self.m.inc("plasm_generations_total", finish="aborted")
                    log.info(json.dumps({"event": "aborted", "id": req.get("rid"), "endpoint": req.get("endpoint"),
                                         "prompt_tokens": len(req["ids"]), "completion_tokens": n_seen}))

    def _route(self, rs, ts, txt):
        for kind, text in self._split(rs, txt):
            if kind == "content":
                text = ts.push(text)
            if text:
                yield (kind, text)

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
def _oa_call(index, c):
    d = {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
    if index is not None:
        d["index"] = index
    return d


def _openai_error(e):
    return web.json_response({"error": {"message": e.message, "type": "invalid_request_error" if e.status < 500 else "server_error",
                                        "param": e.param, "code": e.code}}, status=e.status,
                             headers={"Retry-After": "1"} if e.status == 429 else None)


def _anthropic_error(e):
    typ = "invalid_request_error" if e.status < 500 else "api_error"
    if e.status == 429:
        typ = "rate_limit_error"
    return web.json_response({"type": "error", "error": {"type": typ, "message": e.message}}, status=e.status,
                             headers={"Retry-After": "1"} if e.status == 429 else None)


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

    @web.middleware
    async def observe(request, handler):
        request["rid"] = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        status = 500
        try:
            resp = await handler(request)
            status = resp.status
            if not resp.prepared:
                resp.headers["x-request-id"] = request["rid"]
            return resp
        except web.HTTPException as e:
            status = e.status
            raise
        finally:
            svc.m.inc("plasm_requests_total", endpoint=request.path, status=status)

    def _admit(request, req):
        svc.check_capacity()
        req["rid"], req["endpoint"] = request["rid"], request.path

    app = web.Application(middlewares=[observe, auth], client_max_size=64 * 1024 * 1024)

    async def health(_):
        return web.json_response({"status": "ok"})

    async def models(_):
        return web.json_response({"object": "list", "data": [{
            "id": svc.model_name, "object": "model", "created": svc.created, "owned_by": "plasm",
            "max_model_len": svc.window, "context_length": svc.window}]})

    async def sse_open(request):
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache",
                                                       "x-request-id": request["rid"]})
        await resp.prepare(request)
        return resp

    async def chat(request):
        kind = "chat"
        try:
            body = await _body(request)
            req = svc.prepare("chat", body)
            _admit(request, req)
        except ApiError as e:
            return _openai_error(e)
        return await _openai_respond(request, body, req, chat_mode=True)

    async def completions(request):
        try:
            body = await _body(request)
            req = svc.prepare("completion", body)
            _admit(request, req)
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
                    elif kind == "tool_calls":
                        if chat_mode:
                            await send(chunk({"tool_calls": [_oa_call(i, c) for i, c in enumerate(val)]}))
                    elif chat_mode:
                        await send(chunk({"reasoning_content" if kind == "reasoning" else "content": val}))
                    elif kind == "content":
                        await send(chunk(text=val))
                usage = {"prompt_tokens": info["prompt_tokens"], "completion_tokens": info["completion_tokens"],
                         "total_tokens": info["prompt_tokens"] + info["completion_tokens"],
                         "prompt_tokens_details": {"cached_tokens": info.get("cached_tokens", 0)}}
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
        reasoning, content, info, calls = "", "", None, []
        try:
            async for kind, val in svc.run(req, None):
                if kind == "done":
                    info = val
                elif kind == "reasoning":
                    reasoning += val
                elif kind == "tool_calls":
                    calls = val
                else:
                    content += val
        except ApiError as e:
            return _openai_error(e)
        usage = {"prompt_tokens": info["prompt_tokens"], "completion_tokens": info["completion_tokens"],
                 "total_tokens": info["prompt_tokens"] + info["completion_tokens"],
                 "prompt_tokens_details": {"cached_tokens": info.get("cached_tokens", 0)}}
        if chat_mode:
            msg = {"role": "assistant", "content": content if (content or not calls) else None}
            if reasoning:
                msg["reasoning_content"] = reasoning
            if calls:
                msg["tool_calls"] = [_oa_call(None, c) for c in calls]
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
            _admit(request, req)
        except ApiError as e:
            return _anthropic_error(e)
        mid = "msg_" + uuid.uuid4().hex[:24]
        base = {"id": mid, "type": "message", "role": "assistant", "model": svc.model_name, "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(req["ids"]), "output_tokens": 0}}

        def stop_reason(info):
            return {"stop": "end_turn", "tool_calls": "tool_use"}.get(info["finish"], "max_tokens")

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
                    if kind == "tool_calls":
                        if cur is not None:
                            await ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                        for c in val:
                            idx += 1
                            tid = "toolu_" + c["id"][5:]
                            await ev("content_block_start", {"type": "content_block_start", "index": idx,
                                     "content_block": {"type": "tool_use", "id": tid, "name": c["name"], "input": {}}})
                            await ev("content_block_delta", {"type": "content_block_delta", "index": idx, "delta": {
                                     "type": "input_json_delta", "partial_json": json.dumps(c["arguments"], ensure_ascii=False)}})
                            await ev("content_block_stop", {"type": "content_block_stop", "index": idx})
                        cur = None
                        continue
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
        think, text, info, calls = "", "", None, []
        try:
            async for kind, val in svc.run(req, None):
                if kind == "done":
                    info = val
                elif kind == "reasoning":
                    think += val
                elif kind == "tool_calls":
                    calls = val
                else:
                    text += val
        except ApiError as e:
            return _anthropic_error(e)
        content = []
        if think:
            content.append({"type": "thinking", "thinking": think, "signature": ""})
        if text or not calls:
            content.append({"type": "text", "text": text})
        for c in calls:
            content.append({"type": "tool_use", "id": "toolu_" + c["id"][5:], "name": c["name"], "input": c["arguments"]})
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

    async def metrics(_):
        return web.Response(text=svc.m.render(), content_type="text/plain", charset="utf-8")

    async def props(_):
        e = svc.engine
        return web.json_response({
            "model": svc.model_name, "context_window": svc.window, "uptime_s": int(time.time() - svc.started),
            "engine": {"protocol": 1, "vocab": getattr(e, "vocab", None), "max_candidates": getattr(e, "max_k", None),
                       "max_context": e.max_ctx},
            "queue": {"running": svc.running, "waiting": svc.waiting, "max_waiting": svc.max_queue},
            "sampling_profiles": [{"name": p["name"], "match": p["match"], "default_mode": p.get("default_mode"),
                                   "modes": p["modes"]} for p in (svc.profiles or load_profiles())],
            "chat_template": bool(svc.tok.chat_template), "stop_token_ids": sorted(svc.stop_ids)})

    async def tokenize(request):
        try:
            body = await _body(request)
            if "messages" in body:
                text, _ = svc.build_text("chat", body)
            elif isinstance(body.get("prompt"), str):
                text = body["prompt"]
            else:
                raise ApiError(400, "give either prompt (string) or messages")
        except ApiError as e:
            return _openai_error(e)
        ids = svc.tok.encode(text)
        return web.json_response({"tokens": ids, "count": len(ids), "max_model_len": svc.window})

    async def detokenize(request):
        try:
            body = await _body(request)
            ids = body.get("tokens")
            if not isinstance(ids, list) or not all(isinstance(i, int) for i in ids):
                raise ApiError(400, "tokens must be a list of integers")
        except ApiError as e:
            return _openai_error(e)
        return web.json_response({"prompt": svc.tok.decode(ids)})

    app.add_routes([web.get("/metrics", metrics), web.get("/props", props),
                    web.post("/tokenize", tokenize), web.post("/v1/tokenize", tokenize),
                    web.post("/detokenize", detokenize), web.post("/v1/detokenize", detokenize)])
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
    ap.add_argument("--max-queue", type=int, default=16, help="requests allowed to wait for the engine before HTTP 429")
    ap.add_argument("--no-prefix-cache", action="store_true", help="do not keep prefix-cache snapshots in the engine")
    ap.add_argument("--log-level", default="info", choices=["debug", "info", "warning", "error"])
    ap.add_argument("--log-file", help="write access/generation logs (one JSON object per line) here instead of stderr")
    a = ap.parse_args(argv)
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(name)s %(message)s",
                        **({"filename": a.log_file} if a.log_file else {}))
    tok = Tokenizer.from_gguf(a.gguf)
    eng = Engine([a.engine, "--serve"] + (["--model-dir", a.model_dir] if a.model_dir else []), log=open(a.engine_log, "wb"))
    svc = Service(eng, tok, a.model_name, a.api_key, max_queue=a.max_queue, prefix_cache=not a.no_prefix_cache)
    print("model %s ready, context %d tokens, listening on http://%s:%d" % (a.model_name, svc.window, a.host, a.port), flush=True)
    try:
        web.run_app(make_app(svc), host=a.host, port=a.port, print=None, handler_cancellation=True,
                    shutdown_timeout=10, access_log=None)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
