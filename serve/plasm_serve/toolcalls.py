"""Tool-call support: request normalisation (OpenAI / Anthropic -> chat-template messages),
output parsing (<tool_call> blocks, JSON and XML-function styles) and a streaming splitter."""
import json
import re
import uuid

OPEN, CLOSE = "<tool_call>", "</tool_call>"


# ---------------------------------------------------------------- request side -------------
def openai_tools(tools):
    """Validate an OpenAI `tools` list; returns the list passed to the chat template."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict) or t.get("type") != "function" or not isinstance(t.get("function"), dict) \
                or not isinstance(t["function"].get("name"), str):
            raise ValueError("each tool must be {\"type\":\"function\",\"function\":{\"name\":...}}")
        out.append({"type": "function", "function": t["function"]})
    return out


def anthropic_tools(tools):
    out = []
    for t in tools or []:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str):
            raise ValueError("each tool needs a name")
        fn = {"name": t["name"], "description": t.get("description", ""),
              "parameters": t.get("input_schema") or {"type": "object", "properties": {}}}
        out.append({"type": "function", "function": fn})
    return out


def _args_obj(a):
    if isinstance(a, str):
        try:
            v = json.loads(a) if a.strip() else {}
            return v if isinstance(v, dict) else {"value": v}
        except ValueError:
            return {"arguments": a}
    return a if isinstance(a, dict) else {}


def normalize_openai_messages(raw, flat):
    """OpenAI messages -> template messages (assistant tool_calls get dict arguments)."""
    msgs = []
    for m in raw:
        role = "system" if m.get("role") == "developer" else m.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise ValueError("invalid message role %r" % m.get("role"))
        out = {"role": role, "content": flat(m.get("content"))}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = c.get("function") or {}
                calls.append({"id": c.get("id"), "type": "function",
                              "function": {"name": f.get("name"), "arguments": _args_obj(f.get("arguments"))}})
            out["tool_calls"] = calls
        if role == "tool":
            out["tool_call_id"] = m.get("tool_call_id")
        msgs.append(out)
    return msgs


def normalize_anthropic_messages(raw, flat):
    """Anthropic messages (content blocks incl. tool_use / tool_result) -> template messages."""
    msgs = []
    for m in raw:
        role = m.get("role")
        if role not in ("user", "assistant"):
            raise ValueError("invalid message role %r" % role)
        c = m.get("content")
        if isinstance(c, str) or c is None:
            msgs.append({"role": role, "content": c or ""})
            continue
        if not isinstance(c, list):
            raise ValueError("invalid content")
        text, calls, results = [], [], []
        for b in c:
            t = b.get("type") if isinstance(b, dict) else None
            if t == "text":
                text.append(b.get("text", ""))
            elif t == "thinking" or t == "redacted_thinking":
                continue
            elif t == "tool_use" and role == "assistant":
                calls.append({"id": b.get("id"), "type": "function",
                              "function": {"name": b.get("name"), "arguments": _args_obj(b.get("input"))}})
            elif t == "tool_result" and role == "user":
                inner = b.get("content")
                if isinstance(inner, list):
                    inner = "".join(x.get("text", "") for x in inner if isinstance(x, dict) and x.get("type") == "text")
                body = inner if isinstance(inner, str) else ""
                if b.get("is_error"):
                    body = "Error: " + body
                results.append({"role": "tool", "content": body, "tool_call_id": b.get("tool_use_id")})
            else:
                raise ValueError("unsupported content block type %r (this server is text-only)" % t)
        msgs.extend(results)  # tool results first: they answer the previous assistant turn
        if text or calls or not results:
            msg = {"role": role, "content": "".join(text)}
            if calls:
                msg["tool_calls"] = calls
            msgs.append(msg)
    return msgs


# ---------------------------------------------------------------- output side --------------
_FUNC = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)


def _coerce(value, schema):
    v = value.strip("\n")
    typ = (schema or {}).get("type")
    if typ == "string":
        return v
    try:
        return json.loads(v)
    except ValueError:
        return v


def parse_block(body, tools):
    """Parse the inside of one <tool_call>...</tool_call>; returns (name, args dict) or None."""
    body = body.strip()
    if body.startswith("{"):
        try:
            j = json.loads(body)
        except ValueError:
            return None
        if isinstance(j, dict) and isinstance(j.get("name"), str):
            return j["name"], _args_obj(j.get("arguments", j.get("parameters", {})))
        return None
    m = _FUNC.search(body)
    if not m:
        return None
    name = m.group(1)
    schema = {}
    for t in tools or []:
        if t.get("function", {}).get("name") == name:
            schema = (t["function"].get("parameters") or {}).get("properties", {})
    args = {k: _coerce(v, schema.get(k)) for k, v in _PARAM.findall(m.group(2))}
    return name, args


def parse_calls(text, tools):
    """Split generated text into (plain_text, [ {id,name,arguments(dict)} ])."""
    calls, plain, pos = [], [], 0
    while True:
        i = text.find(OPEN, pos)
        if i == -1:
            plain.append(text[pos:])
            break
        plain.append(text[pos:i])
        j = text.find(CLOSE, i)
        inner = text[i + len(OPEN): j if j != -1 else len(text)]
        r = parse_block(inner, tools)
        if r is None:
            plain.append(text[i: (j + len(CLOSE)) if j != -1 else len(text)])  # not a call: keep as text
        else:
            calls.append({"id": "call_" + uuid.uuid4().hex[:24], "name": r[0], "arguments": r[1]})
        if j == -1:
            break
        pos = j + len(CLOSE)
    return "".join(plain).rstrip(), calls


class ToolStreamSplitter:
    """Passes content through until a <tool_call> starts; from then on text is held for parsing."""

    def __init__(self, tools):
        self.tools = tools
        self.active = bool(tools)
        self.buf = ""        # held-back tail that might be the start of OPEN
        self.tool_text = ""
        self.in_tool = False

    def push(self, text):
        if not self.active:
            return text
        if self.in_tool:
            self.tool_text += text
            return ""
        self.buf += text
        i = self.buf.find(OPEN)
        if i != -1:
            out, self.tool_text, self.buf, self.in_tool = self.buf[:i].rstrip(), self.buf[i:], "", True
            return out
        keep = 0
        for k in range(min(len(OPEN) - 1, len(self.buf)), 0, -1):
            if OPEN.startswith(self.buf[-k:]):
                keep = k
                break
        out, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        body = out.rstrip()                      # hold back trailing whitespace: dropped if a call follows
        self.buf = out[len(body):] + self.buf
        return body

    def finish(self):
        """Return (remaining_plain_text, calls)."""
        if not self.active:
            return "", []
        rest, self.buf = self.buf, ""
        if not self.in_tool:
            return rest, []
        plain, calls = parse_calls(self.tool_text, self.tools)
        return rest + plain, calls
