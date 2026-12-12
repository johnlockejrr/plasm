"""Byte-level BPE tokenizer built from GGUF metadata (Qwen / GPT-2 style),
plus chat-template rendering with the template stored in the GGUF."""
import regex

from .gguf import read_metadata

# Qwen2/3 pre-tokenizer
_PRETOK = regex.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _bytes_to_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


B2U = _bytes_to_unicode()
U2B = {v: k for k, v in B2U.items()}


class Tokenizer:
    def __init__(self, tokens, merges, token_types=None, bos=None, eos=None, chat_template=None, eos_ids=None):
        self.tokens = tokens
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.ranks = {}
        for r, m in enumerate(merges):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = r
        # control (3) and user-defined (4) tokens are matched literally in text
        self.special = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special[tokens[i]] = i
        self._sp_re = None
        if self.special:
            alts = sorted(self.special, key=len, reverse=True)
            self._sp_re = regex.compile("(" + "|".join(regex.escape(a) for a in alts) + ")")
        self.bos = bos
        self.eos = eos
        self.eos_ids = set(eos_ids or ([eos] if eos is not None else []))
        self.chat_template = chat_template
        self._cache = {}

    @classmethod
    def from_gguf(cls, path):
        md = read_metadata(path)
        eos = md.get("tokenizer.ggml.eos_token_id")
        tok = cls(
            md["tokenizer.ggml.tokens"],
            md["tokenizer.ggml.merges"],
            md.get("tokenizer.ggml.token_type"),
            md.get("tokenizer.ggml.bos_token_id"),
            eos,
            md.get("tokenizer.chat_template"),
        )
        tok.context_length = md.get(md.get("general.architecture", "") + ".context_length")
        tok.stop_ids_from_gguf = [i for k, i in ((k, md[k]) for k in md if k.endswith("_token_id") and k.startswith("tokenizer.ggml.eo")) if i is not None]
        tok.eos_ids |= set(tok.stop_ids_from_gguf)
        return tok

    def _bpe(self, word):
        c = self._cache.get(word)
        if c is not None:
            return c
        parts = list(word)
        while len(parts) > 1:
            best = None
            best_r = None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_r is None or r < best_r):
                    best, best_r = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        ids = []
        for p in parts:
            i = self.vocab.get(p)
            if i is None:  # unreachable for byte-level vocabularies
                raise ValueError("token %r not in vocabulary" % p)
            ids.append(i)
        if len(self._cache) < 100000:
            self._cache[word] = ids
        return ids

    def _encode_plain(self, text):
        out = []
        for m in _PRETOK.finditer(text):
            w = "".join(B2U[b] for b in m.group().encode("utf-8"))
            out.extend(self._bpe(w))
        return out

    def encode(self, text, parse_special=True):
        if not parse_special or self._sp_re is None:
            return self._encode_plain(text)
        out = []
        for i, piece in enumerate(self._sp_re.split(text)):
            if not piece:
                continue
            if i % 2 == 1:
                out.append(self.special[piece])
            else:
                out.extend(self._encode_plain(piece))
        return out

    def decode_bytes(self, ids):
        b = bytearray()
        for i in ids:
            if not 0 <= i < len(self.tokens):
                continue  # padded embedding rows have no text
            t = self.tokens[i]
            if t in self.special:
                b += t.encode("utf-8")
            else:
                b += bytes(U2B[c] for c in t)
        return bytes(b)

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")


class StreamDecoder:
    """Incremental detokenizer: emits only complete UTF-8 sequences."""

    def __init__(self, tok):
        self.tok = tok
        self.buf = b""

    def push(self, tid):
        self.buf += self.tok.decode_bytes([tid])
        try:
            s = self.buf.decode("utf-8")
            self.buf = b""
            return s
        except UnicodeDecodeError as e:
            if e.start == 0 and len(self.buf) - e.start < 4 and e.reason.startswith("unexpected end"):
                return ""
            s = self.buf[:e.start].decode("utf-8", errors="replace") if e.start else ""
            rest = self.buf[e.start:]
            # incomplete tail stays buffered; invalid bytes become U+FFFD
            if e.reason.startswith("unexpected end"):
                self.buf = rest
                return s
            self.buf = b""
            return s + rest.decode("utf-8", errors="replace")

    def flush(self):
        s = self.buf.decode("utf-8", errors="replace")
        self.buf = b""
        return s


def _generation_extension():
    """HF templates wrap assistant text in {% generation %}...{% endgeneration %} (training masks);
    for rendering prompts the tag is a no-op."""
    from jinja2 import nodes
    from jinja2.ext import Extension

    class GenerationTag(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)

        def _pass(self, caller):
            return caller()

    return GenerationTag


def render_chat(template, messages, add_generation_prompt=True, tools=None, bos_token="", eos_token="", **kw):
    """Render a GGUF-embedded Jinja chat template (HF-compatible environment)."""
    import json
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_generation_extension()])

    def raise_exception(msg):
        raise ValueError(msg)

    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False, **{x: y for x, y in k.items() if x in ("indent", "sort_keys")})
    env.globals["strftime_now"] = lambda fmt: __import__("time").strftime(fmt)
    return env.from_string(template).render(
        messages=messages, add_generation_prompt=add_generation_prompt, tools=tools,
        bos_token=bos_token, eos_token=eos_token, **kw)
