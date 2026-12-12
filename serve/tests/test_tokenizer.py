import os, random, struct, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from plasm_serve.gguf import read_metadata
from plasm_serve.tokenizer import Tokenizer, StreamDecoder, B2U, render_chat


def w_str(s):
    b = s.encode(); return struct.pack("<Q", len(b)) + b


def w_kv(k, t, v):
    out = w_str(k) + struct.pack("<I", t)
    if t == 8: out += w_str(v)
    elif t == 4: out += struct.pack("<I", v)
    elif t == 9:
        et, items = v
        out += struct.pack("<IQ", et, len(items))
        for x in items:
            out += w_str(x) if et == 8 else struct.pack("<i", x)
    return out


TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def make_gguf(path):
    base = [B2U[b] for b in range(256)]
    merges = ["h e", "he l", "hel l", "hell o", "Ġ w", "Ġw o", "o r", "Ġwo r"]
    merges = [m.replace("Ġ", B2U[32]) for m in merges]
    toks = list(base)
    for m in merges:
        a, b = m.split(" "); toks.append(a + b)
    toks += ["<|im_start|>", "<|im_end|>"]
    types = [1] * (len(toks) - 2) + [3, 3]
    kv = [("general.architecture", 8, "qwen4"), ("tokenizer.ggml.tokens", 9, (8, toks)),
          ("tokenizer.ggml.merges", 9, (8, merges)), ("tokenizer.ggml.token_type", 9, (5, types)),
          ("tokenizer.ggml.eos_token_id", 4, len(toks) - 1), ("tokenizer.chat_template", 8, TEMPLATE)]
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)))
        for k, t, v in kv: f.write(w_kv(k, t, v))
    return toks


def test_all():
    d = tempfile.mkdtemp(); p = os.path.join(d, "t.gguf"); toks = make_gguf(p)
    md = read_metadata(p); assert md["tokenizer.ggml.tokens"] == toks
    t = Tokenizer.from_gguf(p)
    ids = t.encode("hello world")
    assert [toks[i] for i in ids] == ["hello", B2U[32] + "wor", "l", "d"], [toks[i] for i in ids]
    random.seed(1)
    alphabet = "abc hello world\n\t  ÅÄ日本語🙂!?0123 'sx"
    for _ in range(300):
        s = "".join(random.choice(alphabet) for _ in range(random.randint(0, 60)))
        assert t.decode(t.encode(s)) == s, repr(s)
    s = "<|im_start|>user\nhi<|im_end|>"
    ids = t.encode(s); assert ids[0] == t.special["<|im_start|>"] and ids[-1] == t.special["<|im_end|>"]
    assert t.encode(s, parse_special=False)[0] != ids[0]
    # streaming decode of multi-byte chars split across tokens
    sd = StreamDecoder(t); out = "".join(sd.push(i) for i in t.encode("a日🙂b")) + sd.flush()
    assert out == "a日🙂b", out
    assert t.eos_ids == {t.eos}
    r = render_chat(t.chat_template, [{"role": "user", "content": "hi"}])
    assert r == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", repr(r)
    g = "{% for m in messages %}{% if m['role'] == 'assistant' %}A:{% generation %}{{ m['content'] }}{% endgeneration %}\n{% else %}U:{{ m['content'] }}\n{% endif %}{% endfor %}"
    assert render_chat(g, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], False) == "U:q\nA:a"
    print("tokenizer tests OK")


if __name__ == "__main__":
    test_all()
