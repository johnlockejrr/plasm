import io
import os

from plasm_serve import profreport

LOG = """noise
PROFBEGIN
PROF slot=000000000001c000 n=0000000000000064 ns=000000000b2d05e0
PROF slot=0000000000054000 n=0000000000000a00 ns=0000000077359400
PROFWALL ns=0000000200000000 tokens=00000000000003ff
PROFEND
"""


def test_profreport_parse_and_names():
    blocks = profreport.parse(LOG)
    assert len(blocks) == 1 and blocks[0]["tokens"] == 0x3ff and len(blocks[0]["rows"]) == 2
    consts = os.path.join(os.path.dirname(__file__), "..", "..", "kernels", "gfx1201", "qwen4", "qwen4_consts.inc")
    names = profreport.load_names(consts)
    assert names[0x1C000] == "GEMV_Q8_B4" and names[0x54000] == "MOE_DN_Q5K_B128"
    out = io.StringIO()
    profreport.report(blocks[0], names, out)
    text = out.getvalue()
    assert "MOE_DN_Q5K_B128" in text and "MoE experts/router" in text and "119 tok/s" in text


if __name__ == "__main__":
    test_profreport_parse_and_names()
    print("profreport OK")


def test_profreport_decode_block():
    log = ("PROFBEGIN prefill\nPROFWALL ns=0000000000000001 tokens=0000000000000001 steps=0000000000000000\nPROFEND\n"
           "PROFBEGIN decode\nPROF slot=000000000001c000 n=0000000000000064 ns=000000000b2d05e0\n"
           "PROFWALL ns=0000000200000000 tokens=00000000000000c8 steps=0000000000000050\nPROFEND\n")
    blocks = profreport.parse(log)
    assert [b["kind"] for b in blocks] == ["prefill", "decode"] and blocks[1]["steps"] == 0x50
    out = io.StringIO()
    profreport.report(blocks[1], {0x1C000: "GEMV_Q8_B4"}, out)
    assert "tokens/step" in out.getvalue() and "dispatches/step" in out.getvalue()


def test_profreport_phases():
    log = ("PROFBEGIN decode\nPROF slot=000000000001c000 ph=0000000000000000 n=0000000000000004 ns=0000000000100000\n"
           "PROF slot=000000000001c000 ph=0000000000000001 n=0000000000000002 ns=0000000000200000\n"
           "PROFWALL ns=0000000001000000 tokens=0000000000000008 steps=0000000000000002\nPROFEND\n")
    b = profreport.parse(log)[0]
    assert [r[3] for r in b["rows"]] == [0, 1]
    out = io.StringIO()
    profreport.report(b, {0x1C000: "GEMV_Q8_B4"}, out)
    t = out.getvalue()
    assert "draft:GEMV_Q8_B4" in t and "draft steps" in t
