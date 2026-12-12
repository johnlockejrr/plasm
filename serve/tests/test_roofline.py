import os
import struct
import tempfile

from plasm_serve import roofline
from plasm_serve.gguf import read_tensor_infos


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, tensors):
    out = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), 1)
    out += _s("general.architecture") + struct.pack("<I", 8) + _s("qwen")
    off = 0
    for name, dims, t in tensors:
        out += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", t, off)
    open(path, "wb").write(out)


def test_roofline_bytes():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.gguf")
        write_gguf(p, [("blk.0.attn_q.weight", [2048, 4096], 2),            # Q4_0: 2048*4096/32*18
                       ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], 12),  # Q4_K experts
                       ("blk.40.ffn_gate_exps.weight", [2048, 512, 256], 13),
                       ("blk.40.nextn.eh_proj.weight", [4096, 2048], 13),
                       ("output.weight", [2048, 1000], 2),
                       ("token_embd.weight", [2048, 1000], 2)])
        t = read_tensor_infos(p)
        assert [x[0] for x in t][:2] == ["blk.0.attn_q.weight", "blk.0.ffn_gate_exps.weight"] and t[1][1] == [2048, 512, 256]
        a = roofline.analyse(t, draft_head_mb=0, repack=False)
        assert a["trunk_dense"] == 2048 * 4096 // 32 * 18
        assert a["trunk_exp"] == 2048 * 512 * 256 // 256 * 144 and a["n_expert"] == 256
        assert a["mtp_exp"] == 2048 * 512 * 256 // 256 * 176 and a["mtp_dense"] == 4096 * 2048 // 256 * 176
        assert a["lm_head"] == 2048 * 1000 // 32 * 18 and a["skipped"] == 2048 * 1000 // 32 * 18
        parts = roofline.step_bytes(a)
        assert abs(roofline.distinct(256, 8, 4) - 30.53) < 0.05 and len(parts) == 3


if __name__ == "__main__":
    test_roofline_bytes()
    print("roofline OK")


def test_breakdown():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.gguf")
        write_gguf(p, [("blk.0.attn_q.weight", [2048, 4096], 8),
                       ("blk.1.attn_q.weight", [2048, 4096], 8),
                       ("blk.0.ffn_gate_exps.weight", [2048, 512, 256], 12),
                       ("output.weight", [2048, 1000], 14)])
        g = roofline.breakdown(read_tensor_infos(p), repack=False)
        b, n, c = g[("trunk", "attn_q.weight", "Q8_0")]
        assert c == 2 and b == 2 * 2048 * 4096 // 32 * 34
        eb, _, _ = g[("trunk", "ffn_gate_exps.weight", "Q4_K")]
        assert abs(eb - 2048 * 512 * 256 // 256 * 144 * 8 / 256.0) < 1
        import io
        out = io.StringIO()
        roofline.print_breakdown(g, out)
        assert "if every dense tensor" in out.getvalue()


def test_engine_repack():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.gguf")
        write_gguf(p, [("blk.0.attn_qkv_gate.weight", [2048, 4096], 8),   # repacked to Q4_0
                       ("blk.0.hc_attn_up.weight", [2048, 4096], 8),       # stays Q8_0
                       ("blk.0.ffn_gate_inp.weight", [2048, 256], 0),      # F32 -> BF16
                       ("blk.40.attn_q.weight", [2048, 4096], 8),          # MTP layer is not repacked
                       ("output.weight", [2048, 1000], 8)])
        a = roofline.analyse(read_tensor_infos(p), draft_head_mb=0)
        assert a["trunk_dense"] == 2048 * 4096 // 32 * 18 + 2048 * 4096 // 32 * 34 + 2048 * 256 * 2
        assert a["mtp_dense"] == 2048 * 4096 // 32 * 34 and a["lm_head"] == 2048 * 1000 // 32 * 18
