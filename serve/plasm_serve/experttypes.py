"""Which quantisation does each layer's routed-expert tensors use?  (design input for the expert-grouped MoE kernels)

    python3 -m plasm_serve.experttypes /path/to/Qwen4-...-00001-of-00002.gguf [second shard ...]
"""
import re
import sys
from collections import defaultdict

from .gguf import read_tensor_infos

NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 23: "IQ4_XS", 30: "BF16"}


def main(argv=None):
    paths = (argv if argv is not None else sys.argv[1:])
    if not paths:
        sys.exit(__doc__)
    layers = defaultdict(dict)
    shape = {}
    for p in paths:
        for name, dims, t in read_tensor_infos(p):
            m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", name)
            if m:
                layers[int(m.group(1))][m.group(2)] = NAMES.get(t, "type%d" % t)
                shape[m.group(2)] = dims
    print("expert tensor dims (ggml order):", {k: v for k, v in sorted(shape.items())})
    combos = defaultdict(list)
    for l, d in sorted(layers.items()):
        combos[(d.get("gate"), d.get("up"), d.get("down"))].append(l)
    print("%-8s %-8s %-8s  layers" % ("gate", "up", "down"))
    for (g, u, d), ls in sorted(combos.items(), key=lambda kv: -len(kv[1])):
        print("%-8s %-8s %-8s  %d: %s" % (g, u, d, len(ls), ",".join(map(str, ls))))


if __name__ == "__main__":
    main()
