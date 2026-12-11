# plasm_serve

Python side of the resident-model serving layer (design: `docs/SERVE_DESIGN.md`).

| module | purpose |
|---|---|
| `sampler.py`, `profiles.py/json` | temperature/top_p/top_k/min_p/penalties, per-model default sets |
| `gguf.py`, `tokenizer.py` | GGUF metadata reader, byte-level BPE (Qwen pre-tokenizer), GGUF chat template |
| `engine.py` | client for `qwen4_kfd --serve` (protocol v1: frames on fd 3/4), speculative sample-and-compare |
| `cli.py` | interactive/one-shot test client; model stays loaded between prompts |

    pip install -r serve/requirements.txt
    python3 -m plasm_serve.cli --engine ../kernels/gfx1151/qwen4/build/qwen4_kfd \
        --model-dir <model dir> --gguf <model.gguf> --think

Tests (no GPU needed; `tests/fake_engine.py` speaks the protocol):

    cd serve && for t in sampler profiles tokenizer engine cli; do PYTHONDONTWRITEBYTECODE=1 python3 -I tests/test_$t.py; done

(`test_cli.py` runs `python3 -m plasm_serve.cli` from `serve/`, so run it from there.)
