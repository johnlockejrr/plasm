# plasm_serve

Python side of the resident-model serving layer (design: `docs/SERVE_DESIGN.md`).

| module | purpose |
|---|---|
| `sampler.py`, `profiles.py/json` | temperature/top_p/top_k/min_p/penalties, per-model default sets |
| `gguf.py`, `tokenizer.py` | GGUF metadata reader, byte-level BPE (Qwen pre-tokenizer), GGUF chat template |
| `engine.py` | client for `qwen4_kfd --serve` (protocol v1: frames on fd 3/4), speculative sample-and-compare |
| `cli.py` | interactive/one-shot test client; model stays loaded between prompts |
| `server.py`, `textproc.py` | OpenAI + Anthropic HTTP API (streaming, stop strings, reasoning split, usage, context errors) |
| `probe.py`, `determinism.py` | diagnostics: greedy vs sampled path; bit-for-bit repeatability of the engine |

    pip install -r serve/requirements.txt
    python3 -m plasm_serve.cli --engine ../kernels/gfx1151/qwen4/build/qwen4_kfd \
        --model-dir <model dir> --gguf <model.gguf> --think

Tests (no GPU needed; `tests/fake_engine.py` speaks the protocol):

    cd serve && for t in sampler profiles tokenizer engine cli; do PYTHONDONTWRITEBYTECODE=1 python3 -I tests/test_$t.py; done

(`test_cli.py` runs `python3 -m plasm_serve.cli` from `serve/`, so run it from there.)

## HTTP server

    python3 -m plasm_serve.server --engine ../kernels/gfx1151/qwen4/build/qwen4_kfd \
        --model-dir <models dir> --gguf <first shard.gguf> --model-name qwen4-35b-a3b --port 8000 [--api-key KEY]

The model is loaded once at start-up and stays resident. One request runs at a time; others queue.

    curl localhost:8000/v1/chat/completions -H 'content-type: application/json' \
      -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"What is 17*23?"}],"max_tokens":300}'
    curl localhost:8000/v1/messages -H 'content-type: application/json' \
      -d '{"model":"qwen4-35b-a3b","max_tokens":300,"messages":[{"role":"user","content":"hi"}]}'

* Sampling: per-model defaults from `profiles.json` (Qwen4 thinking / non-thinking sets); any of
  `temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty, repetition_penalty, seed` in the
  request overrides them. Thinking is on unless `chat_template_kwargs.enable_thinking=false` (OpenAI) or
  `thinking.type="disabled"` (Anthropic); reasoning comes back as `reasoning_content` / a `thinking` block.
* Context: `/v1/models` reports `max_model_len`; an over-long request gets HTTP 400 `context_length_exceeded`;
  `/v1/messages/count_tokens` counts prompt tokens. Conversation compaction is the client's job.
* Not supported yet: tool calls, images, `n > 1`, logprobs.
