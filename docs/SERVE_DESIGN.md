# Plasm serving layer: design

Status: design, written before the implementation. Sections marked *(to confirm)* depend on engine code that is read while the matching task is done and are updated then.

## Goals

- Keep the model **resident**. One long-lived engine process loads the weights once; requests never reload.
- Speak the APIs clients already use: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`) and Anthropic (`/v1/messages`), both with streaming.
- Real sampling: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, with per-model default sets (Alibaba's recommended values for Qwen4).
- Do not slow down greedy decoding, and do not change the existing greedy results.

## Non-goals (v1)

- Continuous batching. The batch lanes (B=8/16) are used by speculative decoding, not by separate users. Requests run one at a time; others wait in a queue.
- Putting HTTP, JSON or Jinja into assembly.

## Architecture

```
 client ──HTTP──▶ plasm_serve (Python, async)  ──pipe/socket──▶  engine (NASM, resident)
 OpenAI / Anthropic    chat template, stop strings,   binary frames      weights, KFD queues,
 SSE streaming         tool/reasoning parsing,                           KV / state arenas
                       sampler, request queue
```

The engine does what only it can do: run the model and return candidate logits. The frontend does everything that is easier to write and test in Python, including the sampler.

## Sampling

Implemented in `serve/plasm_serve/sampler.py` and tested without a GPU (`serve/tests`).

Order of operations follows vLLM's v1 sampler, the reference for Alibaba's recommendations:

1. penalties: repetition (prompt + output tokens), frequency, presence (output tokens only)
2. temperature
3. `min_p`
4. `top_k`, then `top_p` on the distribution renormalised after `top_k`
5. draw one token

`temperature < 1e-5` is greedy: argmax of the penalised logits, ties to the smaller token id.

### Candidate cap (read this)

The sampler never sees the full vocabulary. The engine returns the **K best candidates** as (token id, exact logit) pairs: K up to 64 on the plain `qwen4` engine (GPU top-K kernels), up to 128 on the exl3/dflash2 engines (survivors of the 2-bit screen). Consequences:

- **Exact whenever the kept set is cut inside the candidates.** With `top_k <= K` (Qwen's recommended `top_k=20`), or when `min_p` / `top_p` cut the set before the candidates run out, the result is identical to sampling from the full vocabulary. This is tested against an independent full-vocabulary reference: 400 random trials with penalties, agreement better than 1e-9.
- **Penalties are safe.** They only ever lower a logit, so a token outside the unpenalised top-K cannot be promoted into the kept set by a penalty.
- **Truncated when nothing cuts the set.** If a request disables `top_k` (0 or -1) and uses only `top_p` (or nothing) with a very flat distribution, the nucleus can extend past the K candidates. The distribution is then truncated to the K candidates. Each sampled token carries an `exact` flag; the server logs a counter of truncated draws, and reports it in a response header (`x-plasm-sampling-truncated`).
- **Candidate quality depends on the engine** *(to confirm in tasks #19, #22)*:
  - plain `qwen4`: the LM head materialises the full 248,320-entry logits, and two new kernels (`k_topk_s1`, `k_topk_s2`: per-workgroup selection, then a 256-way merge) extract the exact top-K from them. No recall question. The kernels are checked by `make test-topk` in `kernels/<arch>/qwen4`.
  - `qwen4-exl3`, `qwen4-dflash2`: a 2-bit screen picks the rows that are then scored exactly. Greedy only needs the single best row to survive the screen; sampling needs the true top 20. Screen recall is measured on hardware (task #23) before this is trusted. Fallback: an optional exact head over the whole vocabulary.

### Per-model defaults

`serve/plasm_serve/profiles.json` holds default sets per model family, chosen by a regex on the model name and by thinking mode. Request fields override the profile. Shipped:

| profile | mode | temperature | top_p | top_k | min_p | presence | repetition |
|---|---|---|---|---|---|---|---|
| qwen4 | thinking | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| qwen4 | non_thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |
| generic | either | 1.0 | 1.0 | off | 0.0 | 0.0 | 1.0 |

Thinking mode comes from the request (`chat_template_kwargs.enable_thinking` for OpenAI, `thinking` for Anthropic); if absent, the profile's `default_mode` is used (`thinking` for qwen4, an assumption to check against the model's chat template).

### Speculative engines

`qwen4-exl3` and `qwen4-dflash2` currently accept a draft token only if it equals the target's argmax. With sampling, each verified position instead draws a token from the target distribution (`accept_drafts`), and the draft is accepted when it equals that draw. Emitted tokens are always target samples, so the output distribution is exactly that of ordinary sampling; with a fixed seed the output is bit-identical to non-speculative sampling (tested). The price is a lower acceptance rate as temperature rises. Greedy requests keep the existing fast path unchanged.

## Engine protocol (v1) *(to confirm in task #20)*

Binary frames over the engine's stdin/stdout (the frontend spawns the engine): `u32 type, u32 length, payload`, little-endian. No JSON in assembly.

Frontend to engine: `REQUEST` (flags, `max_new`, `K`, prompt text), `TOKEN` (chosen token, plain engine), `ACCEPT` (emitted tokens, speculative engines), `CANCEL`, `SHUTDOWN`.

Engine to frontend: `READY` (vocab size, max K, context length), `PROMPT_TOKENS` (the ids the engine's tokenizer produced, needed for the repetition penalty), `CANDIDATES` (per position: K x (u32 id, f32 logit), and the draft tokens used), `TOKENS` (greedy fast path: tokens streamed while the engine free-runs), `DONE` (stop reason, timings), `ERROR`.

One round trip per token (plain) or per verify step (speculative). Expected cost is well under a millisecond against 12 to 28 ms per step; measured on hardware.

Open point: whether the engine's tokenizer recognises special tokens (`<|im_start|>`) in rendered text. If not, the frontend sends token ids built from the GGUF vocabulary instead.

## Frontend

Async Python (aiohttp), one engine, one worker, a FIFO queue, cancel on client disconnect. Chat templates via Jinja from the model's metadata. Tool-call and reasoning-block parsing adapted from vLLM's parsers (Apache-2.0); copied files keep their licence headers and are listed in `serve/THIRD_PARTY.md`.

## Testing

- Sandbox (no GPU): sampler and profiles unit tests; HTTP frontend against a fake engine that speaks the frame protocol.
- Hardware (Strix Halo): greedy output identical to the existing engines; smoke through `curl`, an OpenAI client and an Anthropic client; temperature sweeps; screen-recall measurement; speculative acceptance versus temperature.

## Branching

Work lives on `gfx1151-serve`, based on `gfx1151-port`. `main` and `gfx1151-port` are not touched.


## Context length

The qwen4 engine's context used to be fixed at 2048 tokens. The KV cache now lives in its own
buffers (`g_kv_k`/`g_kv_v`) sized at build time: `make SEQ_LOG2=n` (default 15 = 32768 tokens).
Cost is 44 KiB per position (K+V over the 11 attention layers including the MTP block), i.e.
1.4 GiB at 32K and 5.5 GiB at 128K. `READY.max_ctx` reports the built value and the client
rejects requests with `prompt + max_new + 8 > max_ctx` with "context length exceeded".
The attention kernels take the position count at run time, so no kernel changed.
Known limits at long context: prefill is one token per pass (slow) and decode attention uses
16 single-wave workgroups; both are tracked as follow-up tasks.

## Prefix cache (protocol v1 extension)

The engine keeps up to `SNAP_N` (6) snapshots of the recurrent state (GDN state, conv state, PLE conv: one 64 MiB slot each,
a GPU copy that takes about a millisecond). The attention K/V rows of the snapshotted prefix simply stay in the live KV cache;
a snapshot is dropped the moment a request starts overwriting rows below its length.

* READY carries a fifth word, `features` (bit 0 = prefix cache). Older clients ignore it.
* REQUEST flag bit 1 (value 2) adds an extended header after the 16 byte header: `u32 n_snap (<= 8)` and `u32 pos[n_snap]`.
  While prefilling, the engine saves a snapshot after `pos` tokens have been processed (the batched prefill never steps over
  a requested position).
* A snapshot of length L is usable by a new prompt whose tokens `[0, L]` (L + 1 tokens, because the MTP layer's K/V row
  L-1 depends on token L) are identical and which has more than L tokens. The engine restores the longest such snapshot and
  prefills only the rest.
* DONE carries a fifth word: the number of prompt tokens served from the cache.

`plasm_serve.server` asks for snapshots at the end of the system message, at the start of the last message (the next turn of a
conversation shares everything before it) and at the last prompt token (exact repeats). `usage.prompt_tokens_details.cached_tokens`,
the generation log (`cached_tokens`) and `plasm_prompt_cached_tokens_total` report the hits. `--no-prefix-cache` turns it off.

Numerics: a cache hit regroups the remaining prompt tokens into different batches than a cold prefill, so logits can move by
the same few tenths as any other batching change; greedy output is normally identical.
