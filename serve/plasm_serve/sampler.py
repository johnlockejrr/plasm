"""Token sampler working on a candidate set of (token id, exact logit) pairs.

The engines never hand the frontend a full-vocabulary logit vector.  They hand
over the K best candidates (plain qwen4: top-K of the full exact logits;
exl3/dflash2: the exact-scored survivors of the 2-bit screen).  Everything in
this module therefore works on that candidate set.

Operation order follows vLLM's v1 sampler, which is what Alibaba's recommended
Qwen settings are tuned for:

    1. penalties: repetition, then frequency, then presence
    2. temperature
    3. min_p            (argmax-invariant processor)
    4. top_k, then top_p (top_p sees the distribution renormalised after top_k)
    5. draw one token

Greedy (temperature < 1e-5) is the argmax of the penalised logits; ties go to
the smaller token id so results do not depend on candidate order.

Exactness.  If the kept set is cut by top_k or min_p *inside* the candidate set
the result is identical to sampling from the full vocabulary, provided the
candidates really are the top-K.  Penalties only ever lower a logit, so a token
outside the (unpenalised) top-K can never be promoted into the kept set by a
penalty.  If nothing cuts the set before the candidates run out (top_k disabled
and min_p/top_p not selective enough) the distribution is truncated to the
candidates; ``Choice.exact`` is False in that case.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

GREEDY_EPS = 1e-5  # vLLM treats temperature below this as greedy
_TOL = 1e-9


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 or -1 disables
    min_p: float = 0.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    seed: int | None = None

    def validate(self) -> "SamplingParams":
        if not self.temperature >= 0.0:
            raise ValueError("temperature must be >= 0")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.top_k < -1:
            raise ValueError("top_k must be >= -1 (0 or -1 disables)")
        if not 0.0 <= self.min_p <= 1.0:
            raise ValueError("min_p must be in [0, 1]")
        if not -2.0 <= self.presence_penalty <= 2.0:
            raise ValueError("presence_penalty must be in [-2, 2]")
        if not -2.0 <= self.frequency_penalty <= 2.0:
            raise ValueError("frequency_penalty must be in [-2, 2]")
        if not self.repetition_penalty > 0.0:
            raise ValueError("repetition_penalty must be > 0")
        return self

    @property
    def greedy(self) -> bool:
        return self.temperature < GREEDY_EPS


@dataclass(frozen=True)
class Choice:
    token: int
    prob: float  # probability of the chosen token under the final distribution
    n_kept: int  # size of the set sampled from
    exact: bool  # False if the candidate cap may have truncated the distribution


class SamplerState:
    """Per-request state: RNG plus the token history the penalties need."""

    def __init__(self, params: SamplingParams, prompt_ids: Iterable[int] = ()):
        self.params = params.validate()
        self.rng = np.random.default_rng(params.seed)
        # vLLM: repetition penalty sees prompt + output; presence/frequency see output only.
        self.seen_any: set[int] = set(int(t) for t in prompt_ids)
        self.out_counts: dict[int, int] = {}

    def push(self, token: int) -> None:
        token = int(token)
        self.seen_any.add(token)
        self.out_counts[token] = self.out_counts.get(token, 0) + 1


def _apply_penalties(ids: np.ndarray, logits: np.ndarray, p: SamplingParams, st: SamplerState) -> np.ndarray:
    out = logits.copy()
    if p.repetition_penalty != 1.0 and st.seen_any:
        mask = np.fromiter((int(t) in st.seen_any for t in ids), dtype=bool, count=len(ids))
        pos = mask & (out > 0)
        neg = mask & (out <= 0)
        out[pos] /= p.repetition_penalty
        out[neg] *= p.repetition_penalty
    if (p.frequency_penalty != 0.0 or p.presence_penalty != 0.0) and st.out_counts:
        cnt = np.fromiter((st.out_counts.get(int(t), 0) for t in ids), dtype=np.float64, count=len(ids))
        out -= p.frequency_penalty * cnt
        out -= p.presence_penalty * (cnt > 0)
    return out


def _sorted_desc(ids: np.ndarray, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.lexsort((ids, -logits))  # logit descending, token id ascending
    return ids[order], logits[order]


def distribution(
    ids: Sequence[int] | np.ndarray,
    logits: Sequence[float] | np.ndarray,
    state: SamplerState,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Final sampling distribution: (token ids, probabilities, exact).

    Tokens are ordered by descending probability.  Does not consume randomness
    and does not modify ``state``.  For greedy params the distribution is a
    point mass on the argmax.
    """
    p = state.params
    ids = np.asarray(ids, dtype=np.int64)
    lg = np.asarray(logits, dtype=np.float64)
    if ids.ndim != 1 or ids.shape != lg.shape or len(ids) == 0:
        raise ValueError("candidates must be equal-length non-empty 1-D arrays")
    if len(np.unique(ids)) != len(ids):
        raise ValueError("duplicate candidate token ids")

    lg = _apply_penalties(ids, lg, p, state)
    ids, lg = _sorted_desc(ids, lg)

    if p.greedy:
        return ids[:1], np.ones(1), True

    z = lg / p.temperature
    pr = np.exp(z - z[0])
    pr /= pr.sum()

    n = len(ids)
    n_min = n
    if p.min_p > 0.0:
        n_min = int(np.count_nonzero(pr >= p.min_p * pr[0] * (1.0 - _TOL)))
    n_k = n
    if p.top_k > 0:
        n_k = min(n, p.top_k)
    n1 = max(1, min(n_min, n_k))
    exact = n1 < n

    pr = pr[:n1] / pr[:n1].sum()
    if p.top_p < 1.0:
        cum = np.cumsum(pr)
        m = int(np.searchsorted(cum, p.top_p - _TOL, side="left")) + 1
        m = max(1, min(m, n1))
        if m < n1:
            exact = True
        pr = pr[:m] / pr[:m].sum()
        n1 = m
    return ids[:n1], pr, exact


def sample(
    ids: Sequence[int] | np.ndarray,
    logits: Sequence[float] | np.ndarray,
    state: SamplerState,
) -> Choice:
    """Draw one token and update the state's history.  Greedy draws no randomness."""
    kept_ids, pr, exact = distribution(ids, logits, state)
    if len(kept_ids) == 1:
        k = 0
    else:
        u = state.rng.random()
        k = int(np.searchsorted(np.cumsum(pr), u, side="right"))
        k = min(k, len(kept_ids) - 1)
    tok = int(kept_ids[k])
    state.push(tok)
    return Choice(token=tok, prob=float(pr[k]), n_kept=len(kept_ids), exact=exact)


def accept_drafts(
    candidates: Sequence[tuple[Sequence[int], Sequence[float]]],
    drafts: Sequence[int],
    state: SamplerState,
) -> list[int]:
    """Sample-and-compare verification for speculative engines.

    ``candidates[i]`` are the target model's candidates at position i, computed
    with the drafts before i as context; there must be len(drafts) + 1 entries
    (the last one yields the bonus token).  Each position draws a token from the
    *target* distribution; the draft is accepted when it equals that draw.
    Emitted tokens are therefore always target samples, so the output has
    exactly the distribution of ordinary sequential sampling, and with a fixed
    seed it is bit-identical to it.  Returns the emitted tokens (at least one).
    """
    if len(candidates) != len(drafts) + 1:
        raise ValueError("need len(drafts) + 1 candidate sets")
    out: list[int] = []
    for i, (ids, lg) in enumerate(candidates):
        tok = sample(ids, lg, state).token
        out.append(tok)
        if i < len(drafts) and tok == drafts[i]:
            continue
        break
    return out
