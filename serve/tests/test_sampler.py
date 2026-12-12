import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from plasm_serve.sampler import (  # noqa: E402
    SamplerState,
    SamplingParams,
    accept_drafts,
    distribution,
    sample,
)


def probs_of(ids, pr):
    return {int(i): float(p) for i, p in zip(ids, pr)}


def ref_full_vocab(logits, prompt, out_tokens, p):
    """Independent, deliberately naive reference over the FULL vocabulary,
    written with masks the way vLLM's torch implementation does it."""
    V = len(logits)
    l = logits.astype(np.float64).copy()
    counts = np.zeros(V)
    for t in out_tokens:
        counts[t] += 1
    seen = set(prompt) | set(out_tokens)
    for t in seen:
        l[t] = l[t] / p.repetition_penalty if l[t] > 0 else l[t] * p.repetition_penalty
    l -= p.frequency_penalty * counts
    l -= p.presence_penalty * (counts > 0)
    z = l / p.temperature
    pr = np.exp(z - z.max())
    pr /= pr.sum()
    if p.min_p > 0:
        pr[pr < p.min_p * pr.max() * (1 - 1e-9)] = 0.0
    if p.top_k > 0:
        kth = np.sort(pr)[::-1][p.top_k - 1]
        pr[pr < kth] = 0.0
    pr /= pr.sum()
    if p.top_p < 1.0:
        order = np.argsort(pr)  # ascending
        cs = np.cumsum(pr[order])
        remove = cs <= (1.0 - p.top_p) + 1e-9
        remove[-1] = False
        pr[order[remove]] = 0.0
        pr /= pr.sum()
    return pr


class TestBasics(unittest.TestCase):
    def test_greedy_is_argmax_and_ties_go_to_lower_id(self):
        st = SamplerState(SamplingParams(temperature=0.0))
        c = sample([7, 3, 9], [1.0, 5.0, 5.0], st)
        self.assertEqual(c.token, 3)
        c2 = sample([9, 3, 7], [5.0, 5.0, 1.0], SamplerState(SamplingParams(temperature=0.0)))
        self.assertEqual(c2.token, 3)

    def test_greedy_draws_no_randomness(self):
        st = SamplerState(SamplingParams(temperature=0.0, seed=1))
        before = st.rng.bit_generator.state
        sample([1, 2], [0.0, 1.0], st)
        self.assertEqual(before, st.rng.bit_generator.state)

    def test_temperature_matches_softmax(self):
        base = np.array([0.5, 0.3, 0.1, 0.06, 0.04])
        ids = np.arange(5)
        for T in (0.7, 1.0, 1.3):
            st = SamplerState(SamplingParams(temperature=T, seed=0))
            k, pr, _ = distribution(ids, np.log(base), st)
            z = np.log(base) / T
            ref = np.exp(z - z.max())
            ref /= ref.sum()
            np.testing.assert_allclose(pr, ref, atol=1e-12)

    def test_empirical_frequencies(self):
        base = np.array([0.5, 0.3, 0.15, 0.05])
        st = SamplerState(SamplingParams(temperature=1.0, seed=42))
        n = 100_000
        counts = np.zeros(4)
        for _ in range(n):
            ids, pr, _ = distribution(np.arange(4), np.log(base), st)
            counts[int(ids[np.searchsorted(np.cumsum(pr), st.rng.random(), side="right")])] += 1
        np.testing.assert_allclose(counts / n, base, atol=0.01)

    def test_top_k_support(self):
        st = SamplerState(SamplingParams(temperature=1.0, top_k=2, seed=3))
        seen = {sample(np.arange(6), np.array([5, 4, 3, 2, 1, 0.0]), SamplerState(SamplingParams(top_k=2, seed=s))).token for s in range(200)}
        self.assertEqual(seen, {0, 1})

    def test_top_p_nucleus(self):
        base = np.array([0.5, 0.3, 0.1, 0.06, 0.04])
        st = SamplerState(SamplingParams(top_p=0.8))
        ids, pr, _ = distribution(np.arange(5), np.log(base), st)
        self.assertEqual(list(ids), [0, 1])
        np.testing.assert_allclose(pr, [0.5 / 0.8, 0.3 / 0.8])
        st = SamplerState(SamplingParams(top_p=0.85))
        ids, _, _ = distribution(np.arange(5), np.log(base), st)
        self.assertEqual(list(ids), [0, 1, 2])

    def test_min_p(self):
        base = np.array([0.5, 0.3, 0.1, 0.06, 0.04])
        st = SamplerState(SamplingParams(min_p=0.2))  # threshold 0.1
        ids, _, _ = distribution(np.arange(5), np.log(base), st)
        self.assertEqual(list(ids), [0, 1, 2])
        st = SamplerState(SamplingParams(min_p=0.5))  # threshold 0.25
        ids, _, _ = distribution(np.arange(5), np.log(base), st)
        self.assertEqual(list(ids), [0, 1])

    def test_presence_and_frequency_penalty(self):
        st = SamplerState(SamplingParams(temperature=0.0, presence_penalty=1.5, frequency_penalty=0.5))
        st.push(2)
        st.push(2)
        # token 2: 10 - 1.5 - 2*0.5 = 7.5 ; token 5: 8
        c = sample([2, 5], [10.0, 8.0], st)
        self.assertEqual(c.token, 5)

    def test_repetition_penalty_sign_handling(self):
        # positive logits are divided: token 1 (seen) 3.0 -> 1.5
        st = SamplerState(SamplingParams(temperature=0.0, repetition_penalty=2.0), prompt_ids=[1])
        self.assertEqual(sample([1, 3], [3.0, 1.4], st).token, 1)
        st = SamplerState(SamplingParams(temperature=0.0, repetition_penalty=2.0), prompt_ids=[1])
        self.assertEqual(sample([1, 3], [3.0, 1.6], st).token, 3)
        # negative logits are multiplied: token 2 (seen) -1.0 -> -2.0, below unseen -1.5
        st = SamplerState(SamplingParams(temperature=0.0, repetition_penalty=2.0), prompt_ids=[2])
        self.assertEqual(sample([2, 3], [-1.0, -1.5], st).token, 3)
        st = SamplerState(SamplingParams(temperature=0.0), prompt_ids=[2])
        self.assertEqual(sample([2, 3], [-1.0, -1.5], st).token, 2)

    def test_repetition_penalty_prompt_counts_but_presence_does_not(self):
        # presence penalty must NOT apply to prompt tokens (it would flip this to token 2)
        st = SamplerState(SamplingParams(temperature=0.0, presence_penalty=2.0), prompt_ids=[1])
        self.assertEqual(sample([1, 2], [2.5, 1.0], st).token, 1)

    def test_validation(self):
        for bad in (
            dict(temperature=-1),
            dict(top_p=0),
            dict(top_p=1.5),
            dict(min_p=-0.1),
            dict(top_k=-5),
            dict(presence_penalty=3),
            dict(repetition_penalty=0),
        ):
            with self.assertRaises(ValueError, msg=str(bad)):
                SamplingParams(**bad).validate()

    def test_exact_flag(self):
        ids = np.arange(10)
        lg = np.linspace(3, 0, 10)
        self.assertTrue(distribution(ids, lg, SamplerState(SamplingParams(top_k=5)))[2])
        self.assertFalse(distribution(ids, lg, SamplerState(SamplingParams(top_k=0)))[2])
        self.assertTrue(distribution(ids, lg, SamplerState(SamplingParams(temperature=0)))[2])


class TestAgainstFullVocab(unittest.TestCase):
    """The candidate-set sampler must reproduce a full-vocabulary reference
    exactly whenever the kept set is cut inside the candidates."""

    def test_random_trials_top_k_20_with_penalties(self):
        rng = np.random.default_rng(1234)
        V, K = 3000, 128
        worst = 0.0
        trials = 0
        for _ in range(400):
            logits = rng.normal(0, 3.0, V)
            prompt = list(rng.integers(0, V, size=int(rng.integers(0, 50))))
            out = list(rng.integers(0, V, size=int(rng.integers(0, 50))))
            # seed some history from the strong tokens so penalties actually bite
            strong = np.argsort(-logits)[:30]
            out += list(rng.choice(strong, size=int(rng.integers(0, 6))))
            p = SamplingParams(
                temperature=float(rng.choice([0.7, 1.0])),
                top_p=float(rng.choice([0.8, 0.95, 1.0])),
                top_k=20,
                min_p=float(rng.choice([0.0, 0.05])),
                presence_penalty=float(rng.choice([0.0, 1.5])),
                frequency_penalty=float(rng.choice([0.0, 0.3])),
                repetition_penalty=float(rng.choice([1.0, 1.1])),
            )
            st = SamplerState(p, prompt)
            for t in out:
                st.push(t)
            top = np.argsort(-logits)[:K]  # candidates from UNPENALISED logits
            ids, pr, exact = distribution(top, logits[top], st)
            self.assertTrue(exact)
            ref = ref_full_vocab(logits, prompt, out, p)
            got = np.zeros(V)
            got[ids] = pr
            worst = max(worst, float(np.abs(got - ref).max()))
            trials += 1
        self.assertLess(worst, 1e-9, f"worst abs diff {worst} over {trials} trials")


def toy_model(history, V=500, K=64):
    h = hash(tuple(history[-3:])) & 0xFFFFFFFF
    r = np.random.default_rng(h)
    ids = r.choice(V, size=K, replace=False)
    lg = r.normal(0, 2.5, K)
    return ids, lg


class TestSpeculativeEquivalence(unittest.TestCase):
    def run_sequential(self, params, prompt, n):
        st = SamplerState(params, prompt)
        hist = list(prompt)
        out = []
        for _ in range(n):
            ids, lg = toy_model(hist)
            t = sample(ids, lg, st).token
            hist.append(t)
            out.append(t)
        return out

    def run_speculative(self, params, prompt, n, drafter_rng, good_rate):
        st = SamplerState(params, prompt)
        hist = list(prompt)
        out = []
        oracle = self.run_sequential(params, prompt, n)  # only used to fabricate plausible drafts
        while len(out) < n:
            nd = int(drafter_rng.integers(0, 6))
            drafts = []
            for j in range(nd):
                pos = len(out) + j
                if pos < len(oracle) and drafter_rng.random() < good_rate:
                    drafts.append(oracle[pos])
                else:
                    drafts.append(int(drafter_rng.integers(0, 500)))
            cands = []
            ctx = list(hist)
            for j in range(nd + 1):
                cands.append(toy_model(ctx))
                if j < nd:
                    ctx.append(drafts[j])
            emitted = accept_drafts(cands, drafts, st)
            hist.extend(emitted)
            out.extend(emitted)
        return out[:n]

    def test_identical_to_sequential_for_any_drafts(self):
        configs = [
            SamplingParams(temperature=1.0, top_p=0.95, top_k=20, seed=11),
            SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, seed=12),
            SamplingParams(temperature=1.0, min_p=0.05, frequency_penalty=0.4, repetition_penalty=1.1, seed=13),
            SamplingParams(temperature=0.0, seed=14),
        ]
        for params in configs:
            for good_rate in (0.0, 0.5, 1.0):
                prompt = [5, 6, 7]
                seq = self.run_sequential(params, prompt, 80)
                spec = self.run_speculative(params, prompt, 80, np.random.default_rng(99), good_rate)
                self.assertEqual(seq, spec, f"{params} good_rate={good_rate}")

    def test_all_correct_drafts_accept_everything(self):
        params = SamplingParams(temperature=1.0, top_k=20, seed=5)
        prompt = [1, 2, 3]
        seq = self.run_sequential(params, prompt, 6)
        st = SamplerState(params, prompt)
        ctx = list(prompt)
        cands = []
        for j in range(6):
            cands.append(toy_model(ctx))
            if j < 5:
                ctx.append(seq[j])
        out = accept_drafts(cands, seq[:5], st)
        self.assertEqual(out, seq[:6])

    def test_wrong_candidate_count(self):
        with self.assertRaises(ValueError):
            accept_drafts([toy_model([1])], [1, 2], SamplerState(SamplingParams()))


class TestSpeed(unittest.TestCase):
    def test_per_token_cost(self):
        import time

        rng = np.random.default_rng(0)
        ids = rng.choice(248320, size=128, replace=False)
        lg = rng.normal(0, 3, 128)
        st = SamplerState(SamplingParams(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5, seed=1))
        for t in rng.integers(0, 248320, 300):
            st.push(int(t))
        t0 = time.perf_counter()
        n = 2000
        for _ in range(n):
            distribution(ids, lg, st)
        us = (time.perf_counter() - t0) / n * 1e6
        print(f"\n  sampler: {us:.0f} us per position (K=128, 300-token history)")
        self.assertLess(us, 2000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
