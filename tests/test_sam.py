# Copyright © 2026 Apple Inc.

import random
import time
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.generate import (
    generate_step,
    setup_arg_parser,
    speculative_generate_step,
)
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache
from mlx_lm.sam import SuffixDrafter


class _TinyAttentionModel(nn.Module):
    """Minimal trimmable-cache model for fast, offline speculative decoding tests."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, vocab_size)
        self.layers = [nn.Identity()]

    def __call__(self, inputs: mx.array, cache=None):
        h = self.embed(inputs)
        if cache is not None:
            k = h[:, None, :, :]
            k, _ = cache[0].update_and_fetch(k, k)
            # Depend causally on all cached keys up to each query position
            t_total = k.shape[2]
            t_q = h.shape[1]
            prefix = mx.cumsum(k[:, 0, :, :], axis=1)
            counts = mx.arange(1, t_total + 1, dtype=h.dtype)[None, :, None]
            h = (prefix / counts)[:, -t_q:, :]
        return self.proj(h)

    def make_cache(self):
        return [KVCache()]


def _brute_longest_earlier_suffix(tokens):
    n = len(tokens)
    for length in range(n - 1, 0, -1):
        suffix = tokens[n - length :]
        for start in range(n - length - 1, -1, -1):
            if tokens[start : start + length] == suffix:
                return length, start + length - 1
    return 0, -1


class TestSuffixDrafter(unittest.TestCase):

    def test_matches_brute_force_on_random_sequences(self):
        rng = random.Random(42)
        for trial in range(80):
            alpha = 1 + (trial % 6)
            seq = [rng.randrange(alpha) for _ in range(rng.randint(2, 100))]
            drafter = SuffixDrafter(min_match_len=1)
            for i, tok in enumerate(seq):
                drafter.extend((tok,))
                prefix = seq[: i + 1]
                exp_len, exp_end = _brute_longest_earlier_suffix(prefix)
                s = drafter._link[drafter._last_state]
                got_len = drafter._len[s] if s > 0 else 0
                self.assertEqual(got_len, exp_len)

                draft = drafter.draft(6)
                if exp_len == 0:
                    self.assertEqual(draft, [])
                else:
                    self.assertGreater(len(draft), 0)
                    # Draft must follow a genuine earlier occurrence of the longest suffix
                    end = (
                        drafter._prev_pos[s]
                        if drafter._last_pos[s] == i
                        else drafter._last_pos[s]
                    )
                    self.assertGreaterEqual(end, exp_len - 1)
                    self.assertLess(end, i)
                    self.assertEqual(
                        prefix[end - exp_len + 1 : end + 1],
                        prefix[i - exp_len + 1 : i + 1],
                    )
                    self.assertEqual(draft, prefix[end + 1 : end + 1 + 6])
                    if exp_len <= drafter._MAX_UPDATE_DEPTH:
                        self.assertEqual(end, exp_end)

    def test_min_match_len_gating_and_validation(self):
        with self.assertRaises(ValueError):
            SuffixDrafter(min_match_len=0)

        drafter = SuffixDrafter(min_match_len=3)
        drafter.extend([1, 2, 3, 4, 9, 1, 2])
        self.assertEqual(drafter.draft(4), [])
        drafter.extend([3])
        self.assertEqual(drafter.draft(4), [4, 9, 1, 2])
        self.assertEqual(drafter.draft(0), [])

        drafter.reset()
        self.assertEqual(drafter.draft(4), [])

    def test_recency_prefers_latest_occurrence(self):
        drafter = SuffixDrafter(min_match_len=2)
        drafter.extend([1, 2, 10, 11, 1, 2, 20, 21, 1, 2])
        self.assertEqual(drafter.draft(2), [20, 21])

    def test_corpus_sentinel_does_not_leak(self):
        drafter = SuffixDrafter(min_match_len=2, corpus=[5, 6, 7, 8])
        drafter.extend([5, 6])
        draft = drafter.draft(8)
        self.assertEqual(draft, [7, 8])
        self.assertNotIn(SuffixDrafter._SENTINEL, draft)

        # Match ending right before sentinel yields empty draft cleanly
        drafter.extend([7, 8])
        self.assertEqual(drafter.draft(4), [])

    def test_repeated_tokens_linear_time(self):
        drafter = SuffixDrafter(min_match_len=1)
        t0 = time.perf_counter()
        drafter.extend([7] * 20_000)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 1.0)
        self.assertEqual(drafter.draft(4), [7])


class _CyclicModel(nn.Module):
    """Deterministic model that emits a repeating token cycle so SAM gets hits."""

    def __init__(self, vocab_size: int = 32, cycle=(1, 2, 3, 4, 5, 6)):
        super().__init__()
        self.vocab_size = vocab_size
        self.cycle = list(cycle)
        self.layers = [nn.Identity()]

    def __call__(self, inputs: mx.array, cache=None):
        bsz, seq = inputs.shape
        if cache is not None:
            dummy = mx.zeros((bsz, 1, seq, 4), dtype=mx.float32)
            cache[0].update_and_fetch(dummy, dummy)
        toks = inputs[0].tolist()
        logits = mx.zeros((bsz, seq, self.vocab_size), dtype=mx.float32)
        for i, tok in enumerate(toks):
            nxt = (
                self.cycle[(self.cycle.index(tok) + 1) % len(self.cycle)]
                if tok in self.cycle
                else self.cycle[0]
            )
            logits = logits.at[0, i, nxt].add(100.0)
        return logits

    def make_cache(self):
        return [KVCache()]


class TestSamSpeculativeGenerateStep(unittest.TestCase):

    def setUp(self):
        mx.random.seed(0)
        self.model = _TinyAttentionModel(vocab_size=32, hidden_size=16)
        mx.eval(self.model.parameters())

    def test_cyclic_model_accepts_drafts_and_matches_generate_step(self):
        model = _CyclicModel()
        prompt = mx.array([1, 2, 3, 4, 5, 6, 1, 2, 3])
        expected = [int(t) for t, _ in generate_step(prompt, model, max_tokens=24)]

        for num_draft in [0, 2, 4, 8]:
            drafter = SuffixDrafter(min_match_len=2)
            got = list(
                speculative_generate_step(
                    prompt, model, drafter, num_draft_tokens=num_draft, max_tokens=24
                )
            )
            self.assertEqual([int(t) for t, _, _ in got], expected)
            if num_draft > 0:
                self.assertGreater(sum(1 for _, _, d in got if d), 0)

    def test_greedy_matches_generate_step_and_accepts_drafts(self):
        # Craft a prompt containing repeated runs so SAM triggers drafts
        prompt = mx.array([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3])
        expected = [int(t) for t, _ in generate_step(prompt, self.model, max_tokens=24)]

        for min_match_len in [1, 2]:
            for num_draft in [0, 3, 8]:
                drafter = SuffixDrafter(min_match_len=min_match_len)
                got = list(
                    speculative_generate_step(
                        prompt,
                        self.model,
                        drafter,
                        num_draft_tokens=num_draft,
                        max_tokens=24,
                    )
                )
                self.assertEqual([int(t) for t, _, _ in got], expected)

    def test_processor_history_matches_generate_step(self):
        def processor(tokens, logits):
            idx = hash(tuple(tokens.tolist())) % logits.shape[-1]
            return logits.at[:, idx].add(1000.0)

        prompt = mx.array([3, 4, 5, 6, 3, 4, 5, 6, 3, 4])
        kwargs = {"max_tokens": 20, "logits_processors": [processor]}
        expected = [int(t) for t, _ in generate_step(prompt, self.model, **kwargs)]

        for min_match_len in [1, 2]:
            for num_draft in [0, 2, 6]:
                drafter = SuffixDrafter(min_match_len=min_match_len)
                gen = speculative_generate_step(
                    prompt,
                    self.model,
                    drafter,
                    num_draft_tokens=num_draft,
                    **kwargs,
                )
                self.assertEqual([int(t) for t, _, _ in gen], expected)

    def test_prompt_cache_reuse_and_early_stop_rewind(self):
        prompt = mx.array([1, 2, 3, 4, 1, 2, 3])
        cache = make_prompt_cache(self.model)
        drafter = SuffixDrafter(min_match_len=1)

        # Stop early after 3 tokens and ensure cache offset matches consumed tokens
        gen = speculative_generate_step(
            prompt,
            self.model,
            drafter,
            num_draft_tokens=6,
            max_tokens=-1,
            prompt_cache=cache,
        )
        emitted = []
        for tok, _, _ in gen:
            emitted.append(int(tok))
            if len(emitted) == 3:
                break
        gen.close()

        # Cache holds all prompt tokens plus emitted[:-1] (the last emitted token
        # has not yet been fed into the model, matching generate_step convention).
        self.assertEqual(cache[0].offset, prompt.size + len(emitted) - 1)

    def test_non_trimmable_cache_raises(self):
        prompt = mx.array([1, 2, 3, 4])
        bad_cache = [ArraysCache(size=2)]
        with self.assertRaises(ValueError):
            next(
                speculative_generate_step(
                    prompt,
                    self.model,
                    SuffixDrafter(),
                    prompt_cache=bad_cache,
                )
            )

    def test_cli_sam_draft_flag(self):
        parser = setup_arg_parser()
        args = parser.parse_args(["--sam-draft", "--num-draft-tokens", "8"])
        self.assertTrue(args.sam_draft)
        self.assertEqual(args.num_draft_tokens, 8)
        self.assertIsNone(args.draft_model)


if __name__ == "__main__":
    unittest.main()
