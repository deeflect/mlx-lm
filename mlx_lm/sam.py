# Copyright © 2026 Apple Inc.

from typing import Dict, Iterable, List, Optional


class SuffixDrafter:
    """
    Draft-free speculative decoding proposer backed by an online suffix
    automaton (SAM-Decoding; Hu et al., 2024).

    Maintains an online suffix automaton over all seen prompt and generated
    tokens and proposes continuations following the most recent earlier
    occurrence of the longest matching suffix.

    Args:
        min_match_len (int): Minimum suffix match length required before
            proposing draft tokens. Shorter matches return an empty draft so
            non-repetitive text avoids wasted verification compute.
            Default: ``2``.
        corpus (Iterable[int], optional): Optional background token ids to
            pre-index (separated from subsequent prompt tokens by a sentinel
            so matches do not cross the boundary).
    """

    _SENTINEL = -1
    _MAX_UPDATE_DEPTH = 16

    def __init__(
        self,
        min_match_len: int = 2,
        corpus: Optional[Iterable[int]] = None,
    ):
        if min_match_len < 1:
            raise ValueError(f"min_match_len must be >= 1, got {min_match_len}.")
        self.min_match_len = min_match_len
        self.reset()
        if corpus is not None:
            self.extend(corpus)
            if self._tokens:
                self._add_token(self._SENTINEL)

    def reset(self) -> None:
        """Clear all indexed tokens and automaton state."""
        self._tokens: List[int] = []
        self._next: List[Dict[int, int]] = [{}]
        self._link: List[int] = [-1]
        self._len: List[int] = [0]
        self._last_pos: List[int] = [-1]
        self._prev_pos: List[int] = [-1]
        self._last_state: int = 0

    def _add_token(self, token: int) -> None:
        pos = len(self._tokens)
        self._tokens.append(token)

        cur = len(self._len)
        self._next.append({})
        self._link.append(0)
        self._len.append(self._len[self._last_state] + 1)
        self._last_pos.append(pos)
        self._prev_pos.append(-1)

        p = self._last_state
        next_map = self._next
        link = self._link
        length = self._len
        while p != -1 and token not in next_map[p]:
            next_map[p][token] = cur
            p = link[p]

        if p != -1:
            q = next_map[p][token]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(length)
                next_map.append(next_map[q].copy())
                link.append(link[q])
                length.append(length[p] + 1)
                self._last_pos.append(self._last_pos[q])
                self._prev_pos.append(self._prev_pos[q])
                while p != -1 and next_map[p].get(token) == q:
                    next_map[p][token] = clone
                    p = link[p]
                link[q] = clone
                link[cur] = clone

        self._last_state = cur

        # Record `pos` as the latest occurrence along the suffix-link chain
        # (bounded depth prevents O(n^2) on pathological repeated tokens).
        last_pos = self._last_pos
        prev_pos = self._prev_pos
        s = link[cur]
        depth = 0
        while s > 0 and depth < self._MAX_UPDATE_DEPTH:
            if last_pos[s] != pos:
                prev_pos[s] = last_pos[s]
                last_pos[s] = pos
            s = link[s]
            depth += 1

    def extend(self, tokens: Iterable[int]) -> None:
        """Append token ids to the suffix automaton."""
        for token in tokens:
            self._add_token(int(token))

    def draft(self, num_tokens: int) -> List[int]:
        """
        Propose up to ``num_tokens`` continuation tokens after the most recent
        earlier occurrence of the longest matching suffix.
        """
        if num_tokens <= 0 or not self._tokens:
            return []

        s = self._link[self._last_state]
        if s <= 0 or self._len[s] < self.min_match_len:
            return []

        cur_pos = len(self._tokens) - 1
        end = self._prev_pos[s] if self._last_pos[s] == cur_pos else self._last_pos[s]
        if end < 0:
            return []

        start = end + 1
        stop = min(start + num_tokens, len(self._tokens))
        out: List[int] = []
        tokens = self._tokens
        sentinel = self._SENTINEL
        for i in range(start, stop):
            tok = tokens[i]
            if tok == sentinel:
                break
            out.append(tok)
        return out
