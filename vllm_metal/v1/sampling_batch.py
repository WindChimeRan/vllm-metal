# SPDX-License-Identifier: Apache-2.0
"""Sampling consumes its logits rows and returns token IDs with optional scores."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import mlx.core as mx
import numpy as np
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import LogprobsLists

from vllm_metal.metal import get_ops
from vllm_metal.v1.logprobs import token_scores

if TYPE_CHECKING:
    from vllm_metal.v1.model_runner import RequestState

GREEDY_TEMPERATURE_EPS = 1e-5


@dataclass(frozen=True)
class _SamplingResult:
    token_ids: list[int]
    logprobs: LogprobsLists | None = None


LogitsProcessorFn = Callable[[mx.array], mx.array]
_StopSpan = tuple[int, int, bool, frozenset[int]]


# Cache spans without retaining requests or logits.
@lru_cache(maxsize=64)
def _stop_mask(spans: tuple[_StopSpan, ...]) -> LogitsProcessorFn:
    return get_ops().make_stop_token_mask(
        [(row, width, grammar, tuple(ids)) for row, width, grammar, ids in spans]
    )


def mask_token_ids(logits: mx.array, ids: frozenset[int]) -> mx.array:
    """Ban the same IDs on every sampling row before grammar processing."""
    rows = logits.reshape(-1, logits.shape[-1])
    mask = _stop_mask(((0, rows.shape[0], False, ids),))
    return mask(rows).reshape(logits.shape)


def min_tokens_mask(
    requests: Iterable[tuple[SamplingParams, int]],
    row_counts: Sequence[int] | None = None,
) -> LogitsProcessorFn | None:
    """Build an in-place mask for each pending prefix, including any bonus row."""
    spans: list[_StopSpan] = []
    row = 0
    for i, (sp, length) in enumerate(requests):
        width = 1 if row_counts is None else row_counts[i]
        if length < sp.min_tokens and sp.all_stop_token_ids:
            pending = min(width, sp.min_tokens - length)
            spans.append(
                (
                    row,
                    pending,
                    sp.structured_outputs is not None,
                    frozenset(sp.all_stop_token_ids),
                )
            )
        row += width
    return _stop_mask(tuple(spans)) if spans else None


def _uses_penalties(sp: SamplingParams) -> bool:
    return (
        sp.repetition_penalty != 1
        or sp.frequency_penalty != 0
        or sp.presence_penalty != 0
    )


_Drafts = Sequence[tuple[int, ...]]


def _apply_token_controls(
    logits: mx.array,
    params: Sequence[SamplingParams],
    requests: Sequence[RequestState],
    drafts: _Drafts | None,
) -> mx.array:
    allowed_rows: list[int] = []
    allowed_ids: list[int] = []
    blocked_rows: list[int] = []
    blocked_ids: list[int] = []
    bias_rows: list[int] = []
    bias_ids: list[int] = []
    biases: list[float] = []
    for row, sp in enumerate(params):
        if sp.allowed_token_ids:
            allowed_rows.extend([row] * len(sp.allowed_token_ids))
            allowed_ids.extend(sp.allowed_token_ids)
        if sp.logit_bias:
            bias_rows.extend([row] * len(sp.logit_bias))
            bias_ids.extend(sp.logit_bias)
            biases.extend(sp.logit_bias.values())
    first = 0
    for i, req in enumerate(requests):
        draft = () if drafts is None else drafts[i]
        words = req.sampling_params.bad_words_token_ids
        if words:
            # Only this suffix can start a word that ends inside the window.
            keep = max(map(len, words)) - 1
            tail = req.token_ids[max(req.prompt_len, len(req.token_ids) - keep) :]
            for offset in range(len(draft) + 1):
                if offset:
                    tail.append(draft[offset - 1])
                for word in words:
                    n = len(word) - 1
                    if not n or tail[-n:] == word[:-1]:
                        blocked_rows.append(first + offset)
                        blocked_ids.append(word[-1])
        first += len(draft) + 1
    if allowed_ids or blocked_ids:
        blocked = mx.broadcast_to(
            mx.array([bool(sp.allowed_token_ids) for sp in params])[:, None],
            logits.shape,
        )
        if allowed_ids:
            blocked[mx.array(allowed_rows), mx.array(allowed_ids)] = False
        if blocked_ids:
            blocked[mx.array(blocked_rows), mx.array(blocked_ids)] = True
        logits = mx.where(blocked, -mx.inf, logits)
    if biases:
        logits = (
            logits.astype(mx.float32)
            .at[mx.array(bias_rows), mx.array(bias_ids)]
            .add(mx.array(biases, dtype=mx.float32))
        )
    return logits


def _penalty_history(req: RequestState, vocab: int) -> mx.array:
    """Cache prompt membership in bit zero and output counts in the upper bits."""
    if req.penalty_history is None:
        history = mx.zeros(vocab, dtype=mx.int32)
        cursor = req.prompt_len
        if req.sampling_params.repetition_penalty != 1 and cursor:
            prompt = np.asarray(req.token_ids[:cursor], dtype=np.int32)
            # Multimodal placeholders need not be vocabulary IDs.
            ids = mx.array(prompt[(prompt >= 0) & (prompt < vocab)])
            history = history.at[ids].maximum(1)
    else:
        cursor, history = req.penalty_history
    if cursor < len(req.token_ids):
        history = history.at[mx.array(req.token_ids[cursor:])].add(2)
    req.penalty_history = len(req.token_ids), history
    return history


def _apply_penalties(
    logits: mx.array, requests: Sequence[RequestState], drafts: _Drafts | None
) -> mx.array:
    windows = []
    for i, req in enumerate(requests):
        sp = req.sampling_params
        history = (
            _penalty_history(req, logits.shape[1]) if _uses_penalties(sp) else None
        )
        windows.append(
            (
                history,
                sp.repetition_penalty,
                sp.frequency_penalty,
                sp.presence_penalty,
                () if drafts is None else drafts[i],
            )
        )
    return get_ops().sampling_penalties(logits, windows)


@dataclass(frozen=True)
class SamplingBatch:
    """A lazy token draw and the optional scores that travel with it."""

    tokens: mx.array
    scores: tuple[mx.array, mx.array, mx.array] | None = None

    @classmethod
    def from_requests(
        cls,
        logits_2d: mx.array,
        requests: Sequence[RequestState],
        *,
        next_native_rng_key: Callable[[], mx.array] | None = None,
        logprobs_mode: str = "raw_logprobs",
        drafts: _Drafts | None = None,
    ) -> SamplingBatch:
        params = [req.sampling_params for req in requests]
        widths = None if drafts is None else [len(draft) + 1 for draft in drafts]
        rows = (
            params
            if widths is None
            else [
                sp
                for sp, width in zip(params, widths, strict=True)
                for _ in range(width)
            ]
        )
        if logits_2d.ndim != 2 or logits_2d.shape[0] != len(rows):
            raise ValueError("sampling windows must cover the packed logits")

        score = any(sp.num_logprobs is not None for sp in params)
        raw = score and logprobs_mode in ("raw_logprobs", "raw_logits")
        logits = logits_2d
        if any(
            sp.logit_bias or sp.allowed_token_ids or sp.bad_words_token_ids
            for sp in params
        ):
            logits = _apply_token_controls(logits, rows, requests, drafts)
        if any(sp.min_tokens for sp in params):
            mask = min_tokens_mask(
                (
                    (req.sampling_params, len(req.token_ids) - req.prompt_len)
                    for req in requests
                ),
                widths,
            )
            if mask is not None:
                # Only the stop kernel aliases its input.
                logits = mask(logits + 0 if raw and logits is logits_2d else logits)
        if any(_uses_penalties(sp) for sp in params):
            logits = _apply_penalties(logits, requests, drafts)

        if all(sp.temperature < GREEDY_TEMPERATURE_EPS for sp in params):
            tokens = mx.argmax(logits, axis=-1)
        else:
            row_keys = None
            if any(sp.seed is not None for sp in params):
                # Preemption can reset generated_tokens while retaining the output.
                row_keys = [
                    None
                    if req.sampling_params.seed is None
                    else native_sampling_key(
                        req.sampling_params.seed,
                        len(req.token_ids) - req.prompt_len + offset,
                    )
                    for i, req in enumerate(requests)
                    for offset in range(1 if widths is None else widths[i])
                ]
            key = None
            if any(
                sp.seed is None and sp.temperature >= GREEDY_TEMPERATURE_EPS
                for sp in params
            ):
                if next_native_rng_key is None:
                    raise ValueError("Unseeded random sampling requires an engine key")
                key = next_native_rng_key()
            tokens, logits = cls._random_draw(
                logits, rows, key, row_keys=row_keys, processed_scores=score and not raw
            )

        if not score:
            return cls(tokens)
        k = max(
            (
                logits_2d.shape[1] if sp.logprobs == -1 else sp.logprobs
                for sp in params
                if sp.logprobs is not None and not sp.logprob_token_ids
            ),
            default=0,
        )
        scores = token_scores(
            logits_2d if raw else logits,
            tokens,
            k,
            logprobs_mode,
            [sp.logprob_token_ids for sp in rows],
        )
        return cls(tokens, scores)

    def resolve(self) -> _SamplingResult:
        if self.scores is None:
            return _SamplingResult(self.tokens.tolist())
        ids, values, ranks = self.scores
        mx.eval(self.tokens, ids, values, ranks)
        return _SamplingResult(
            self.tokens.tolist(),
            LogprobsLists(np.array(ids), np.array(values), np.array(ranks)),
        )

    @staticmethod
    def merge_logprobs_rows(
        rows: Sequence[LogprobsLists | None],
    ) -> LogprobsLists | None:
        """Merge per-request sample logprobs from sampling calls."""
        width = max(
            (row.logprobs.shape[1] for row in rows if row is not None), default=0
        )
        if not width:
            return None
        height = sum(1 if row is None else len(row.logprobs) for row in rows)
        ids = np.zeros((height, width), dtype=np.int32)
        scores = np.full(ids.shape, -np.inf, dtype=np.float32)
        ranks = np.zeros(height, dtype=np.int32)
        starts = []
        start = 0
        for row in rows:
            starts.append(start)
            if row is None:
                start += 1
                continue
            size, n = row.logprobs.shape
            end = start + size
            ids[start:end, :n] = row.logprob_token_ids
            scores[start:end, :n] = row.logprobs
            ranks[start:end] = row.sampled_token_ranks
            start = end
        return LogprobsLists(
            ids, scores, ranks, starts if height != len(rows) else None
        )

    @staticmethod
    def _apply_min_p_mask(
        scaled_logits: mx.array,
        min_p: Sequence[float],
    ) -> mx.array:
        """Apply min-p in log space after temperature scaling."""
        max_logits = mx.max(scaled_logits, axis=-1, keepdims=True)
        min_p_values = mx.array(min_p, dtype=mx.float32)[:, None]
        threshold = max_logits + mx.log(min_p_values)
        return mx.where(
            (min_p_values > 0) & (scaled_logits < threshold), -mx.inf, scaled_logits
        )

    @staticmethod
    def _filter_candidate_logits(
        logits: mx.array,
        top_k: Sequence[int],
        top_p: Sequence[float],
        min_p: Sequence[float],
        temperatures: Sequence[float] | None = None,
    ) -> mx.array:
        """Return filtered FP32 logits in vocabulary order."""
        temps = temperatures if temperatures is not None else [1.0] * len(top_k)
        return get_ops().sampling_filter(
            logits,
            mx.array(temps, dtype=mx.float32),
            mx.array(top_k, dtype=mx.int32),
            mx.array(top_p, dtype=mx.float32),
            mx.array(min_p, dtype=mx.float32),
        )

    @classmethod
    def _random_draw(
        cls,
        logits_2d: mx.array,
        sampling_params_list: Sequence[SamplingParams],
        key: mx.array | None,
        *,
        row_keys: Sequence[mx.array | None] | None,
        processed_scores: bool,
    ) -> tuple[mx.array, mx.array]:
        """Seeded rows use their own key. Other random rows share the batch key."""
        vocab_size = logits_2d.shape[1]
        temperatures: list[float] = []
        top_k: list[int] = []
        top_p: list[float] = []
        min_p: list[float] = []
        for sp in sampling_params_list:
            if sp.temperature < GREEDY_TEMPERATURE_EPS:
                temperatures.append(0.0)
                top_k.append(0)
                top_p.append(1.0)
                min_p.append(0.0)
            else:
                temperatures.append(sp.temperature)
                # A top_k at or above the vocabulary disables top-k; the
                # kernel takes int32, which a larger request value overflows.
                top_k.append(sp.top_k if 0 < sp.top_k < vocab_size else 0)
                top_p.append(sp.top_p)
                min_p.append(sp.min_p)
        fallback_key = key if key is not None else mx.zeros((2,), dtype=mx.uint32)
        row_keys = row_keys if row_keys is not None else [None] * len(temperatures)
        keys = mx.stack([k if k is not None else fallback_key for k in row_keys])
        seeds = keys.view(mx.int64).reshape(-1)
        positions = mx.array(
            [0 if k is not None else i for i, k in enumerate(row_keys)], dtype=mx.int64
        )
        needs_min_p = any(m > 0.0 for m in min_p)
        needs_filter = any(0 < k or p != 1.0 for k, p in zip(top_k, top_p, strict=True))
        if needs_filter:
            values = cls._filter_candidate_logits(
                logits_2d, top_k, top_p, min_p, temperatures=temperatures
            )
            temperatures = [1.0 if t != 0 else 0.0 for t in temperatures]
        elif needs_min_p:
            # Filters consume scaled logits. Preserve zero for the final greedy draw.
            scales = mx.array(
                [t if t != 0 else 1.0 for t in temperatures], dtype=mx.float32
            )
            scaled = logits_2d.astype(mx.float32) / scales[:, None]
            values = cls._apply_min_p_mask(scaled, min_p)
            temperatures = [1.0 if t != 0 else 0.0 for t in temperatures]
        else:
            values = logits_2d.astype(mx.float32)
        tokens = get_ops().gumbel_sample(
            values,
            seeds,
            positions,
            mx.array(temperatures, dtype=mx.float32),
        )

        if processed_scores and not needs_filter and not needs_min_p:
            scales = mx.array([t or 1.0 for t in temperatures], dtype=mx.float32)
            values = values / scales[:, None]
        return tokens, values


def native_sampling_key(
    seed: int, step: int, *, domain: Literal["seed", "engine"] = "seed"
) -> mx.array:
    """Index request seeds by output position and engine seeds by sampling step."""
    digest = hashlib.blake2b(
        f"vllm-metal-{domain}:{int(seed)}:{int(step)}".encode(),
        digest_size=8,
    ).digest()
    return mx.random.key(int.from_bytes(digest, "little"))


def sample_from_logits(
    logits_2d: mx.array,
    requests: Sequence[RequestState],
    *,
    next_native_rng_key: Callable[[], mx.array] | None = None,
    logprobs_mode: str = "raw_logprobs",
) -> _SamplingResult:
    return SamplingBatch.from_requests(
        logits_2d,
        requests,
        next_native_rng_key=next_native_rng_key,
        logprobs_mode=logprobs_mode,
    ).resolve()


def sample_decode_tokens(
    logits: mx.array,
    decode_reqs: list[tuple[str, RequestState]],
    *,
    logprobs_mode: str = "raw_logprobs",
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample the one-row decode prefix of a packed step without drafts."""
    if not decode_reqs:
        return _SamplingResult([])

    return sample_from_logits(
        logits[0, : len(decode_reqs), :],
        [state for _, state in decode_reqs],
        logprobs_mode=logprobs_mode,
        next_native_rng_key=next_native_rng_key,
    )


def sample_prefill_tokens(
    logits: mx.array,
    prefill_states: Sequence[RequestState | None],
    cu_seqlens: list[int],
    num_decode: int,
    *,
    logprobs_mode: str = "raw_logprobs",
    next_native_rng_key: Callable[[], mx.array] | None = None,
) -> _SamplingResult:
    """Sample completed prefills, leaving intermediate chunks (None) untouched."""
    final_indices = []
    final_reqs = []
    for i, state in enumerate(prefill_states):
        if state is not None:
            final_indices.append(i)
            final_reqs.append(state)
    if not final_reqs:
        return _SamplingResult([0] * len(prefill_states))

    last_logits = mx.stack(
        [logits[0, cu_seqlens[num_decode + j + 1] - 1, :] for j in final_indices]
    )
    result = sample_from_logits(
        last_logits,
        final_reqs,
        logprobs_mode=logprobs_mode,
        next_native_rng_key=next_native_rng_key,
    )
    if len(final_reqs) == len(prefill_states):
        return result

    token_ids = [0] * len(prefill_states)
    logprobs_rows: list[LogprobsLists | None] = [None] * len(prefill_states)
    for sampled_index, prefill_index in enumerate(final_indices):
        token_ids[prefill_index] = result.token_ids[sampled_index]
        if result.logprobs is not None:
            logprobs_rows[prefill_index] = result.logprobs.slice_request(
                sampled_index, 1
            )
    return _SamplingResult(token_ids, SamplingBatch.merge_logprobs_rows(logprobs_rows))
