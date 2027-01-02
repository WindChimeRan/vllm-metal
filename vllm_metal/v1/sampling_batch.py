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


def needs_history(sp: SamplingParams) -> bool:
    return _uses_penalties(sp) or bool(sp.bad_words_token_ids)


def _apply_token_controls(
    logits: mx.array,
    params: Sequence[SamplingParams],
    requests: Sequence[RequestState] | None,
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
        if sp.bad_words_token_ids:
            assert requests is not None
            req = requests[row]
            generated = len(req.token_ids) - req.prompt_len
            for word in sp.bad_words_token_ids:
                n = len(word) - 1
                if not n or (n <= generated and req.token_ids[-n:] == word[:-1]):
                    blocked_rows.append(row)
                    blocked_ids.append(word[-1])
        if sp.logit_bias:
            bias_rows.extend([row] * len(sp.logit_bias))
            bias_ids.extend(sp.logit_bias)
            biases.extend(sp.logit_bias.values())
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


def _apply_penalties(logits: mx.array, requests: Sequence[RequestState]) -> mx.array:
    logits = logits.astype(mx.float32)
    params = [req.sampling_params for req in requests]
    vocab = logits.shape[1]

    def counts(histories: list[list[int]]) -> mx.array:
        width = max(map(len, histories))
        values = mx.zeros((len(histories), vocab + 1), dtype=mx.int32)
        if width:
            ids = mx.array([ids + [vocab] * (width - len(ids)) for ids in histories])
            ids = mx.where((ids >= 0) & (ids < vocab), ids, vocab)
            values = values.at[mx.arange(len(histories))[:, None], ids].add(1)
        return values[:, :vocab]

    output = counts([req.token_ids[req.prompt_len :] for req in requests])
    seen = output > 0
    if any(sp.repetition_penalty != 1 for sp in params):
        prompt = counts([req.token_ids[: req.prompt_len] for req in requests])
        rep = mx.array([sp.repetition_penalty for sp in params], dtype=mx.float32)[
            :, None
        ]
        scale = mx.where(seen | (prompt > 0), rep, 1)
        logits = mx.where(logits > 0, logits / scale, logits * scale)
    frequency = mx.array([sp.frequency_penalty for sp in params], dtype=mx.float32)[
        :, None
    ]
    presence = mx.array([sp.presence_penalty for sp in params], dtype=mx.float32)[
        :, None
    ]
    return logits - frequency * output - presence * seen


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
    ) -> SamplingBatch:
        params = [req.sampling_params for req in requests]
        score = any(sp.num_logprobs is not None for sp in params)
        raw = score and logprobs_mode in ("raw_logprobs", "raw_logits")
        # Preemption can reset generated_tokens while retaining the output history.
        tokens, processed = cls.sample(
            logits_2d,
            params,
            output_lengths=[len(req.token_ids) - req.prompt_len for req in requests],
            next_native_rng_key=next_native_rng_key,
            requests=requests,
            preserve_raw=raw,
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
            logits_2d if raw else processed,
            tokens,
            k,
            logprobs_mode,
            [sp.logprob_token_ids for sp in params],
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
        ids = np.zeros((len(rows), width), dtype=np.int32)
        scores = np.full(ids.shape, -np.inf, dtype=np.float32)
        ranks = np.zeros(len(rows), dtype=np.int32)
        for i, row in enumerate(rows):
            if row is not None:
                n = row.logprobs.shape[1]
                ids[i, :n] = row.logprob_token_ids[0]
                scores[i, :n] = row.logprobs[0]
                ranks[i] = row.sampled_token_ranks[0]
        return LogprobsLists(ids, scores, ranks)

    @staticmethod
    def sample(
        logits: mx.array,
        params: Sequence[SamplingParams],
        *,
        output_lengths: Sequence[int],
        next_native_rng_key: Callable[[], mx.array] | None,
        row_counts: Sequence[int] | None = None,
        requests: Sequence[RequestState] | None = None,
        preserve_raw: bool = False,
    ) -> tuple[mx.array, mx.array]:
        """Draw tokens and expose the distribution used for processed scores."""
        if len(output_lengths) != len(params):
            raise ValueError("expected one output length per request")
        if row_counts is not None and (
            len(row_counts) != len(params) or min(row_counts) <= 0
        ):
            raise ValueError("expected one positive window width per request")
        num_rows = len(params) if row_counts is None else sum(row_counts)
        if logits.ndim != 2 or logits.shape[0] != num_rows:
            raise ValueError("sampling windows must cover the packed logits")

        rows = params
        if row_counts is not None:
            rows = [
                sp
                for sp, width in zip(params, row_counts, strict=True)
                for _ in range(width)
            ]
        if any(
            sp.logit_bias or sp.allowed_token_ids or sp.bad_words_token_ids
            for sp in params
        ):
            logits = _apply_token_controls(logits, rows, requests)
        if any(sp.min_tokens for sp in params):
            mask = min_tokens_mask(zip(params, output_lengths, strict=True), row_counts)
            if mask is not None:
                # The stop kernel aliases its input. Keep raw scores readable.
                logits = mask(logits + 0 if preserve_raw else logits)
        if any(_uses_penalties(sp) for sp in params):
            assert requests is not None
            logits = _apply_penalties(logits, requests)
        if all(sp.temperature < GREEDY_TEMPERATURE_EPS for sp in params):
            return mx.argmax(logits, axis=-1), logits
        row_keys = None
        if any(sp.seed is not None for sp in params):
            row_keys = [
                None
                if sp.seed is None
                else native_sampling_key(sp.seed, length + offset)
                for i, (sp, length) in enumerate(
                    zip(params, output_lengths, strict=True)
                )
                for offset in range(1 if row_counts is None else row_counts[i])
            ]
        needs_engine_key = any(
            sp.seed is None and sp.temperature >= GREEDY_TEMPERATURE_EPS
            for sp in params
        )
        key = None
        if needs_engine_key:
            if next_native_rng_key is None:
                raise ValueError("Unseeded random sampling requires an engine key")
            key = next_native_rng_key()
        return SamplingBatch._random_draw(logits, rows, key, row_keys=row_keys)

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
        row_keys: Sequence[mx.array | None] | None = None,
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

        if (
            not needs_filter
            and not needs_min_p
            and any(sp.num_logprobs is not None for sp in sampling_params_list)
        ):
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
