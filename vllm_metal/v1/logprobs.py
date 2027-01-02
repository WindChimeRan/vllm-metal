# SPDX-License-Identifier: Apache-2.0
"""Vocabulary scoring shared by prompt and generated tokens."""

from collections.abc import Sequence
from math import isqrt

import mlx.core as mx

LOGITS_MODES = ("raw_logits", "processed_logits")


def _top_ids(logits: mx.array, k: int) -> mx.array:
    rows, vocab = logits.shape
    if k == 1:
        return mx.argmax(logits, axis=1, keepdims=True)
    # Only the k blocks with the largest maxima can contribute to top-k.
    # Balance the two sorts (vocab / block and k * block).
    block = isqrt(vocab // k)
    if block == 1:
        return mx.argsort(-logits, axis=1)[:, :k]
    end = vocab // block * block
    maxima = logits[:, :end].reshape(rows, -1, block).max(axis=2)
    starts = mx.argsort(-maxima, axis=1)[:, :k] * block
    ids = (starts[:, :, None] + mx.arange(block, dtype=mx.uint32)).reshape(rows, -1)
    if end < vocab:
        tail = mx.broadcast_to(
            mx.arange(end, vocab, dtype=mx.uint32), (rows, vocab - end)
        )
        ids = mx.concatenate([ids, tail], axis=1)
    values = mx.take_along_axis(logits, ids, axis=1)
    order = mx.argsort(-values, axis=1)[:, :k]
    return mx.take_along_axis(ids, order, axis=1)


def token_scores(
    logits: mx.array,
    targets: mx.array,
    k: int,
    mode: str,
    specific: Sequence[list[int] | None] = (),
) -> tuple[mx.array, mx.array, mx.array]:
    """Return the target, alternatives and inclusive target rank for each row."""
    logits = logits.astype(mx.float32)
    if not 0 <= k <= logits.shape[1]:
        raise ValueError("logprobs must fit the vocabulary")
    ids = targets.astype(mx.int32)[:, None]
    valid = None
    if k:
        ids = mx.concatenate([ids, _top_ids(logits, k).astype(mx.int32)], axis=1)
    if any(specific):
        width = max(k, max(len(row) for row in specific if row))
        if width > k:
            ids = mx.pad(ids, [(0, 0), (0, width - k)])
        rows = [i for i, row in enumerate(specific) if row]
        choices = [row + [0] * (width - len(row)) for row in specific if row]
        ids[mx.array(rows), 1:] = mx.array(choices, dtype=mx.int32)
        lengths = mx.array([len(row) if row else k for row in specific])
        valid = mx.arange(width + 1)[None, :] <= lengths[:, None]

    values = mx.take_along_axis(logits, ids, axis=1)
    ranks = mx.sum(logits >= values[:, :1], axis=1).astype(mx.int32)
    if mode not in LOGITS_MODES:
        peak = mx.max(logits, axis=1, keepdims=True)
        values = (values - peak) - mx.log(
            mx.sum(mx.exp(logits - peak), axis=1, keepdims=True)
        )
    if valid is not None:
        values = mx.where(valid, values, -mx.inf)
    return ids, values, ranks
