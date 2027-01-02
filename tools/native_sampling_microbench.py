# SPDX-License-Identifier: Apache-2.0
"""Compare synchronized MLX greedy and random draws on a Qwen vocabulary."""

from __future__ import annotations

import time

import mlx.core as mx
from vllm.sampling_params import SamplingParams

from vllm_metal.v1.model_runner import RequestState
from vllm_metal.v1.sampling_batch import SamplingBatch

VOCAB_SIZE = 151936
TEMPERATURE = 0.7
TOP_K = 20
TOP_P = 0.95
MIN_P = 0.05
WARMUP_ITERS = 5
TIMED_ITERS = 50


def _time_step(logits: mx.array, params: list[SamplingParams]) -> float:
    requests = [RequestState([0], 1, sp) for sp in params]

    def step() -> None:
        mx.eval(SamplingBatch.from_requests(logits, requests).tokens)
        for req in requests:
            req.token_ids.append(0)

    for _ in range(WARMUP_ITERS):
        step()
    started = time.perf_counter()
    for _ in range(TIMED_ITERS):
        step()
    return (time.perf_counter() - started) / TIMED_ITERS * 1000


def main() -> None:
    sampling_params = SamplingParams(
        temperature=TEMPERATURE, top_k=TOP_K, top_p=TOP_P, min_p=MIN_P
    )
    for batch in (1, 8):
        logits_mx = mx.random.normal((batch, VOCAB_SIZE), key=mx.random.key(0))
        mx.eval(logits_mx)

        greedy_ms = _time_step(logits_mx, [SamplingParams(temperature=0)] * batch)
        native_ms = _time_step(logits_mx, [sampling_params] * batch)
        print(
            f"batch={batch} vocab={VOCAB_SIZE}: "
            f"greedy {greedy_ms:.2f} ms, filtered {native_ms:.2f} ms"
        )


if __name__ == "__main__":
    main()
