# SPDX-License-Identifier: Apache-2.0
"""Token selection and scoring for MLX generation."""

import mlx.core as mx
import numpy as np
import pytest
import torch
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from tests.stub_runner import make_stub_runner
from vllm_metal.v1 import sampling_batch
from vllm_metal.v1.model_runner import (
    RequestState,
    _ExecutionBatch,
)
from vllm_metal.v1.sampling_batch import (
    SamplingBatch,
    sample_decode_tokens,
    sample_from_logits,
)


@pytest.mark.parametrize(
    "options,expected",
    [
        ({"temperature": 0.5}, [4, 2, 0]),
        ({"temperature": 1, "top_k": 2}, [2, 1, -torch.inf]),
        ({"temperature": 1, "top_p": 0.6}, [2, -torch.inf, -torch.inf]),
        ({"temperature": 2, "min_p": 0.5}, [1, 0.5, -torch.inf]),
    ],
    ids=["temperature", "top-k", "top-p", "min-p-after-temperature"],
)
def test_sampling_returns_filtered_scores(options, expected) -> None:
    params = SamplingParams(logprob_token_ids=[0, 1, 2], **options)
    result = sample_from_logits(
        mx.array([[2.0, 1.0, 0.0]]),
        [RequestState([1], 1, params)],
        logprobs_mode="processed_logits",
        next_native_rng_key=lambda: mx.random.key(7),
    )
    assert result.logprobs is not None
    assert result.logprobs.logprobs[0, 1:].tolist() == expected
    assert expected[result.token_ids[0]] != -torch.inf


class TestSampling:
    def test_empty_prefill_batch_skips_sampling(self) -> None:
        result = sampling_batch.sample_prefill_tokens(
            mx.zeros((1, 0, 4)),
            [],
            cu_seqlens=[0],
            num_decode=0,
        )

        assert result.token_ids == []
        assert result.logprobs is None

    @pytest.mark.parametrize("has_final", [False, True])
    def test_intermediate_prefill_does_not_advance_rng(self, has_final) -> None:
        final = RequestState([2, 3], 2, SamplingParams(temperature=0.7, top_k=1))
        requests = [None, final if has_final else None]
        runner = make_stub_runner()

        result = sampling_batch.sample_prefill_tokens(
            10.0 * mx.eye(4)[None],
            requests,
            cu_seqlens=[0, 2, 4],
            num_decode=0,
            next_native_rng_key=runner._next_native_sample_key,
        )

        assert result.token_ids == [0, 3 if has_final else 0]
        assert result.logprobs is None
        assert runner._native_sampling_step == int(has_final)

    @pytest.mark.parametrize("selective_logits", [False, True])
    @pytest.mark.parametrize("logprobs_mode", ["raw_logprobs", "processed_logprobs"])
    def test_mixed_prefill_samples_only_completed_chunks(
        self, selective_logits: bool, logprobs_mode: str
    ) -> None:
        def request(tokens, seed):
            params = SamplingParams(
                temperature=0.8,
                seed=seed,
                logprobs=2,
                presence_penalty=0.5,
                repetition_penalty=1.2,
            )
            return RequestState(tokens, 2, params)

        first = request([2, 3], 8)
        resumed = request([0, 1, 2, 3], 10)
        requests = [None, first, None, resumed, None]
        rows = mx.random.normal((12, 8), key=mx.random.key(7))
        boundaries = [0, 2, 4, 6, 8, 10, 12]
        if selective_logits:
            rows = mx.take(rows, mx.array([0, 1, 3, 5, 7, 9, 11]), axis=0)
            boundaries = [0, 2, 3, 4, 5, 6, 7]

        result = sampling_batch.sample_prefill_tokens(
            rows[None],
            requests,
            cu_seqlens=boundaries,
            num_decode=1,
            logprobs_mode=logprobs_mode,
        )

        assert result.logprobs is not None
        for i in (0, 2, 4):
            assert result.token_ids[i] == 0
            assert np.isneginf(result.logprobs.logprobs[i]).all()
        for i, request in [(1, first), (3, resumed)]:
            end = boundaries[i + 2]
            reference = sample_from_logits(
                rows[end - 1 : end], [request], logprobs_mode=logprobs_mode
            )
            assert result.token_ids[i] == reference.token_ids[0]
            assert reference.logprobs is not None
            np.testing.assert_array_equal(
                result.logprobs.logprob_token_ids[i],
                reference.logprobs.logprob_token_ids[0],
            )
            np.testing.assert_allclose(
                result.logprobs.logprobs[i], reference.logprobs.logprobs[0]
            )
            assert (
                result.logprobs.sampled_token_ranks[i]
                == reference.logprobs.sampled_token_ranks[0]
            )

    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16, mx.float32])
    def test_min_tokens_masks_only_pending_rows_in_place(self, dtype) -> None:
        # The second request's grammar permits only stops on its first row.
        params = [
            SamplingParams(temperature=0, min_tokens=2, stop_token_ids=[0, 1]),
            SamplingParams(
                temperature=0,
                min_tokens=4,
                stop_token_ids=[1, 2],
                structured_outputs=StructuredOutputsParams(regex="a*"),
            ),
        ]
        logits = mx.array(
            [[5, 4, 1], [5, 4, 1], [-mx.inf, 2, 3], [1, 2, 3]], dtype=dtype
        )
        tokens, _ = SamplingBatch.sample(
            logits,
            params,
            next_native_rng_key=None,
            output_lengths=[1, 1],
            row_counts=[2, 2],
        )
        assert tokens.tolist() == [2, 0, 2, 0]
        assert logits.tolist() == [
            [-mx.inf, -mx.inf, 1],
            [5, 4, 1],
            [-mx.inf, 2, 3],
            [1, -mx.inf, -mx.inf],
        ]

    def test_logit_bias_changes_greedy_token_for_its_row_only(self) -> None:
        logits = mx.array([[10.0, 1.0, 5.0, 1.0]] * 2, dtype=mx.float32)
        requests = [
            RequestState([1], 1, SamplingParams(temperature=0, logit_bias={2: 6.0})),
            RequestState([1], 1, SamplingParams(temperature=0)),
        ]
        result = sample_from_logits(logits, requests)
        assert result.token_ids == [2, 0]

    def test_min_tokens_blocks_stop_tokens_until_reached(self) -> None:
        sp = SamplingParams(temperature=0.0, min_tokens=2, stop_token_ids=[0])

        def sample(output_token_ids: list[int]) -> int:
            logits = mx.array([[10.0, 1.0, 5.0, 1.0]], dtype=mx.float32)
            state = RequestState([1, *output_token_ids], 1, sp)
            return sample_decode_tokens(logits[None], [("r", state)]).token_ids[0]

        assert sample([]) == 2
        assert sample([2]) == 2
        assert sample([2, 2]) == 0

    @pytest.mark.parametrize(
        "mode,score", [("raw_logits", 4.0), ("processed_logits", -torch.inf)]
    )
    def test_min_tokens_masks_only_processed_stop_scores(self, mode, score) -> None:
        params = SamplingParams(
            temperature=0, min_tokens=1, stop_token_ids=[0], logprob_token_ids=[0]
        )
        result = sample_from_logits(
            mx.array([[4.0, 1.0]]),
            [RequestState([1], 1, params)],
            logprobs_mode=mode,
        )
        assert result.token_ids == [1]
        assert result.logprobs is not None
        assert result.logprobs.logprobs.tolist() == [[1.0, score]]

    def test_allowed_token_ids_only_constrain_the_requesting_row(self) -> None:
        logits = mx.array(
            [[10.0, 1.0, 5.0, 1.0], [1.0, 10.0, 1.0, 1.0]], dtype=mx.float32
        )
        requests = [
            RequestState(
                [1, 2], 2, SamplingParams(temperature=0, allowed_token_ids=[2, 3])
            ),
            RequestState([3, 0], 2, SamplingParams(temperature=0)),
        ]
        result = sample_from_logits(logits, requests)
        assert result.token_ids == [2, 1]

    def test_min_p_narrows_candidates_before_top_p(self) -> None:
        params = SamplingParams(
            temperature=1, top_p=0.55, min_p=0.25, logprob_token_ids=[0, 1, 2], seed=7
        )
        result = sample_from_logits(
            mx.log(mx.array([[0.5, 0.4, 0.1]])),
            [RequestState([0], 1, params)],
            logprobs_mode="processed_logits",
        )
        assert result.token_ids == [0]
        assert np.isneginf(result.logprobs.logprobs[0, 2:]).all()

    def test_bad_words_match_generated_suffix_only(self) -> None:
        sp = SamplingParams(temperature=0)
        sp._bad_words_token_ids = [[0], [1, 2]]
        result = sample_from_logits(
            mx.array([[4.0, 1.0, 3.0]] * 2),
            [RequestState([1], 1, sp), RequestState([1, 1], 1, sp)],
        )
        assert result.token_ids == [2, 1]

    def test_processed_logits_compose_constraints_before_penalties(self) -> None:
        params = SamplingParams(
            temperature=0.5,
            seed=3,
            allowed_token_ids=[0, 1, 2, 3],
            logit_bias={0: 2.0},
            repetition_penalty=2,
            presence_penalty=0.5,
            frequency_penalty=0.25,
            min_tokens=3,
            stop_token_ids=[3],
            logprob_token_ids=list(range(5)),
        )
        result = sample_from_logits(
            mx.array([[2.0, -2.0, 1.0, 7.0, 8.0]]),
            [RequestState([0, 1, 1], 1, params)],
            logprobs_mode="processed_logits",
        )
        assert result.logprobs.logprobs[0, 1:].tolist() == [
            4.0,
            -10.0,
            2.0,
            -np.inf,
            -np.inf,
        ]

    @pytest.mark.parametrize(
        "mode", ["raw_logprobs", "processed_logprobs", "raw_logits", "processed_logits"]
    )
    @pytest.mark.parametrize("specific", [False, True], ids=["topk", "specific_ids"])
    def test_full_vocab_scores_in_a_mixed_batch(
        self, mode: str, specific: bool
    ) -> None:
        # Token 0 wins on raw logits but is disallowed in row 0.
        logits = mx.array([[4.0, 1.0, 3.0, 2.0], [0.0, 3.0, 2.0, 1.0]])
        other = (
            SamplingParams(temperature=0, logprob_token_ids=[3, 0])
            if specific
            else SamplingParams(temperature=0, logprobs=2)
        )
        full = SamplingParams(temperature=0, logprobs=-1, allowed_token_ids=[1, 2, 3])
        result = sample_from_logits(
            logits,
            [RequestState([1], 1, full), RequestState([1], 1, other)],
            logprobs_mode=mode,
        )

        assert result.token_ids == [2, 1]
        rows = result.logprobs
        assert rows is not None
        expected = torch.tensor([4.0, 1.0, 3.0, 2.0])
        if mode.startswith("processed"):
            expected[0] = -torch.inf
        if mode.endswith("logprobs"):
            expected = expected.log_softmax(dim=0)
        ids = [2, *expected.argsort(descending=True).tolist()]
        assert rows.logprob_token_ids[0].tolist() == ids
        np.testing.assert_allclose(rows.logprobs[0], expected[ids].numpy(), atol=1e-6)
        assert rows.sampled_token_ranks[0] == ids[1:].index(2) + 1
        expected_other = [1, 3, 0] if specific else [1, 1, 2]
        assert rows.logprob_token_ids[1, :3].tolist() == expected_other
        if specific:
            assert np.isneginf(rows.logprobs[1, 3:]).all()

    def test_target_only_scores_rank_ties_inclusively(self) -> None:
        # Subtracting 100 in FP32 would round token 2 into the tie.
        sp = SamplingParams(temperature=0, logprobs=0, allowed_token_ids=[1])
        result = sample_from_logits(
            mx.array([[100.0, 1.0000001, 1.0, 1.0000001]]), [RequestState([1], 1, sp)]
        )
        assert result.logprobs.sampled_token_ranks.tolist() == [3]
        assert result.logprobs.logprobs.shape == (1, 1)

    @pytest.mark.parametrize("specific_row", [0, 1])
    def test_mixed_specific_and_topk_logprobs_preserve_each_row(
        self, specific_row: int
    ) -> None:
        raw_logits = [[0.0, 1.0, 4.0, 2.0], [5.0, 1.0, 3.0, 2.0]]
        logits = mx.array(raw_logits, dtype=mx.float32)
        specific_params = SamplingParams(
            temperature=0.0, logprobs=2, logprob_token_ids=[0, 3]
        )
        topk_params = SamplingParams(temperature=0.0, logprobs=2)
        sampling_params = [
            specific_params if row == specific_row else topk_params for row in range(2)
        ]
        result = sample_from_logits(
            logits, [RequestState([1], 1, sp) for sp in sampling_params]
        )
        topk_ids = [[2, 3], [0, 2]]
        assert result.token_ids == [2, 0]
        assert result.logprobs is not None
        expected_ids = []
        for row, sampled_token_id in enumerate(result.token_ids):
            requested_ids = [0, 3] if row == specific_row else topk_ids[row]
            expected_ids.append([sampled_token_id, *requested_ids])
        assert result.logprobs.logprob_token_ids.tolist() == expected_ids
        expected = torch.log_softmax(
            torch.tensor([[0.0, 1.0, 4.0, 2.0], [5.0, 1.0, 3.0, 2.0]]),
            dim=1,
        )
        for row, token_ids in enumerate(expected_ids):
            assert result.logprobs.logprobs[row].tolist() == pytest.approx(
                expected[row, token_ids].tolist()
            )
        assert result.logprobs.sampled_token_ranks.tolist() == [1, 1]

    def test_model_runner_output_keeps_logprobs_slot_alignment(self) -> None:
        batch = _ExecutionBatch()
        batch.add_output("intermediate", [])
        for name, k in [("decode", 2), ("prefill", 0)]:
            result = sample_from_logits(
                mx.arange(8, dtype=mx.float32)[None],
                [RequestState([1], 1, SamplingParams(temperature=0, logprobs=k))],
            )
            batch.add_output(name, result.token_ids, result.logprobs)

        rows = batch.to_model_runner_output().logprobs
        assert rows.logprob_token_ids.tolist() == [[0, 0, 0], [7, 7, 6], [7, 0, 0]]
        assert np.isneginf(rows.logprobs[0]).all()
        assert np.isneginf(rows.logprobs[2, 1:]).all()
        assert rows.sampled_token_ranks.tolist() == [0, 1, 1]


@pytest.mark.parametrize(
    "penalty,expected",
    [
        ({"presence_penalty": 1.0}, [0, 1]),
        ({"frequency_penalty": 1.0}, [0, 1]),
        ({"repetition_penalty": 1.2}, [1, 1]),
    ],
)
def test_penalties_distinguish_prompt_from_generated_tokens(penalty, expected) -> None:
    params = SamplingParams(temperature=0, **penalty)
    prompt = RequestState([0, 2], 1, params)
    generated = RequestState([2, 0], 1, params)
    result = sample_decode_tokens(
        mx.array([[[10.0, 9.5, 0.0], [10.0, 9.5, 0.0]]]),
        [("prompt", prompt), ("generated", generated)],
    )
    assert result.token_ids == expected
