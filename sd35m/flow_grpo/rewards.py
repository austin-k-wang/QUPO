"""Reward adapters used by the public SD3.5-M QUPO training configurations."""

from __future__ import annotations

import io
import logging
import os
import pickle
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from PIL import Image


logger = logging.getLogger(__name__)

GENEVAL_OFFICIAL_CATEGORIES = (
    "single_object",
    "two_object",
    "counting",
    "colors",
    "position",
    "color_attr",
)


def deduplicate_distributed_eval_rewards(
    reward_details: Mapping[str, Sequence[float]],
    dataset_indices: Sequence[int],
) -> dict[str, np.ndarray]:
    """Remove samples repeated by distributed evaluation padding.

    Args:
        reward_details: Per-reward arrays, each with shape ``[N]``.
        dataset_indices: Source dataset indices with shape ``[N]``.

    Returns:
        Reward arrays with one value per unique dataset index, preserving each
        index's first occurrence.

    Raises:
        ValueError: If any reward array has a different length from
            ``dataset_indices``.
    """
    indices = np.asarray(dataset_indices)
    _, first_occurrences = np.unique(indices, return_index=True)
    first_occurrences.sort()

    deduplicated = {}
    for key, values in reward_details.items():
        values_array = np.asarray(values)
        if len(values_array) != len(indices):
            raise ValueError(
                f"Reward/index length mismatch for {key}: "
                f"{len(values_array)} != {len(indices)}"
            )
        deduplicated[key] = values_array[first_occurrences]
    return deduplicated


def compute_geneval_overall(
    reward_details: Mapping[str, Sequence[float]],
) -> float:
    """Compute the official GenEval macro-average.

    Args:
        reward_details: Per-image arrays under ``"<category>_accuracy"`` for
            all six official categories. Values outside a category use the
            existing ``-10`` sentinel.

    Returns:
        Equal-weight mean of the six category accuracies.

    Raises:
        ValueError: If a category is absent or has no valid values.
    """
    category_accuracies = []
    for category in GENEVAL_OFFICIAL_CATEGORIES:
        key = f"{category}_accuracy"
        if key not in reward_details:
            raise ValueError(f"Missing GenEval category rewards: {key}")
        values = np.asarray(reward_details[key])
        valid_values = values[values != -10]
        if valid_values.size == 0:
            raise ValueError(f"GenEval category has no valid rewards: {key}")
        category_accuracies.append(float(np.mean(valid_values)))
    return float(np.mean(category_accuracies))


def pickscore_score(device: torch.device) -> Any:
    """Build the local PickScore reward function.

    Args:
        device: Device on which the PickScore model is loaded.

    Returns:
        A callable that maps ``B`` images and prompts to ``B`` scalar rewards.
    """
    from flow_grpo.pickscore_scorer import PickScoreScorer

    scorer = PickScoreScorer(dtype=torch.float32, device=device)

    def _score(
        images: torch.Tensor | np.ndarray,
        prompts: Sequence[str],
        metadata: Any,
    ) -> tuple[Sequence[float], dict[str, Any]]:
        """Score one image batch with PickScore.

        Args:
            images: Image batch shaped ``[B,C,H,W]`` or ``[B,H,W,C]``.
            prompts: Text prompts with length ``B``.
            metadata: Unused prompt metadata retained for the reward API.

        Returns:
            PickScore values with length ``B`` and an empty metadata mapping.
        """
        del metadata
        if isinstance(images, torch.Tensor):
            images = (
                (images * 255)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            images = images.transpose(0, 2, 3, 1)
        pil_images = [Image.fromarray(image) for image in images]
        return scorer(list(prompts), pil_images), {}

    return _score


def ocr_score(device: torch.device) -> Any:
    """Build the local PaddleOCR reward function.

    Args:
        device: Training device retained for reward-factory compatibility.
            PaddleOCR selects its own execution device.

    Returns:
        A callable that maps ``B`` images and prompts to ``B`` OCR rewards.
    """
    from flow_grpo.ocr import OcrScorer

    del device
    scorer = OcrScorer()

    def _score(
        images: torch.Tensor | np.ndarray,
        prompts: Sequence[str],
        metadata: Any,
    ) -> tuple[Sequence[float], dict[str, Any]]:
        """Score one image batch with the training OCR reward.

        Args:
            images: Image batch shaped ``[B,C,H,W]`` or ``[B,H,W,C]``.
            prompts: Text prompts with length ``B``.
            metadata: Unused prompt metadata retained for the reward API.

        Returns:
            OCR rewards with length ``B`` and an empty metadata mapping.
        """
        del metadata
        if isinstance(images, torch.Tensor):
            images = (
                (images * 255)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            images = images.transpose(0, 2, 3, 1)
        return scorer(images, prompts), {}

    return _score


def geneval_score(device: torch.device) -> Any:
    """Build a bounded client for the local GenEval reward service.

    Args:
        device: Training device retained for reward-factory compatibility.

    Returns:
        A callable accepting images shaped ``[B,C,H,W]``, GenEval metadata
        with length ``B``, and an ``only_strict`` flag. It returns aggregate,
        per-image, strict, and per-category rewards.
    """
    import requests
    from requests.adapters import HTTPAdapter, Retry

    del device
    batch_size = 64
    url = os.environ.get("GENEVAL_REWARD_URL", "http://127.0.0.1:18085")
    retry_total = int(os.environ.get("GENEVAL_HTTP_RETRIES", "2"))
    connect_timeout = float(
        os.environ.get("GENEVAL_HTTP_CONNECT_TIMEOUT_SECONDS", "5")
    )
    read_timeout = float(
        os.environ.get("GENEVAL_HTTP_READ_TIMEOUT_SECONDS", "60")
    )
    retries = Retry(
        total=retry_total,
        connect=retry_total,
        read=retry_total,
        status=retry_total,
        other=0,
        backoff_factor=1,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=None,
        raise_on_status=False,
    )

    def _score(
        images: torch.Tensor | np.ndarray,
        prompts: Sequence[str],
        metadatas: Sequence[Mapping[str, Any]],
        only_strict: bool,
    ) -> tuple[
        list[float],
        list[float],
        list[float],
        dict[str, list[float]],
        dict[str, list[float]],
    ]:
        """Submit one image batch to the trusted local GenEval service.

        Args:
            images: Image batch shaped ``[B,C,H,W]`` or ``[B,H,W,C]``.
            prompts: Prompt strings with length ``B``; metadata carries the
                structured GenEval questions, so these strings are unused.
            metadatas: GenEval records with length ``B``.
            only_strict: Whether the server may omit non-strict evaluation.

        Returns:
            Aggregate scores, non-strict rewards, strict rewards, non-strict
            category rewards, and strict category rewards, all aligned to the
            input batch.
        """
        del prompts
        if isinstance(images, torch.Tensor):
            images = (
                (images * 255)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .cpu()
                .numpy()
            )
            images = images.transpose(0, 2, 3, 1)

        split_count = int(np.ceil(len(images) / batch_size))
        image_batches = np.array_split(images, split_count)
        metadata_batches = np.array_split(metadatas, split_count)
        all_scores: list[float] = []
        all_rewards: list[float] = []
        all_strict_rewards: list[float] = []
        grouped_rewards: defaultdict[str, list[float]] = defaultdict(list)
        grouped_strict_rewards: defaultdict[str, list[float]] = defaultdict(list)

        with requests.Session() as session:
            session.mount("http://", HTTPAdapter(max_retries=retries))
            for request_index, (image_batch, metadata_batch) in enumerate(
                zip(image_batches, metadata_batches)
            ):
                jpeg_images = []
                for image in image_batch:
                    buffer = io.BytesIO()
                    Image.fromarray(image).save(buffer, format="JPEG")
                    jpeg_images.append(buffer.getvalue())
                payload = pickle.dumps(
                    {
                        "images": jpeg_images,
                        "meta_datas": list(metadata_batch),
                        "only_strict": only_strict,
                    }
                )
                started_at = time.monotonic()
                rank = os.environ.get("RANK", "unknown")
                logger.info(
                    "GENEVAL_HTTP_START rank=%s request=%s images=%s",
                    rank,
                    request_index,
                    len(image_batch),
                )
                try:
                    response = session.post(
                        url,
                        data=payload,
                        timeout=(connect_timeout, read_timeout),
                    )
                    response.raise_for_status()
                    response_data = pickle.loads(response.content)
                except BaseException:
                    logger.exception(
                        "GENEVAL_HTTP_FAILED rank=%s request=%s "
                        "elapsed_seconds=%.3f",
                        rank,
                        request_index,
                        time.monotonic() - started_at,
                    )
                    raise
                all_scores.extend(response_data["scores"])
                all_rewards.extend(response_data["rewards"])
                all_strict_rewards.extend(response_data["strict_rewards"])
                for key, values in response_data["group_rewards"].items():
                    grouped_rewards[key].extend(values)
                for key, values in response_data[
                    "group_strict_rewards"
                ].items():
                    grouped_strict_rewards[key].extend(values)

        return (
            all_scores,
            all_rewards,
            all_strict_rewards,
            dict(grouped_rewards),
            dict(grouped_strict_rewards),
        )

    return _score


def multi_score(device: torch.device, score_dict: Mapping[str, float]) -> Any:
    """Build a weighted reward function from the public SD3.5-M scorers.

    Args:
        device: Device used by local reward models.
        score_dict: Mapping from ``geneval``, ``pickscore``, or ``ocr`` to its
            scalar combination weight.

    Returns:
        A callable producing a reward-detail mapping whose ``"avg"`` entry has
        one combined scalar reward per input image.

    Raises:
        ValueError: If no reward is configured or an unsupported reward name
            is requested.
    """
    factories = {
        "geneval": geneval_score,
        "ocr": ocr_score,
        "pickscore": pickscore_score,
    }
    if not score_dict:
        raise ValueError("At least one reward must be configured")
    unsupported = sorted(set(score_dict) - set(factories))
    if unsupported:
        raise ValueError(f"Unsupported public reward functions: {unsupported}")
    score_functions = {
        name: factories[name](device) for name in score_dict
    }

    def _score(
        images: torch.Tensor | np.ndarray,
        prompts: Sequence[str],
        metadata: Sequence[Mapping[str, Any]],
        ref_images: Any = None,
        only_strict: bool = True,
    ) -> tuple[dict[str, Sequence[float]], dict[str, Any]]:
        """Compute and combine all configured rewards for one image batch.

        Args:
            images: Image batch shaped ``[B,C,H,W]`` or ``[B,H,W,C]``.
            prompts: Prompt strings with length ``B``.
            metadata: Prompt metadata with length ``B``.
            ref_images: Unused compatibility argument.
            only_strict: Whether GenEval may omit non-strict evaluation.

        Returns:
            Reward details, including weighted ``"avg"`` rewards of shape
            ``[B]``, and an empty auxiliary metadata mapping.
        """
        del ref_images
        total_scores: list[float] = []
        score_details: dict[str, Sequence[float]] = {}
        for score_name, weight in score_dict.items():
            if score_name == "geneval":
                (
                    scores,
                    rewards,
                    strict_rewards,
                    group_rewards,
                    group_strict_rewards,
                ) = score_functions[score_name](
                    images,
                    prompts,
                    metadata,
                    only_strict,
                )
                score_details["accuracy"] = rewards
                score_details["strict_accuracy"] = strict_rewards
                for key, values in group_rewards.items():
                    score_details[f"{key}_accuracy"] = values
                for key, values in group_strict_rewards.items():
                    score_details[f"{key}_strict_accuracy"] = values
            else:
                scores, _ = score_functions[score_name](
                    images,
                    prompts,
                    metadata,
                )
            score_details[score_name] = scores
            weighted_scores = [float(weight) * float(score) for score in scores]
            if not total_scores:
                total_scores = weighted_scores
            else:
                total_scores = [
                    total + weighted
                    for total, weighted in zip(total_scores, weighted_scores)
                ]
        score_details["avg"] = total_scores
        return score_details, {}

    return _score
