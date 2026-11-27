"""Strict data and resumability utilities for Parti Prompts scaling."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from experiments.tts_scaling.utils import (
    append_run_log,
    atomic_write_json,
    atomic_write_jsonl,
    batches_for_rank,
    derive_sample_seed,
    fixed_batches,
    image_path,
    is_valid_png,
    read_jsonl,
    sha256_file,
)


MAX_SAMPLES_PER_PROMPT = 128
N_VALUES = tuple(range(1, MAX_SAMPLES_PER_PROMPT + 1))
PARTI_PROMPT_COUNT = 1632
PARTI_SOURCE_FIELDS = ("Prompt", "Category", "Challenge", "Note")


def load_parti_prompts(
    path: str | Path,
    prompt_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load the published Parti Prompts TSV with strict schema validation.

    The complete source is always validated before an optional prefix is
    selected, so smoke runs cannot hide corruption later in the benchmark.

    Args:
        path: UTF-8 TSV with exactly 1,632 data rows and the canonical header.
        prompt_limit: Optional positive prefix length no greater than 1,632.

    Returns:
        Canonical records with fields ``prompt_id`` (zero-based integer),
        ``benchmark_id``, ``prompt``, ``category``, ``challenge``, and ``note``.

    Raises:
        ValueError: If cardinality, header, row widths, text fields, or the
            optional limit are invalid.
        FileNotFoundError: If ``path`` does not exist.
    """
    source = Path(path)
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(
            handle,
            delimiter="\t",
            quoting=csv.QUOTE_NONE,
            strict=True,
        )
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError(f"{source} is empty") from error
        if tuple(header) != PARTI_SOURCE_FIELDS:
            raise ValueError(
                f"{source} header must be exactly {PARTI_SOURCE_FIELDS}, "
                f"got {tuple(header)}"
            )
        source_rows = list(reader)
    if len(source_rows) != PARTI_PROMPT_COUNT:
        raise ValueError(
            f"{source} must contain exactly {PARTI_PROMPT_COUNT} data rows, "
            f"got {len(source_rows)}"
        )

    records: list[dict[str, Any]] = []
    for prompt_id, row in enumerate(source_rows):
        if len(row) != len(PARTI_SOURCE_FIELDS):
            raise ValueError(
                f"{source} data row {prompt_id + 2} has {len(row)} fields; "
                f"expected {len(PARTI_SOURCE_FIELDS)}"
            )
        prompt, category, challenge, note = (
            value.strip() for value in row
        )
        if not prompt:
            raise ValueError(
                f"{source} data row {prompt_id + 2} has an empty prompt"
            )
        if not category:
            raise ValueError(
                f"{source} data row {prompt_id + 2} has an invalid category"
            )
        if not challenge:
            raise ValueError(
                f"{source} data row {prompt_id + 2} has an invalid challenge"
            )
        records.append(
            {
                "prompt_id": prompt_id,
                "benchmark_id": f"parti-{prompt_id + 1:04d}",
                "prompt": prompt,
                "category": category,
                "challenge": challenge,
                "note": note,
            }
        )
    if prompt_limit is not None:
        if not 1 <= prompt_limit <= PARTI_PROMPT_COUNT:
            raise ValueError(
                f"prompt_limit must be in [1, {PARTI_PROMPT_COUNT}]"
            )
        records = records[:prompt_limit]
    return records


def build_jobs(
    prompts: Sequence[Mapping[str, Any]],
    samples_per_prompt: int,
) -> list[dict[str, int]]:
    """Build canonical prompt-major jobs for up to 128 samples per prompt.

    Args:
        prompts: Benchmark records containing integer ``prompt_id`` values.
        samples_per_prompt: Positive sample count in ``[1, 128]``.

    Returns:
        Jobs sorted by ``(prompt_id, sample_idx)``.

    Raises:
        ValueError: If the sample count is outside the supported range.
    """
    if not 1 <= samples_per_prompt <= MAX_SAMPLES_PER_PROMPT:
        raise ValueError(
            f"samples_per_prompt must be in [1, {MAX_SAMPLES_PER_PROMPT}]"
        )
    return [
        {"prompt_id": int(prompt["prompt_id"]), "sample_idx": sample_idx}
        for prompt in prompts
        for sample_idx in range(samples_per_prompt)
    ]


def rank_shard_path(
    output_dir: str | Path,
    total_jobs: int,
    world_size: int,
    rank: int,
) -> Path:
    """Return a rank-isolated JSONL checkpoint path for one distributed plan.

    Args:
        output_dir: Stage output root.
        total_jobs: Positive global job count.
        world_size: Positive number of distributed ranks.
        rank: Zero-based global rank.

    Returns:
        Path encoding total jobs, world size, and rank.

    Raises:
        ValueError: If the plan values are inconsistent.
    """
    if total_jobs <= 0:
        raise ValueError("total_jobs must be positive")
    if world_size <= 0 or rank < 0 or rank >= world_size:
        raise ValueError("rank/world_size are inconsistent")
    return (
        Path(output_dir)
        / "rank_shards"
        / f"jobs-{total_jobs:09d}-world-{world_size:05d}"
        / f"rank-{rank:05d}.jsonl"
    )


def load_valid_rank_records(
    path: str | Path,
    assigned_jobs: Sequence[Mapping[str, Any]],
    validator: Callable[[Mapping[str, Any]], bool],
    stage_label: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Load reusable records from an interrupted rank shard.

    Malformed records fail loudly; records that are structurally sound but no
    longer pass the stage validator are ignored and recomputed.

    Args:
        path: Rank JSONL checkpoint path.
        assigned_jobs: Jobs assigned to this rank in the current plan.
        validator: Predicate checking stage-specific record completeness.
        stage_label: Human-readable stage name for errors.

    Returns:
        Valid records keyed by ``(prompt_id, sample_idx)``.

    Raises:
        ValueError: If keys are malformed, duplicated, or assigned elsewhere.
    """
    source = Path(path)
    if not source.is_file():
        return {}
    assigned = {
        (int(job["prompt_id"]), int(job["sample_idx"])) for job in assigned_jobs
    }
    records: dict[tuple[int, int], dict[str, Any]] = {}
    for row in read_jsonl(source):
        try:
            key = (int(row["prompt_id"]), int(row["sample_idx"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{stage_label} shard has an invalid key") from error
        if key not in assigned:
            raise ValueError(
                f"{stage_label} shard contains unassigned job {key}: {source}"
            )
        if key in records:
            raise ValueError(
                f"{stage_label} shard contains duplicate job {key}: {source}"
            )
        if validator(row):
            records[key] = dict(row)
    return records


def merge_rank_shards(
    output_dir: str | Path,
    expected_jobs: Sequence[Mapping[str, Any]],
    world_size: int,
    stage_label: str,
) -> list[dict[str, Any]]:
    """Merge rank shards after exact prompt/sample coverage validation.

    Args:
        output_dir: Stage output root containing ``rank_shards``.
        expected_jobs: Canonical global job list.
        world_size: Number of rank files in the current plan.
        stage_label: Human-readable stage name for diagnostics.

    Returns:
        Consolidated records in prompt-major order.

    Raises:
        ValueError: If expected or actual record keys are malformed.
        RuntimeError: If shards are absent or coverage is not exact.
    """
    expected_keys = [
        (int(job["prompt_id"]), int(job["sample_idx"]))
        for job in expected_jobs
    ]
    if not expected_keys or len(expected_keys) != len(set(expected_keys)):
        raise ValueError("expected_jobs must be non-empty with unique keys")
    rows: list[dict[str, Any]] = []
    for rank in range(world_size):
        shard = rank_shard_path(
            output_dir, len(expected_jobs), world_size, rank
        )
        if not shard.is_file():
            raise RuntimeError(f"{stage_label} is missing rank shard: {shard}")
        rows.extend(read_jsonl(shard))
    try:
        actual_keys = [
            (int(row["prompt_id"]), int(row["sample_idx"])) for row in rows
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{stage_label} shard has an invalid key") from error
    if (
        len(actual_keys) != len(expected_keys)
        or len(actual_keys) != len(set(actual_keys))
        or set(actual_keys) != set(expected_keys)
    ):
        raise RuntimeError(
            f"{stage_label} shard coverage is invalid: "
            f"records={len(actual_keys)}/{len(expected_keys)}, "
            f"unique={len(set(actual_keys))}/{len(set(expected_keys))}"
        )
    return sorted(
        rows, key=lambda row: (int(row["prompt_id"]), int(row["sample_idx"]))
    )


def finite_best_of_n_u_statistic(
    rewards: Sequence[float],
    n: int,
) -> float:
    """Compute the Best-of-N U-statistic for finite, potentially signed scores.

    Args:
        rewards: One prompt's non-empty finite metric values.
        n: Sample budget in ``[1, len(rewards)]``.

    Returns:
        Unbiased expected maximum over all size-``n`` subsets.

    Raises:
        ValueError: If rewards are non-finite or ``n`` is invalid.
    """
    ordered = sorted(float(reward) for reward in rewards)
    if not ordered or any(not math.isfinite(reward) for reward in ordered):
        raise ValueError("rewards must be non-empty finite values")
    if not 1 <= n <= len(ordered):
        raise ValueError(f"n must be in [1, {len(ordered)}], got {n}")
    denominator = math.comb(len(ordered), n)
    return sum(
        reward * math.comb(index, n - 1) / denominator
        for index, reward in enumerate(ordered)
        if index >= n - 1
    )


def sha256_directory(path: str | Path) -> str:
    """Hash every regular file in a local model directory canonically.

    Relative POSIX paths, file boundaries, and file contents are included in
    sorted order. File symlink targets and their resolved contents are both
    hashed; directory or dangling symlinks are rejected.

    Args:
        path: Existing local directory containing a staged model asset.

    Returns:
        Lowercase SHA-256 digest for the complete directory tree.

    Raises:
        ValueError: If ``path`` is not a directory, contains an unsupported
            symlink, or has no regular files.
    """
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Not a local directory: {root}")
    entries = sorted(root.rglob("*"))
    unsupported_links = [
        candidate
        for candidate in entries
        if candidate.is_symlink() and not candidate.is_file()
    ]
    if unsupported_links:
        raise ValueError(
            "Local model identity does not permit directory or dangling "
            f"symlinks: {unsupported_links[0]}"
        )
    files = [candidate for candidate in entries if candidate.is_file()]
    if not files:
        raise ValueError(f"Local model directory is empty: {root}")
    digest = hashlib.sha256()
    for candidate in files:
        relative = candidate.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        if candidate.is_symlink():
            link_target = str(candidate.readlink()).encode("utf-8")
            digest.update(b"L")
            digest.update(len(link_target).to_bytes(8, "big"))
            digest.update(link_target)
        else:
            digest.update(b"F")
        with candidate.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


__all__ = [
    "MAX_SAMPLES_PER_PROMPT",
    "N_VALUES",
    "PARTI_PROMPT_COUNT",
    "append_run_log",
    "atomic_write_json",
    "atomic_write_jsonl",
    "batches_for_rank",
    "build_jobs",
    "derive_sample_seed",
    "finite_best_of_n_u_statistic",
    "fixed_batches",
    "image_path",
    "is_valid_png",
    "load_parti_prompts",
    "load_valid_rank_records",
    "merge_rank_shards",
    "rank_shard_path",
    "read_jsonl",
    "sha256_directory",
    "sha256_file",
]
