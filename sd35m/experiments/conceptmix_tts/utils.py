"""Deterministic utilities for ConceptMix test-time scaling."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


MAX_SAMPLES_PER_PROMPT = 128
N_VALUES = tuple(range(1, MAX_SAMPLES_PER_PROMPT + 1))
CONCEPTMIX_K_VALUES = tuple(range(1, 8))


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read JSON objects from a UTF-8 JSON Lines file.

    Args:
        path: Input JSONL path.

    Returns:
        Parsed dictionaries in source-file order.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Atomically write one JSON document.

    Args:
        path: Destination path whose parent directory may not exist.
        value: JSON-serializable object to write.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def atomic_write_jsonl(
    path: str | Path, rows: Iterable[Mapping[str, Any]]
) -> None:
    """Atomically write mappings as UTF-8 JSON Lines.

    Args:
        path: Destination path whose parent directory may not exist.
        rows: JSON-serializable mappings in final output order.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
            )
    os.replace(temporary, destination)


def append_run_log(path: str | Path, message: str) -> None:
    """Append one timestamped event to a persistent stage log.

    Args:
        path: Log file path.
        message: Human-readable event text without a trailing newline.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} {message}\n")


def conceptmix_file(benchmark_dir: str | Path, k: int) -> Path:
    """Return the fixed ConceptMix sentence-collection file for one difficulty.

    Args:
        benchmark_dir: Directory containing ``300_sentences_k=*.json``.
        k: Nominal ConceptMix difficulty in the inclusive range 1 through 7.

    Returns:
        Path to the corresponding 300-prompt JSON document.

    Raises:
        ValueError: If ``k`` is outside the published benchmark range.
    """
    if k not in CONCEPTMIX_K_VALUES:
        raise ValueError(f"ConceptMix k must be in [1, 7], got {k}")
    return Path(benchmark_dir) / f"300_sentences_k={k}.json"


def sha256_file(path: str | Path) -> str:
    """Compute a file's SHA-256 digest using bounded memory.

    Args:
        path: Input file path.

    Returns:
        Lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def conceptmix_benchmark_sha256(
    benchmark_dir: str | Path, k_values: Sequence[int]
) -> str:
    """Hash the names and contents of the selected ConceptMix source files.

    Args:
        benchmark_dir: Directory containing the fixed prompt JSON documents.
        k_values: Selected nominal difficulty values.

    Returns:
        Canonical SHA-256 digest covering every selected source file.

    Raises:
        ValueError: If no valid difficulty is selected.
        FileNotFoundError: If a selected source file is absent.
    """
    selected = sorted(set(int(k) for k in k_values))
    if not selected:
        raise ValueError("At least one ConceptMix k value is required")
    digest = hashlib.sha256()
    for k in selected:
        path = conceptmix_file(benchmark_dir, k)
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _validated_string_list(
    value: Any, field: str, benchmark_id: str
) -> list[str]:
    """Validate and normalize one ConceptMix string-list field.

    Args:
        value: Candidate JSON value.
        field: Field name used in validation errors.
        benchmark_id: Stable record identifier used in validation errors.

    Returns:
        Whitespace-trimmed strings, retaining empty entries so source positions
        remain auditable.

    Raises:
        ValueError: If the candidate is not a list of strings.
    """
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in value
    ):
        raise ValueError(f"{benchmark_id} has invalid {field}")
    return [item.strip() for item in value]


def load_conceptmix_prompts(
    benchmark_dir: str | Path,
    k_values: Sequence[int] = CONCEPTMIX_K_VALUES,
    prompts_per_k: int | None = None,
) -> list[dict[str, Any]]:
    """Load and validate the fixed 2,100-prompt ConceptMix benchmark.

    Empty question strings are removed exactly as in ConceptMix's official GPT
    grading loop. The published high-difficulty files contain a few records
    whose question counts differ from ``k + 1``; those records are retained and
    expose both the actual question count and the nominal source-file ``k``.

    Args:
        benchmark_dir: Directory containing ``300_sentences_k=1.json`` through
            ``300_sentences_k=7.json``.
        k_values: Difficulties to load. Values are deduplicated and sorted.
        prompts_per_k: Optional positive prefix size per selected difficulty,
            used for balanced smoke runs. ``None`` loads all 300 records.

    Returns:
        Canonically ordered prompt records with stable global ``prompt_id`` and
        ``benchmark_id`` fields.

    Raises:
        ValueError: If selections, source cardinality, indices, or record schema
            are invalid.
        FileNotFoundError: If any selected benchmark file is absent.
    """
    selected = sorted(set(int(k) for k in k_values))
    if not selected:
        raise ValueError("At least one ConceptMix k value is required")
    for k in selected:
        if k not in CONCEPTMIX_K_VALUES:
            raise ValueError(f"ConceptMix k must be in [1, 7], got {k}")
    if prompts_per_k is not None and not 1 <= prompts_per_k <= 300:
        raise ValueError("prompts_per_k must be in [1, 300]")

    prompts: list[dict[str, Any]] = []
    for k in selected:
        path = conceptmix_file(benchmark_dir, k)
        with path.open("r", encoding="utf-8") as handle:
            records = json.load(handle)
        if not isinstance(records, list) or len(records) != 300:
            raise ValueError(
                f"{path} must contain the published 300 prompt records"
            )

        validated: list[dict[str, Any]] = []
        source_indices: set[int] = set()
        for source_position, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(
                    f"{path.name} record {source_position} is not an object"
                )
            required = {"index", "sentence", "categories", "skills", "question"}
            missing = required.difference(record)
            if missing:
                raise ValueError(
                    f"{path.name} record {source_position} is missing fields: "
                    f"{sorted(missing)}"
                )
            source_index = record["index"]
            if (
                isinstance(source_index, bool)
                or not isinstance(source_index, int)
                or not 1 <= source_index <= 300
            ):
                raise ValueError(
                    f"{path.name} record {source_position} has invalid index"
                )
            if source_index in source_indices:
                raise ValueError(
                    f"{path.name} contains duplicate index {source_index}"
                )
            source_indices.add(source_index)
            benchmark_id = f"k{k}-{source_index:03d}"
            if not isinstance(record["sentence"], str):
                raise ValueError(f"{benchmark_id} has a non-string sentence")
            prompt = record["sentence"].strip()
            if not prompt:
                raise ValueError(f"{benchmark_id} has an empty sentence")
            categories = _validated_string_list(
                record["categories"], "categories", benchmark_id
            )
            skills = _validated_string_list(
                record["skills"], "skills", benchmark_id
            )
            raw_questions = _validated_string_list(
                record["question"], "question", benchmark_id
            )
            questions = [question for question in raw_questions if question]
            if not questions:
                raise ValueError(f"{benchmark_id} has no non-empty questions")
            validated.append(
                {
                    "prompt_id": (k - 1) * 300 + source_index - 1,
                    "benchmark_id": benchmark_id,
                    "source_index": source_index,
                    "difficulty_k": k,
                    "prompt": prompt,
                    "categories": categories,
                    "skills": skills,
                    "questions": questions,
                    "question_count": len(questions),
                    "declared_concept_count": len(categories),
                }
            )
        if source_indices != set(range(1, 301)):
            raise ValueError(f"{path.name} indices must be exactly 1 through 300")
        validated.sort(key=lambda row: int(row["source_index"]))
        if prompts_per_k is not None:
            validated = validated[:prompts_per_k]
        prompts.extend(validated)
    return prompts


def derive_sample_seed(global_seed: int, prompt_id: int, sample_idx: int) -> int:
    """Derive a deterministic seed for one ConceptMix prompt/sample pair.

    Args:
        global_seed: User-supplied experiment seed.
        prompt_id: Stable non-negative benchmark prompt identifier.
        sample_idx: Non-negative sample index within the prompt.

    Returns:
        Non-negative 63-bit integer accepted by ``torch.Generator``.
    """
    payload = f"{global_seed}:{prompt_id}:{sample_idx}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63)


def build_jobs(
    prompts: Sequence[Mapping[str, Any]], samples_per_prompt: int
) -> list[dict[str, int]]:
    """Build the canonical prompt-major generation or evaluation job list.

    Args:
        prompts: Benchmark records containing integer ``prompt_id`` values.
        samples_per_prompt: Number of independent samples for every prompt.

    Returns:
        Jobs ordered by ``(prompt_id, sample_idx)``.

    Raises:
        ValueError: If the sample count is outside the supported range.
    """
    if not 1 <= samples_per_prompt <= MAX_SAMPLES_PER_PROMPT:
        raise ValueError(
            "samples_per_prompt must be in "
            f"[1, {MAX_SAMPLES_PER_PROMPT}]"
        )
    return [
        {"prompt_id": int(prompt["prompt_id"]), "sample_idx": sample_idx}
        for prompt in prompts
        for sample_idx in range(samples_per_prompt)
    ]


def fixed_batches(
    jobs: Sequence[Mapping[str, int]], batch_size: int
) -> list[list[dict[str, int]]]:
    """Split canonical jobs into world-size-independent fixed batches.

    Args:
        jobs: Canonically ordered prompt/sample jobs.
        batch_size: Positive per-process generation batch size.

    Returns:
        Consecutive batches, with only the final batch possibly short.

    Raises:
        ValueError: If ``batch_size`` is not positive.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [
        [dict(job) for job in jobs[start : start + batch_size]]
        for start in range(0, len(jobs), batch_size)
    ]


def batches_for_rank(
    batches: Sequence[Sequence[Mapping[str, int]]],
    rank: int,
    world_size: int,
) -> list[list[dict[str, int]]]:
    """Assign complete deterministic batches to one distributed rank.

    Args:
        batches: Globally fixed batches.
        rank: Zero-based global process rank.
        world_size: Positive global process count.

    Returns:
        Batches whose global index is congruent to ``rank`` modulo world size.

    Raises:
        ValueError: If rank and world size are inconsistent.
    """
    if world_size <= 0 or rank < 0 or rank >= world_size:
        raise ValueError("rank/world_size are inconsistent")
    return [
        [dict(job) for job in batch]
        for index, batch in enumerate(batches)
        if index % world_size == rank
    ]


def image_path(
    output_dir: str | Path, prompt_id: int, sample_idx: int
) -> Path:
    """Return the deterministic output path for one generated image.

    Args:
        output_dir: Condition-specific generation root.
        prompt_id: Stable benchmark prompt index.
        sample_idx: Sample index within the prompt.

    Returns:
        Path shaped as ``images/PPPPPP/SSS.png`` beneath ``output_dir``.
    """
    return (
        Path(output_dir)
        / "images"
        / f"{prompt_id:06d}"
        / f"{sample_idx:03d}.png"
    )


def sidecar_path(
    output_dir: str | Path,
    kind: str,
    prompt_id: int,
    sample_idx: int,
) -> Path:
    """Return the deterministic sidecar path for one prompt/sample job.

    Args:
        output_dir: Stage-specific output root.
        kind: Sidecar namespace such as ``generation_records``.
        prompt_id: Stable benchmark prompt index.
        sample_idx: Sample index within the prompt.

    Returns:
        JSON path under ``kind/PPPPPP/SSS.json``.
    """
    return (
        Path(output_dir)
        / kind
        / f"{prompt_id:06d}"
        / f"{sample_idx:03d}.json"
    )


def is_valid_png(
    path: str | Path, expected_size: tuple[int, int] = (512, 512)
) -> bool:
    """Check whether a path is a decodable PNG of the expected dimensions.

    Args:
        path: Candidate image path.
        expected_size: Expected ``(width, height)``.

    Returns:
        ``True`` only for a valid PNG with the requested dimensions.
    """
    try:
        from PIL import Image

        with Image.open(path) as image:
            if image.format != "PNG" or image.size != expected_size:
                return False
            image.verify()
        return True
    except (FileNotFoundError, OSError, ValueError):
        return False


def rank_shard_path(
    output_dir: str | Path,
    total_jobs: int,
    world_size: int,
    rank: int,
) -> Path:
    """Return the isolated manifest-shard path for one distributed rank.

    The total job count and world size are encoded in the directory so shards
    from sample-count extensions or differently sized distributed runs cannot
    be mistaken for the current assignment.

    Args:
        output_dir: Stage-specific output root.
        total_jobs: Positive number of records expected across all ranks.
        world_size: Positive number of distributed ranks in the current run.
        rank: Zero-based global rank in ``[0, world_size)``.

    Returns:
        JSONL path dedicated to the requested rank and distributed job plan.

    Raises:
        ValueError: If the job count, world size, or rank is invalid.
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


def merge_rank_shards(
    output_dir: str | Path,
    expected_jobs: Sequence[Mapping[str, Any]],
    world_size: int,
    stage_label: str,
) -> list[dict[str, Any]]:
    """Load and validate a complete set of distributed manifest shards.

    Only the ``world_size`` known shard files are opened, avoiding recursive
    listings and one-file-per-example reads on high-latency shared storage.
    Coverage is checked exactly by ``(prompt_id, sample_idx)`` before rows are
    returned in canonical prompt-major order.

    Args:
        output_dir: Stage-specific output root containing ``rank_shards``.
        expected_jobs: Complete expected records or minimal job mappings, each
            containing integer ``prompt_id`` and ``sample_idx`` fields.
        world_size: Number of shard files expected from the distributed run.
        stage_label: Human-readable stage name used in diagnostic errors.

    Returns:
        Parsed shard records sorted by ``(prompt_id, sample_idx)``.

    Raises:
        ValueError: If expected jobs, world size, or a shard row is malformed.
        RuntimeError: If a shard is missing or record coverage is incomplete,
            duplicated, or unexpected.
    """
    if not expected_jobs:
        raise ValueError("expected_jobs must not be empty")
    expected_keys = [
        (int(job["prompt_id"]), int(job["sample_idx"]))
        for job in expected_jobs
    ]
    expected_key_set = set(expected_keys)
    if len(expected_keys) != len(expected_key_set):
        raise ValueError("expected_jobs contains duplicate prompt/sample keys")

    rows: list[dict[str, Any]] = []
    for rank in range(world_size):
        path = rank_shard_path(
            output_dir,
            total_jobs=len(expected_jobs),
            world_size=world_size,
            rank=rank,
        )
        if not path.is_file():
            raise RuntimeError(
                f"{stage_label} is missing rank shard {rank}/{world_size}: "
                f"{path}"
            )
        rows.extend(read_jsonl(path))

    try:
        actual_keys = [
            (int(row["prompt_id"]), int(row["sample_idx"])) for row in rows
        ]
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"{stage_label} rank shard contains an invalid record key"
        ) from error
    actual_key_set = set(actual_keys)
    if (
        len(rows) != len(expected_keys)
        or len(actual_keys) != len(actual_key_set)
        or actual_key_set != expected_key_set
    ):
        raise RuntimeError(
            f"{stage_label} shard coverage is invalid: "
            f"records={len(rows)}/{len(expected_keys)}, "
            f"unique={len(actual_key_set)}/{len(expected_key_set)}, "
            f"missing={len(expected_key_set - actual_key_set)}, "
            f"unexpected={len(actual_key_set - expected_key_set)}"
        )
    return sorted(
        rows, key=lambda row: (int(row["prompt_id"]), int(row["sample_idx"]))
    )


def iter_sidecars(root: str | Path, kind: str) -> Iterator[dict[str, Any]]:
    """Yield parsed sidecars in deterministic path order.

    Args:
        root: Stage output root.
        kind: Sidecar namespace beneath ``root``.

    Yields:
        Parsed JSON objects ordered by sidecar path.
    """
    for path in sorted((Path(root) / kind).glob("*/*.json")):
        with path.open("r", encoding="utf-8") as handle:
            yield json.load(handle)


def geometric_mean(values: Sequence[float]) -> float:
    """Compute a geometric mean with explicit zero behavior.

    Args:
        values: Non-empty sequence of finite probabilities in ``[0, 1]``.

    Returns:
        Geometric mean, or zero when at least one input is zero.

    Raises:
        ValueError: If values are empty, non-finite, or outside ``[0, 1]``.
    """
    normalized = [float(value) for value in values]
    if not normalized:
        raise ValueError("geometric_mean requires at least one value")
    if any(
        not math.isfinite(value) or not 0.0 <= value <= 1.0
        for value in normalized
    ):
        raise ValueError("geometric_mean values must be finite and in [0, 1]")
    if any(value == 0.0 for value in normalized):
        return 0.0
    return math.exp(
        sum(math.log(value) for value in normalized) / len(normalized)
    )


def best_of_n_u_statistic(rewards: Sequence[float], n: int) -> float:
    """Estimate expected Best-of-N from all observed IID rewards.

    For ``G`` observed rewards, this is the unbiased U-statistic obtained by
    averaging the maximum over every size-``n`` subset.

    Args:
        rewards: One prompt's finite rewards, each in ``[0, 1]``.
        n: Requested sample budget satisfying ``1 <= n <= G``.

    Returns:
        Expected Best-of-N U-statistic for the prompt.

    Raises:
        ValueError: If rewards are invalid or ``n`` is outside ``[1, G]``.
    """
    ordered = sorted(float(reward) for reward in rewards)
    sample_count = len(ordered)
    if not ordered or any(
        not math.isfinite(reward) or not 0.0 <= reward <= 1.0
        for reward in ordered
    ):
        raise ValueError("rewards must be finite values in [0, 1]")
    if n < 1 or n > sample_count:
        raise ValueError(f"n must be in [1, {sample_count}], got {n}")
    denominator = math.comb(sample_count, n)
    return sum(
        reward * math.comb(index, n - 1) / denominator
        for index, reward in enumerate(ordered)
        if index >= n - 1
    )
