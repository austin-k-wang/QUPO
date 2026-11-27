"""Deterministic utilities for TextInVision OCR test-time scaling."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence


N_VALUES = tuple(range(1, 129))
QUOTED_TARGET = re.compile(r'(?<!\\)"((?:\\.|[^"\\])*)"')


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSON Lines file.

    Args:
        path: Input JSONL path.

    Returns:
        Parsed objects in source-file order.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_write_json(path: str | Path, value: Any) -> None:
    """Atomically write one JSON document.

    Args:
        path: Destination path whose parent directory may not yet exist.
        value: JSON-serializable value.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, destination)


def atomic_write_jsonl(
    path: str | Path, rows: Iterable[Mapping[str, Any]]
) -> None:
    """Atomically write records as UTF-8 JSON Lines.

    Args:
        path: Destination path whose parent directory may not yet exist.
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
    """Append one timestamped event to a persistent run log.

    Args:
        path: Log file path.
        message: Event text without a trailing newline.

    Returns:
        None.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} {message}\n")


def extract_quoted_target(prompt: str) -> str:
    """Extract the benchmark target from one unambiguous quoted prompt span.

    Args:
        prompt: Text-to-image prompt containing exactly one unescaped
            double-quoted target.

    Returns:
        Text inside the quoted span.

    Raises:
        ValueError: If zero or multiple quoted spans are present.
    """
    matches = list(QUOTED_TARGET.finditer(prompt))
    if len(matches) != 1:
        raise ValueError(
            f"expected one quoted target, found {len(matches)}: {prompt!r}"
        )
    return matches[0].group(1)


def load_textinvision_prompts(
    path: str | Path, prompt_limit: int | None = None
) -> list[dict[str, Any]]:
    """Load and validate the fixed TextInVision held-out JSONL benchmark.

    Args:
        path: Benchmark JSONL produced by
            ``scripts/build_textinvision_ocr_subset.py``.
        prompt_limit: Optional positive prefix length for smoke tests.

    Returns:
        Benchmark records with stable zero-based ``prompt_id`` values matching
        source-row order.

    Raises:
        ValueError: If the limit, schema, IDs, prompt targets, or difficulty
            metadata are invalid.
    """
    records = read_jsonl(path)
    if prompt_limit is not None:
        if prompt_limit <= 0:
            raise ValueError("prompt_limit must be positive")
        records = records[:prompt_limit]
    required = {
        "id",
        "prompt",
        "target",
        "context_type",
        "target_class",
        "difficulty",
        "source",
    }
    prompts = []
    source_ids: set[str] = set()
    for prompt_id, record in enumerate(records):
        missing = required.difference(record)
        if missing:
            raise ValueError(
                f"Prompt {prompt_id} is missing fields: {sorted(missing)}"
            )
        source_id = str(record["id"])
        if source_id in source_ids:
            raise ValueError(f"Duplicate benchmark id: {source_id}")
        source_ids.add(source_id)
        target = str(record["target"])
        if not target:
            raise ValueError(f"Prompt {prompt_id} has an empty target")
        if extract_quoted_target(str(record["prompt"])) != target:
            raise ValueError(
                f"Prompt {prompt_id} quoted text does not match its target"
            )
        if record["context_type"] not in {"simple", "complex"}:
            raise ValueError(
                f"Prompt {prompt_id} has invalid context_type "
                f"{record['context_type']!r}"
            )
        if not isinstance(record["difficulty"], dict):
            raise ValueError(f"Prompt {prompt_id} has invalid difficulty metadata")
        prompt = dict(record)
        prompt["prompt_id"] = prompt_id
        prompts.append(prompt)
    return prompts


def derive_sample_seed(global_seed: int, prompt_id: int, sample_idx: int) -> int:
    """Derive a deterministic seed for one prompt/sample pair.

    Args:
        global_seed: User-supplied experiment seed.
        prompt_id: Stable non-negative benchmark source-row index.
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
        ValueError: If ``samples_per_prompt`` is not positive.
    """
    if samples_per_prompt <= 0:
        raise ValueError("samples_per_prompt must be positive")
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
    """Assign complete fixed batches to one distributed rank.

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
    """Return the namespaced sidecar path for one prompt/sample job.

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
        ``True`` only for a valid PNG with the expected dimensions.
    """
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return image.format == "PNG" and image.size == expected_size
    except (FileNotFoundError, OSError, ValueError):
        return False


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


def iter_sidecars(root: str | Path, kind: str) -> Iterator[dict[str, Any]]:
    """Yield parsed sidecar records in deterministic path order.

    Args:
        root: Stage output root.
        kind: Sidecar namespace beneath the root.

    Yields:
        Parsed JSON objects ordered by sidecar path.
    """
    for path in sorted((Path(root) / kind).glob("*/*.json")):
        with path.open("r", encoding="utf-8") as handle:
            yield json.load(handle)


def best_of_n_u_statistic(rewards: Sequence[float], n: int) -> float:
    """Estimate expected Best-of-N from all observed IID rewards.

    For ``G`` observed rewards, this is the unbiased U-statistic obtained by
    averaging the maximum over every size-``n`` subset.

    Args:
        rewards: One prompt's finite OCR rewards, each in ``[0, 1]``.
        n: Requested sample budget satisfying ``1 <= n <= G``.

    Returns:
        Expected Best-of-N U-statistic for the prompt.

    Raises:
        ValueError: If rewards are invalid or ``n`` is outside ``[1, G]``.
    """
    ordered = sorted(float(reward) for reward in rewards)
    sample_count = len(ordered)
    if not ordered or any(
        not math.isfinite(reward) or reward < 0.0 or reward > 1.0
        for reward in ordered
    ):
        raise ValueError("OCR rewards must be finite values in [0, 1]")
    if n < 1 or n > sample_count:
        raise ValueError(f"n must be in [1, {sample_count}], got {n}")
    denominator = math.comb(sample_count, n)
    return sum(
        reward * math.comb(index, n - 1) / denominator
        for index, reward in enumerate(ordered)
        if index >= n - 1
    )
